"""Immutable navigation snapshots of the native cuRobo Mapper history.

Only compact geometry crosses the existing private RPC. Native CUDA fusion and
dynamic clearing happen in cuRobo's environment; BEV processing stays on CUDA.
"""
from __future__ import annotations

import numpy as np
import secrets

from mobilerua.perception.mapping.common.torch_voxel_map import LazyVoxelData
from mobilerua.perception.mapping.common.voxel_map import VoxelMap


class CuRoboVoxelMap(VoxelMap):
    bounded_capture_history = True
    def __init__(self, resolution=.05, *, client, device, **kwargs):
        super().__init__(resolution, **kwargs)
        if not np.allclose(self.resolution_xyz, .05, atol=1e-9, rtol=0):
            raise ValueError('cuRobo Mapper requires 5cm voxels')
        self.client, self.device = client, device
        self._map_kwargs = dict(kwargs)
        self._map_epoch = None
        self._mapper_owner_id = None
        self._corrections = {}
        self._frame = None
        self._frustum = None
        self.last_timings = {}

    def _check_epoch_reply(self, reply):
        for source in (reply, reply['snapshot']):
            if (type(source.get('map_epoch')) is not int or source.get('map_epoch') != self._map_epoch
                    or source.get('mapper_owner_id') != self._mapper_owner_id):
                raise ValueError('Native mapper returned a foreign or obsolete epoch snapshot')

    def begin_epoch(self, epoch):
        if type(epoch) is not int or epoch < 0:
            raise ValueError('Mapper epoch must be a nonnegative integer')
        if self._map_epoch is not None and epoch < self._map_epoch:
            raise ValueError('Cannot begin an obsolete local mapper epoch')
        owner=getattr(self.client,'mapper_owner_id',None)
        if owner is None:
            owner=secrets.token_hex(16)
            self.client.mapper_owner_id=owner
        reply=self.client.call('mapper_begin_epoch',map_epoch=epoch,mapper_owner_id=owner)
        previous_epoch,previous_owner=self._map_epoch,self._mapper_owner_id
        self._map_epoch,self._mapper_owner_id=epoch,owner
        try:
            self._check_epoch_reply(reply)
            if reply.get('epoch_reset'):
                snapshot=reply['snapshot']
                if len(snapshot['keys']) or snapshot['captures']:
                    raise ValueError('Native mapper epoch reset retained old geometry')
        except BaseException:
            self._map_epoch,self._mapper_owner_id=previous_epoch,previous_owner
            raise
        if reply.get('epoch_reset'):
            super().__init__(self.resolution_xyz,**self._map_kwargs)
            self._corrections={};self._frame=self._frustum=None
            self.last_timings={}
        return reply

    def reproject_captures(self, updates):
        changed = {}
        for name, pose in updates.items():
            pose = np.asarray(pose, float)
            if (name in self.captures and self.captures[name].get('pose_correction_enabled', True)
                    and not np.allclose(pose, self.captures[name]['map_from_camera'], atol=1e-9, rtol=0)):
                changed[name] = pose.copy()
        self._corrections.update(changed)
        return dict(changed_captures=len(changed), retained_captures=len(self.captures),
                    moved_voxels=0, backend='curobo_v2_mapper_replay')

    def update(self, depth, intrinsic, map_from_camera, *, capture_id, step,
               confidence=None, self_filter=None, pixel_mask=None, body_capsules=None, map_from_base=None):
        # self_filter is an immutable compatibility callback; native fusion uses
        # the equivalent captured capsule arrays without serializing Python code.
        if self_filter is not None and body_capsules is None:
            raise ValueError('Native Mapper needs public body capsule arrays')
        self._frame = dict(depth=np.asarray(depth), intrinsic=np.asarray(intrinsic),
            map_from_camera=np.asarray(map_from_camera), capture_id=str(capture_id), step=int(step),
            confidence=confidence, pixel_mask=pixel_mask, body_capsules=body_capsules,
            map_from_base=map_from_base)
        values=np.asarray(depth,float)
        valid=np.isfinite(values)&(values>=self.min_depth)&(values<=self.max_depth)
        if confidence is not None:valid &= np.isfinite(confidence)&(np.asarray(confidence)>=self.min_confidence)
        if pixel_mask is not None:valid &= ~np.asarray(pixel_mask,bool)
        self._frustum=dict(capture_id=str(capture_id),step=int(step),depth=values.copy(),valid=valid,
            intrinsic=np.asarray(intrinsic).copy(),map_from_camera=np.asarray(map_from_camera).copy(),
            self_filter=self_filter)
        self.last_stats = dict(capture_id=str(capture_id), step=int(step), backend='curobo_v2_mapper')
        return self.last_stats

    def export(self, *, device_geometry=False, lazy_cpu=False):
        import torch
        fields=({} if self._map_epoch is None else dict(map_epoch=self._map_epoch,
                mapper_owner_id=self._mapper_owner_id))
        reply = self.client.call('mapper_apply', corrections=self._corrections, frame=self._frame,**fields)
        if self._map_epoch is not None:self._check_epoch_reply(reply)
        snapshot = reply['snapshot']
        frusta=[]
        for previous in self.frusta:
            frame=dict(previous)
            corrected=self._corrections.get(frame['capture_id'])
            if corrected is not None:
                delta=corrected@np.linalg.inv(frame['map_from_camera'])
                inverse=np.linalg.inv(delta);fn=frame['self_filter']
                if fn is not None:
                    frame['self_filter']=lambda p,fn=fn,t=inverse:fn(np.asarray(p)@t[:3,:3].T+t[:3,3])
                frame['map_from_camera']=corrected.copy()
            frusta.append(frame)
        if self._frustum is not None and not reply['duplicate']:frusta.append(self._frustum)
        self.frusta=frusta[-self.frustum_history:] if self.frustum_history else []
        self._corrections, self._frame = {}, None
        self._frustum=None
        self.captures = snapshot['captures']
        self.correction_capture_ids = snapshot.get('correction_capture_ids', tuple(self.captures))
        self.total_stats.update(updates=snapshot['report'].get('integrated_captures_total',len(self.captures)),
            cleared=self.total_stats['cleared']+reply['cleared'],
            occupied_observations=snapshot['report']['occupied_voxels'],
            free_observations=snapshot['report']['free_voxels'],
            mapper=snapshot['report'])
        self.last_stats.update(duplicate=reply['duplicate'], valid_pixels=reply['valid_pixels'],
                               cleared=reply['cleared'], **snapshot['report'])
        self.last_timings = snapshot['report']['timings']
        self.last_cleared_keys = set(map(tuple, snapshot['last_cleared_keys'].tolist()))
        keys = torch.as_tensor(snapshot['keys'], dtype=torch.int64, device=self.device)
        # Match the existing immutable reader layout. These records describe
        # native TSDF output; they perform no second occupancy fusion.
        shifted = keys+(1 << 20)
        codes = (shifted[:, 0] << 42) | (shifted[:, 1] << 21) | shifted[:, 2]
        order = torch.argsort(codes);keys, codes = keys[order], codes[order]
        n = len(keys)
        names = snapshot['capture_names']
        sources = torch.as_tensor(snapshot['sources'], dtype=torch.int64, device=self.device)[order]
        capture_steps = torch.as_tensor([self.captures[name]['step'] for name in names],
                                       dtype=torch.int64, device=self.device)
        owners = sources[:, 0]
        steps = capture_steps[owners.clamp_min(0)] if len(names) else owners.clone()
        tensors = dict(code=codes, state=torch.as_tensor(snapshot['states'], dtype=torch.int64, device=self.device)[order],
            low=torch.as_tensor(snapshot['low'], dtype=torch.float64, device=self.device)[order],
            high=torch.as_tensor(snapshot['high'], dtype=torch.float64, device=self.device)[order],
            point=(keys.double()+.5)*.05, cid=owners, step=steps,
            uid=codes.clone(), sources=sources,
            skind=torch.ones((n, 3), dtype=torch.int64, device=self.device))
        data = LazyVoxelData(tensors)
        if not lazy_cpu:data = {name:data[name] for name in data}
        extra = {}
        if device_geometry:
            extra['device_geometry'] = (keys, tensors['state'], tensors['low'], tensors['high'])
            if str(self.device).startswith('cuda'):
                event=torch.cuda.Event();event.record(torch.cuda.current_stream(self.device))
                extra['device_geometry_ready']=event
        return dict(map_epoch=self._map_epoch,mapper_owner_id=self._mapper_owner_id,
            data=data, captures=dict(self.captures), capture_names=names,
            correction_capture_ids=self.correction_capture_ids,
            labels={}, frusta=list(self.frusta), total_stats=dict(self.total_stats), last_stats=dict(self.last_stats),
            last_cleared_keys=set(self.last_cleared_keys), **extra)
