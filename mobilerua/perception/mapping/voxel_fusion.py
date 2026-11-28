"""Private dense-map owner; no controller state or file writes in its callback."""
from __future__ import annotations
from mobilerua.perception.mapping.common.voxel_fusion import frozen_body_filter

import time
import numpy as np
from mobilerua.perception.b1k.gripper_exclusion import centers_from_gripper_transforms
from mobilerua.perception.b1k.common.gripper_exclusion import GRIPPER_EXCLUSION_RADIUS_M


def robot_capsules(kin, obs, *, gripper_exclusion_radius_m=GRIPPER_EXCLUSION_RADIUS_M):
    """Capsules from public robot geometry/FK, in the captured base frame."""
    q = np.asarray(obs['proprio'], float)
    qm = kin._qmap(q[57:61], q[3:11], 'left')
    qm.update(kin._qmap(q[57:61], q[30:38], 'right'))
    for arm, sl in [('left', slice(26,28)), ('right', slice(53,55))]:
        qm.update(dict(zip([f'{arm}_gripper_finger_joint1',
                           f'{arm}_gripper_finger_joint2'], q[sl])))
    caps = [(np.array([0., 0., .10]), np.array([0., 0., .55]), .35)]
    chains = [(['base_link', 'torso_link1', 'torso_link2', 'torso_link3',
                'torso_link4', 'zed_link'], .17)]
    for arm in ('left', 'right'):
        chains.append(([arm+'_arm_base_link',
                        *[f'{arm}_arm_link{i}' for i in range(1, 8)],
                        arm+'_gripper_link', arm+'_gripper_finger_link1'], .115))
    names=list(dict.fromkeys(link for links,_ in chains for link in links))
    transforms=(kin.fk_many(names,qm) if hasattr(kin,'fk_many') else [kin.fk(name,qm) for name in names])
    positions={name:transform[:3,3] for name,transform in zip(names,transforms)}
    for links, radius in chains:
        xyz = [positions[link] for link in links]
        caps.extend((a, b, radius) for a, b in zip(xyz[:-1], xyz[1:]))
    by_name=dict(zip(names,transforms))
    centers=centers_from_gripper_transforms([by_name[arm+'_gripper_link'] for arm in ('left','right')])
    caps.extend((center.copy(),center.copy(),float(gripper_exclusion_radius_m)) for center in centers)
    return caps




class DenseVoxelFusion:
    """One local-epoch map, accessed only by AsyncDenseFusion's owner.

    Each new coordinate epoch drops every old voxel and correction context.
    A local visual fix never claims registration to a preceding Atlas map.
    """
    def __init__(self, kin, resolution, *, device, require_self_mask=True, map_factory=None,
                 publish_device_geometry=False,projector=None,
                 gripper_exclusion_radius_m=GRIPPER_EXCLUSION_RADIUS_M):
        self.kin, self.resolution, self.device = kin, resolution, device
        self.require_self_mask = require_self_mask
        self.map_factory = map_factory
        self.publish_device_geometry = bool(publish_device_geometry)
        self.projector=projector
        self.gripper_exclusion_radius_m=gripper_exclusion_radius_m
        self.map = None
        self.capture_epochs = {}
        self.capture_contexts = {}
        self.revision = 0
        self.geometry_revision = 0
        self._stream=None
        self.map_epoch = None

    def __call__(self, completed):
        if str(self.device).startswith('cuda'):
            import torch
            if self._stream is None:self._stream=torch.cuda.Stream(device=self.device)
            with torch.cuda.stream(self._stream):return self._apply(completed)
        return self._apply(completed)

    @staticmethod
    def _context(metadata):
        map_id = metadata.get('map_id')
        anchor = metadata.get('anchor_reference_capture_step')
        return None if map_id is None or anchor is None else (int(map_id), int(anchor))

    def _apply(self, completed):
        began = time.monotonic()
        if 'error' in completed:
            raise RuntimeError(completed['error'])
        capture, result = completed['capture'], completed['result']
        metadata = result.get('metadata', {})
        epoch = int(metadata.get('map_epoch', 0))
        if self.map_epoch is not None and epoch < self.map_epoch:
            raise ValueError('Cannot fuse an obsolete local map epoch')
        if self.map_epoch is not None and epoch > self.map_epoch:
            self.map = None
            self.capture_epochs.clear()
            self.capture_contexts.clear()
            self.geometry_revision += 1
        self.map_epoch = epoch
        if self.map is None:
            from mobilerua.perception.mapping.common.torch_voxel_map import TorchVoxelMap
            import torch
            torch.set_num_threads(1)
            self.map = (self.map_factory or TorchVoxelMap)(
                self.resolution, device=self.device, min_confidence=.5)
            begin_epoch=getattr(self.map,'begin_epoch',None)
            if begin_epoch is not None:
                begin_epoch(epoch)
        step = int(capture['capture_step'])
        cid = f'capture_{step:06d}'
        updates = {}
        context = self._context(metadata)
        current = None
        for batch in completed.get('correction_batches', []):
            if not batch.get('map_registered', False):
                continue
            batch_epoch = int(batch['map_epoch'])
            if batch_epoch != epoch:
                continue
            batch_context = self._context(batch)
            for item in batch.get('capture_pose_updates', []):
                name = f'capture_{int(item["capture_step"]):06d}'
                stored_context = self.capture_contexts.get(name)
                matches = (stored_context == batch_context if stored_context is not None and batch_context is not None
                           else self.capture_epochs.get(name) == batch_epoch)
                if name in self.capture_epochs and matches:
                    updates[name] = item['map_from_camera']
                if name == cid and batch_epoch == epoch and (context is None or batch_context is None or context == batch_context):
                    current = item
        reprojection = self.map.reproject_captures(updates)
        reproject_finished=time.monotonic()
        if reprojection['changed_captures']:
            self.geometry_revision += 1
        fused = bool(metadata.get('map_registered') is True
                     and metadata.get('localization_ok') is True
                     and metadata.get('fusion_allowed') is True
                     and result.get('depth') is not None)
        base = np.asarray(result['map_from_base'] if current is None
                          else current['map_from_base'], float).copy()
        camera = base@np.asarray(capture['base_from_camera'])
        visibility = result.get('self_visibility')
        stats = None
        if fused:
            if self.require_self_mask and visibility is None:
                raise ValueError('Required same-capture self mask missing')
            # A same-capture visual mask is the surface authority. Coarse
            # capsules (especially the 30cm hand balls) also enclose real
            # foreground objects and must not erase those a second time.
            caps = (None if visibility is not None else robot_capsules(self.kin, capture['obs'],
                gripper_exclusion_radius_m=self.gripper_exclusion_radius_m))
            capsule_arrays = (None if caps is None else
                (np.asarray([a for a, _, _ in caps]),np.asarray([b for _, b, _ in caps]),
                 np.asarray([r for _, _, r in caps])))
            stats = self.map.update(result['depth'], result['intrinsic'], camera,
                capture_id=cid, step=step, confidence=result.get('confidence'),
                self_filter=None if caps is None else frozen_body_filter(caps, base),
                pixel_mask=None if visibility is None else visibility['mask'],
                body_capsules=capsule_arrays, map_from_base=base)
            self.capture_epochs[cid] = epoch
            self.capture_contexts[cid] = context
        self.revision += 1
        update_finished=time.monotonic()
        snapshot = (self.map.export(device_geometry=True,lazy_cpu=self.projector is not None)
            if self.publish_device_geometry else self.map.export())
        if getattr(self.map, 'bounded_capture_history', False):
            # Retired source observations may still identify old geometry, but
            # only open-window captures and retained anchors accept corrections.
            # Do not grow the epoch/context side tables for every lifetime frame.
            retained = set(snapshot['correction_capture_ids'])
            self.capture_epochs = {k: v for k, v in self.capture_epochs.items() if k in retained}
            self.capture_contexts = {k: v for k, v in self.capture_contexts.items() if k in retained}
        export_finished=time.monotonic()
        bev=(self.projector(snapshot,capture,base,(self.revision,self.geometry_revision))
            if self.projector is not None else None)
        stages=dict(reprojection_seconds=reproject_finished-began,
            update_seconds=update_finished-reproject_finished,
            snapshot_seconds=export_finished-update_finished,
            projection_seconds=time.monotonic()-export_finished,
            update=getattr(self.map,'last_timings',{}))
        return dict(snapshot=snapshot, capture=capture, result=result,
                    map_from_base=base, map_from_camera=camera, fused=fused,
                    reprojection=reprojection, map_epoch=epoch, revision=self.revision,
                    geometry_revision=self.geometry_revision, stats=stats,
                    model_seconds=completed['finished']-completed['started'],
                    finished=time.monotonic(), fusion_seconds=time.monotonic()-began,
                    bev=bev,fusion_stages=stages)
