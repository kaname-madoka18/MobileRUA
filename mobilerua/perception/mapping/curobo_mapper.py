"""Bounded RGB-D windows and sealed cuRobo voxel submaps.

ORB supplies camera-to-map transforms; this class never queries the simulator.
One-voxel blocks allow native clear_blocks() to clear proven free cells without
also deleting their neighbours. Registered pose corrections replay observations
chronologically within the open window. Older native geometry survives in
bounded, rigidly anchored voxel submaps without retaining its depth images.
"""
from __future__ import annotations

import time
import zlib
import os
import math
from collections import OrderedDict
from types import SimpleNamespace

import numpy as np
import torch
from curobo.perception import Mapper, MapperCfg
from curobo.types import CameraObservation, Pose
from mobilerua.perception.mapping.common.curobo_submaps import VoxelSubmaps, SubmapCapacityError
from mobilerua.perception.mapping.common.curobo_mapper_epoch import MapperEpoch


def rigid(value):
    value = np.asarray(value, dtype=np.float64)
    if (value.shape != (4, 4) or not np.isfinite(value).all()
            or not np.allclose(value[3], [0, 0, 0, 1], atol=1e-6)
            or not np.allclose(value[:3, :3].T @ value[:3, :3], np.eye(3), atol=1e-5)
            or np.linalg.det(value[:3, :3]) < .999):
        raise ValueError('Expected finite camera-to-map rigid transform')
    return value.copy()


class CuRoboMapper:
    def __init__(self, config):
        self.config = dict(config)
        self.device = torch.device('cuda:0')
        self.resolution = .05
        self.mapper = None
        self.shape = None
        self.frames = {}
        self.names = []
        self.revision = 0
        self.last_timings = {}
        self.last_cleared = np.empty((0, 3), np.int64)
        self.reset_count = 0
        self.history_seconds = float(config.get('curobo_mapper_history_seconds', 120.))
        self.history_frame_limit = int(config.get('curobo_mapper_history_frames', 240))
        self.history_budget = int(config.get('curobo_mapper_history_bytes', 512 * 1024**2))
        if (not math.isfinite(self.history_seconds) or self.history_seconds <= 0
                or self.history_frame_limit <= 0 or self.history_budget <= 0):
            raise ValueError('Mapper depth history needs finite, positive time/count/byte limits')
        self.history_bytes = 0
        self.capture_metadata = {}
        self.capture_indices = {}
        self.next_capture_index = 0
        self.total_captures = 0
        self.latest_capture_step = -1
        self.active_anchor = None
        self.capacity_error = None
        self.submaps = VoxelSubmaps(device=self.device,
            max_voxels=config.get('curobo_mapper_submap_max_voxels', 1_000_000),
            max_bytes=config.get('curobo_mapper_submap_bytes', 512 * 1024**2),
            max_anchors=config.get('curobo_mapper_submap_max_anchors', 32))
        # Only the open window is cached. A small configured device budget
        # evicts its oldest entries; sealing releases every old depth tensor.
        self.depth_cache=OrderedDict()
        self.depth_cache_bytes=0
        self.depth_cache_budget=int(config.get('curobo_mapper_depth_cache_bytes',512*1024**2))
        if self.depth_cache_budget<0:raise ValueError('Negative Mapper depth cache budget')
        self._prepared_depth=None
        self.epoch = MapperEpoch(allow_unscoped_diagnostics=config.get(
            'curobo_mapper_unscoped_diagnostics', False))

    def begin_epoch(self, request):
        return self.epoch.begin(request, self.reset)

    def reset(self):
        if self.mapper is not None:
            self.mapper.reset()
        self.frames.clear()
        self.names.clear()
        self.capture_metadata.clear();self.capture_indices.clear()
        self.next_capture_index = self.total_captures = 0
        self.latest_capture_step = -1
        self.history_bytes = 0
        self.active_anchor = None
        self.capacity_error = None
        self.submaps.reset()
        self.depth_cache.clear();self.depth_cache_bytes=0;self._prepared_depth=None
        if self.mapper is not None:self._reset_attributes()
        self.revision = 0
        self.last_cleared = np.empty((0, 3), np.int64)
        self.reset_count += 1

    def _initialize(self, shape):
        if self.mapper is not None:
            if tuple(shape) != self.shape:
                raise ValueError('Mapper camera resolution changed within a session')
            return
        self.shape = tuple(shape)
        extent = tuple(self.config.get('curobo_mapper_extent_m', (64., 64., 6.)))
        self.mapper = Mapper(MapperCfg(
            extent_meters_xyz=extent, voxel_size=.05, esdf_voxel_size=.05,
            extent_esdf_meters_xyz=(6.4, 6.4, 3.2),
            grid_center=torch.tensor([0., 0., extent[2]/2], device=self.device),
            truncation_distance=.10, minimum_tsdf_weight=.1,
            depth_minimum_distance=.10, depth_maximum_distance=8.,
            decay_factor=1., frustum_decay_factor=1., block_size=1,
            roughness=.25, seeding_method='scatter',
            max_visible_blocks_per_integration=262144,
            image_height=shape[0], image_width=shape[1], device=str(self.device)))
        self.zero_rgb = torch.zeros((1, *shape, 3), dtype=torch.uint8, device=self.device)
        self._reset_attributes()
        yy, xx = torch.meshgrid(torch.arange(shape[0], device=self.device),
                                torch.arange(shape[1], device=self.device), indexing='ij')
        self.pixels = torch.stack((xx, yy, torch.ones_like(xx)), -1).float()

    def _reset_attributes(self):
        # Capture provenance and measured surface heights are attributes only;
        # the native TSDF is the sole source of occupancy and history fusion.
        n = self.mapper.config.max_blocks
        self.sources = torch.full((n, 3), -1, dtype=torch.int64, device=self.device)
        self.low = torch.full((n,), float('nan'), dtype=torch.float32, device=self.device)
        self.high = self.low.clone()

    def _cells(self):
        # Read the native TSDF's documented tensor view. With one-voxel blocks
        # the signed integer block coordinates are exact 5cm grid keys, avoiding
        # float round-off when converting large or negative map coordinates.
        data = self.mapper.tsdf.data
        n = int(data.num_allocated.item())
        values = data.block_data[:n, 0].float()
        sdf = values[:, 0]/values[:, 1].clamp_min(1e-8)
        observed = (data.block_to_hash_slot[:n] >= 0) & (values[:, 1] >= .1)
        # The native TSDF is projective depth, rather than Euclidean distance.
        # Its centre-value band can miss an entire horizontal/slanted surface.
        # Keep sparse near-surface evidence, and add boxes actually intersected
        # by the native observed zero surface. No triangle AABB is filled.
        from mobilerua.perception.mapping.common.surface_voxels import triangle_surface_keys, rows_in_keys
        coordinates=data.block_coords[:n*3].reshape(-1,3).long()
        offset=torch.round(self.mapper.config.grid_center.to(self.device)/.05).long()
        coordinates=coordinates+offset
        mesh=self.mapper.extract_mesh(refine_iterations=0,surface_only=True)
        zero_keys=triangle_surface_keys(mesh.vertices,mesh.faces,self.resolution)
        band=sdf.abs()<.025001
        surface=band|rows_in_keys(coordinates,zero_keys)
        self.surface_export=dict(method='native_tsdf_band_and_zero_surface_box_intersection',
            resolution_m=self.resolution,padding_m=0.,native_mesh_vertices=len(mesh.vertices),
            zero_surface_voxels=len(zero_keys),added_observed_cells=int((observed&surface&~band).sum()))
        free = sdf >= .025001
        pool = torch.nonzero(observed & (surface | free)).flatten()
        return coordinates[pool], pool, torch.where(surface[pool], 2, 1)

    def _attributes(self, occupied, depth, intrinsic, camera, capture_index):
        tf = torch.as_tensor(camera, device=self.device, dtype=torch.float32)
        k = torch.as_tensor(intrinsic, device=self.device, dtype=torch.float32)
        local = (occupied.centers-tf[:3, 3]) @ tf[:3, :3]
        uv = local @ k.T
        # Match the pinned native nearest-depth integration kernel's pixel rule.
        uv = (uv[:, :2]/local[:, 2:3].clamp_min(1e-6)).long()
        h, w = depth.shape
        inside = ((local[:, 2] >= .1) & (uv[:, 0] >= 0) & (uv[:, 0] < w)
                  & (uv[:, 1] >= 0) & (uv[:, 1] < h))
        at = torch.nonzero(inside).flatten()
        measured = depth[uv[at, 1], uv[at, 0]]
        # Provenance follows the native integration's projective truncation
        # band. A world-space half-cell is not a depth-axis bound at grazing
        # incidence. This changes metadata only, never occupied geometry.
        band=self.mapper.config.truncation_distance
        supported = (measured > 0) & (local[at, 2] <= measured+band)
        at, measured = at[supported], measured[supported]
        pool = occupied.block_idx_per_voxel[at].long()
        points = local[at]*(measured/local[at, 2])[:, None] @ tf[:3, :3].T + tf[:3, 3]
        z = points[:, 2]
        near = (measured-local[at, 2]).abs() <= band
        height_pool, z = pool[near], z[near]
        self.low[height_pool] = torch.where(torch.isnan(self.low[height_pool]), z, torch.minimum(self.low[height_pool], z))
        self.high[height_pool] = torch.where(torch.isnan(self.high[height_pool]), z, torch.maximum(self.high[height_pool], z))
        different = self.sources[pool, 0] != capture_index
        pool = pool[different]
        self.sources[pool, 1:] = self.sources[pool, :-1].clone()
        self.sources[pool, 0] = capture_index

    def _prepare(self, request):
        depth = torch.as_tensor(np.asarray(request['depth']), device=self.device, dtype=torch.float32).clone()
        intrinsic = np.asarray(request['intrinsic'], np.float64)
        camera = rigid(request['map_from_camera'])
        if (depth.ndim != 2 or intrinsic.shape != (3, 3) or not np.isfinite(intrinsic).all()
                or np.any(np.diag(intrinsic)[:2] <= 0)):
            raise ValueError('Invalid metric RGB-D calibration')
        self._initialize(depth.shape)
        valid = torch.isfinite(depth) & (depth >= .10) & (depth <= 8.)
        for name in ('pixel_mask', 'confidence'):
            value = request.get(name)
            if value is not None:
                value = torch.as_tensor(np.asarray(value), device=self.device)
                if value.shape != depth.shape:
                    raise ValueError('Depth/confidence/self mask shape mismatch')
                valid &= (~value.bool() if name == 'pixel_mask' else
                          torch.isfinite(value) & (value >= .5))
        capsules = request.get('body_capsules')
        if capsules is not None:
            base = torch.as_tensor(rigid(request['map_from_base']), device=self.device, dtype=torch.float32)
            tf = torch.as_tensor(camera, device=self.device, dtype=torch.float32)
            k = torch.as_tensor(intrinsic, device=self.device, dtype=torch.float32)
            points = (self.pixels @ torch.linalg.inv(k).T) * depth[..., None]
            local = ((points.reshape(-1, 3) @ tf[:3, :3].T + tf[:3, 3])-base[:3, 3]) @ base[:3, :3]
            rejected = torch.zeros(len(local), dtype=torch.bool, device=self.device)
            a, b, radii = [torch.as_tensor(np.asarray(v), device=self.device, dtype=torch.float32) for v in capsules]
            for start, end, radius in zip(a, b, radii):
                ab = end-start
                fraction = ((local-start) @ ab / (ab @ ab).clamp_min(1e-8)).clamp(0, 1)
                rejected |= ((local-start-fraction[:, None]*ab)**2).sum(-1) <= radius**2
            valid &= ~rejected.reshape(depth.shape)
        depth[~valid] = 0.
        # Replay retains only losslessly compressed, masked metric depth in RAM.
        # Browser images / RGB histories are neither retained nor written here.
        array = depth.cpu().numpy()
        name=str(request['capture_id'])
        self._prepared_depth=(name,depth)
        return dict(capture_id=str(request['capture_id']), step=int(request['step']),
            intrinsic=intrinsic.copy(), map_from_camera=camera,
            depth=zlib.compress(array.tobytes(), level=1), valid_pixels=int(valid.sum()),
            shape=tuple(depth.shape))

    def _cache_prepared(self, name):
        depth = self._prepared_depth[1]
        size = depth.numel() * depth.element_size()
        if size > self.depth_cache_budget:
            return
        while self.depth_cache and self.depth_cache_bytes + size > self.depth_cache_budget:
            _, old = self.depth_cache.popitem(last=False)
            self.depth_cache_bytes -= old.numel() * old.element_size()
        self.depth_cache[name] = depth
        self.depth_cache_bytes += size

    def _native_rows(self):
        if self.mapper is None:
            keys = torch.empty((0, 3), dtype=torch.int64, device=self.device)
            pool = torch.empty(0, dtype=torch.int64, device=self.device)
            state = torch.empty(0, dtype=torch.uint8, device=self.device)
        else:
            keys, pool, state = self._cells()
        sources = (torch.empty((0, 3), dtype=torch.int64, device=self.device)
                   if self.mapper is None else self.sources[pool])
        step = torch.full((len(keys),), -1, dtype=torch.int64, device=self.device)
        if len(keys):
            indices = sources[:, 0].unique()
            indices = indices[indices >= 0]
            ids = indices.cpu().tolist()
            steps = torch.tensor([self.capture_metadata[i]['step'] for i in ids],
                                 dtype=torch.int64, device=self.device)
            valid = sources[:, 0] >= 0
            if len(ids):
                step[valid] = steps[torch.searchsorted(indices, sources[valid, 0])]
        empty = torch.empty(0, device=self.device)
        return dict(keys=keys, state=state.to(torch.uint8), sources=sources, step=step,
                    low=empty if self.mapper is None else self.low[pool],
                    high=empty if self.mapper is None else self.high[pool])

    def _seal_window(self):
        if not self.frames:
            return
        camera = self.capture_metadata[self.active_anchor]['map_from_camera']
        self.submaps.seal(self._native_rows(), self.active_anchor, camera)
        self.mapper.reset();self._reset_attributes()
        self.frames.clear();self.history_bytes = 0
        self.depth_cache.clear();self.depth_cache_bytes = 0
        self.active_anchor = None

    def _window_full(self, frame):
        return bool(self.frames) and (
            len(self.frames) >= self.history_frame_limit
            or (frame['step'] - next(iter(self.frames.values()))['step']) / 30. >= self.history_seconds
            or self.history_bytes + len(frame['depth']) > self.history_budget)

    def _retain_metadata(self, rows):
        used = self.submaps.capture_indices()
        used.update(f['capture_index'] for f in self.frames.values())
        used.update(rows['sources'][rows['sources'] >= 0].unique().cpu().tolist())
        self.capture_metadata = {i: m for i, m in self.capture_metadata.items() if i in used}
        self.capture_indices = {m['capture_id']: i for i, m in self.capture_metadata.items()}

    def _visible_free(self, points, depth, intrinsic, camera):
        tf = torch.as_tensor(camera, device=self.device, dtype=torch.float32)
        k = torch.as_tensor(intrinsic, device=self.device, dtype=torch.float32)
        local = (points-tf[:3, 3]) @ tf[:3, :3]
        uv = local @ k.T
        uv = torch.round(uv[:, :2]/local[:, 2:3].clamp_min(1e-6)).long()
        h, w = depth.shape
        inside = ((local[:, 2] >= .1) & (local[:, 2] <= 8.)
                  & (uv[:, 0] >= 1) & (uv[:, 0] < w-1)
                  & (uv[:, 1] >= 1) & (uv[:, 1] < h-1))
        result = torch.zeros(len(points), dtype=torch.bool, device=self.device)
        at = torch.nonzero(inside).flatten()
        if not len(at):
            return result
        # The voxel's actual half-diagonal is geometric extent, not an error pad.
        # All nine depth samples must be valid; masked/occluded rays cannot clear.
        samples = torch.stack([depth[uv[at, 1]+dy, uv[at, 0]+dx]
                               for dy in (-1, 0, 1) for dx in (-1, 0, 1)], 1)
        result[at] = ((samples > 0).all(1)
                      & (local[at, 2] + np.sqrt(3)*.025 < samples.amin(1)))
        return result

    def _integrate(self, frame):
        name=frame['capture_id'];depth=self.depth_cache.get(name)
        if depth is None and self._prepared_depth is not None and self._prepared_depth[0]==name:
            depth=self._prepared_depth[1]
        if self._prepared_depth is not None and self._prepared_depth[0]==name:self._prepared_depth=None
        if depth is None:
            depth = np.frombuffer(zlib.decompress(frame['depth']), np.float32).reshape(frame['shape'])
            depth = torch.tensor(depth, device=self.device)
        anchor_camera = self.capture_metadata[self.active_anchor]['map_from_camera']
        # Keep clear evidence separate from the sealed baseline until the open
        # window is committed. Pose correction can then undo/replay it exactly
        # within that window, including rays that clear an older sealed object.
        sealed = self.submaps.data
        candidates = torch.nonzero((sealed['state'] == 2) & (sealed['step'] <= frame['step'])).flatten()
        if len(candidates):
            centers = (sealed['keys'][candidates].double() + .5) * self.resolution
            visible = self._visible_free(centers.float(), depth, frame['intrinsic'], frame['map_from_camera'])
            candidates = candidates[visible]
        archive_cleared = sealed['keys'][candidates]
        self.submaps.observe_clear(archive_cleared, sealed['sources'][candidates], step=frame['step'],
            capture_index=frame['capture_index'], anchor=self.active_anchor, camera=anchor_camera)
        # Native TSDF averaging alone can retain an old object after it moves.
        # Clear exactly the contradicted occupied voxel blocks before fusion.
        old = self.mapper.extract_occupied_voxels(surface_only=True, sdf_threshold=.100001)
        free = self._visible_free(old.centers, depth, frame['intrinsic'], frame['map_from_camera'])
        clear = old.block_idx_per_voxel[free].unique()
        cleared = torch.floor(old.centers[free]/.05).long()
        if len(clear):
            self.submaps.observe_clear(cleared, self.sources[old.block_idx_per_voxel[free].long()],
                step=frame['step'], capture_index=frame['capture_index'],
                anchor=self.active_anchor, camera=anchor_camera)
            self.mapper.clear_blocks(clear)
            self.sources[clear.long()] = -1
            self.low[clear.long()] = self.high[clear.long()] = float('nan')
        camera = torch.as_tensor(frame['map_from_camera'], dtype=torch.float32, device=self.device)
        observation = CameraObservation(name=frame['capture_id'], rgb_image=self.zero_rgb,
            depth_image=depth[None], depth_to_meter=1.,
            intrinsics=torch.as_tensor(frame['intrinsic'], device=self.device, dtype=torch.float32)[None],
            pose=Pose.from_matrix(camera),
            timestamp=torch.tensor([frame['step']/30.], device=self.device))
        self.mapper.integrate(camera_observation=observation)
        keys, pool, _ = self._cells()
        cells = SimpleNamespace(centers=(keys.float()+.5)*.05, block_idx_per_voxel=pool)
        self._attributes(cells, depth, frame['intrinsic'], frame['map_from_camera'],
                         frame['capture_index'])
        if int(self.mapper.tsdf.data.allocation_failures.item()):
            raise RuntimeError('Native Mapper block allocation exhausted; map is incomplete')
        return torch.cat((cleared, archive_cleared)).unique(dim=0)

    @torch.no_grad()
    def apply(self, request):
        self.epoch.require(request)
        began = time.perf_counter()
        if self.capacity_error is not None:
            raise SubmapCapacityError(self.capacity_error)
        changes = {}
        for name, camera in request.get('corrections', {}).items():
            camera = rigid(camera)
            index = self.capture_indices.get(name)
            if index is not None and (name in self.frames or index in self.submaps.anchors):
                if not np.allclose(camera, self.capture_metadata[index]['map_from_camera'], atol=1e-9, rtol=0):
                    changes[name] = camera
        incoming = request.get('frame')
        frame = None
        # One head-depth stream is monotonic. This also rejects old duplicates
        # after their images and otherwise-unused metadata have been released.
        duplicate = incoming is not None and (
            str(incoming['capture_id']) in self.capture_indices or int(incoming['step']) <= self.latest_capture_step)
        if incoming is not None and not duplicate:
            frame = self._prepare(incoming)
            if len(frame['depth']) > self.history_budget:
                self._prepared_depth = None
                raise ValueError('One masked depth exceeds the configured CPU depth-history budget')
        # Validate everything before modifying the retained native history.
        for name, camera in changes.items():
            self.capture_metadata[self.capture_indices[name]]['map_from_camera'] = camera
            if name in self.frames:
                self.frames[name] = {**self.frames[name], 'map_from_camera': camera}
        replayed = 0
        cleared = torch.empty((0, 3), dtype=torch.int64, device=self.device)
        corrected_submaps = 0
        try:
            if changes:
                self.submaps.clear_replay()
                corrected_submaps = self.submaps.correct({self.capture_indices[name]: camera
                                                         for name, camera in changes.items()})
                self.mapper.reset()
                self._reset_attributes()
                for retained in sorted(self.frames.values(), key=lambda item: item['step']):
                    cleared = self._integrate(retained)
                    replayed += 1
            if frame is not None:
                if self._window_full(frame):
                    self._seal_window()
                index = self.next_capture_index
                self.next_capture_index += 1
                frame['capture_index'] = index
                self.capture_metadata[index] = {k: frame[k] for k in ('capture_id', 'step', 'map_from_camera', 'valid_pixels')}
                self.capture_indices[frame['capture_id']] = index
                if self.active_anchor is None:
                    self.active_anchor = index
                self._cache_prepared(frame['capture_id'])
                cleared = self._integrate(frame)
                self.frames[frame['capture_id']] = frame
                self.history_bytes += len(frame['depth'])
                self.total_captures += 1
                self.latest_capture_step = frame['step']
        except SubmapCapacityError as error:
            # Capacity exhaustion never silently discards obstacles or grows
            # history indefinitely. Async fusion reports the error and the
            # existing map-staleness gate stops navigation until reset.
            self.capacity_error = str(error)
            self._prepared_depth = None
            raise
        if frame is not None or changes:
            self.revision += 1
        self.last_cleared = cleared.cpu().numpy()
        self.last_timings = dict(apply_seconds=time.perf_counter()-began,
                                 replayed_captures=replayed, changed_captures=len(changes),
                                 corrected_submap_anchors=corrected_submaps)
        return dict(revision=self.revision, duplicate=duplicate, changed_captures=len(changes),
                    retained_captures=len(self.frames), replayed_captures=replayed,
                    valid_pixels=None if frame is None else frame['valid_pixels'],
                    cleared=len(cleared), timings=self.last_timings)

    @torch.no_grad()
    def snapshot(self):
        began = time.perf_counter()
        active = None
        if self.active_anchor is not None:
            active = self.submaps.anchored(self._native_rows(), self.active_anchor,
                                           self.capture_metadata[self.active_anchor]['map_from_camera'])
        rows = self.submaps.combined(active)
        keys, states = rows['keys'], rows['state']
        self._retain_metadata(rows)
        retained_ids = sorted(self.capture_metadata)
        self.names = [self.capture_metadata[i]['capture_id'] for i in retained_ids]
        enabled = set(self.submaps.anchors) | {f['capture_index'] for f in self.frames.values()}
        captures = {m['capture_id']: dict(capture_id=m['capture_id'], step=m['step'],
                    valid_pixels=m['valid_pixels'], map_from_camera=m['map_from_camera'].tolist(),
                    pose_correction_enabled=i in enabled)
                    for i, m in self.capture_metadata.items()}
        # Compact source indices at the immutable snapshot boundary; handles in
        # native storage remain stable through pruning and window rollover.
        sources = torch.full_like(rows['sources'], -1)
        valid = rows['sources'] >= 0
        if retained_ids:
            table = torch.tensor(retained_ids, dtype=torch.int64, device=self.device)
            sources[valid] = torch.searchsorted(table, rows['sources'][valid])
        report = dict(backend='curobo_v2_mapper', device=str(self.device), voxel_resolution_m=.05,
            surface_export=getattr(self,'surface_export',None),
            **self.epoch.metadata(),
            worker_pid=os.getpid(),physical_gpu_index=os.environ.get('CUDA_VISIBLE_DEVICES'),
            isolated_worker=bool(self.config.get('curobo_mapper_only')),
            depth_cache_bytes=self.depth_cache_bytes,depth_cache_budget_bytes=self.depth_cache_budget,
            depth_cache_captures=len(self.depth_cache),
            revision=self.revision, captures=len(captures), occupied_voxels=int((states==2).sum()),
            free_voxels=int((states==1).sum()),
            replay_depth_bytes=self.history_bytes, depth_history_budget_bytes=self.history_budget,
            retained_depth_frames=len(self.frames), depth_history_frame_limit=self.history_frame_limit,
            depth_history_seconds=self.history_seconds,
            depth_history_span_seconds=(0. if not self.frames else
                (self.latest_capture_step-next(iter(self.frames.values()))['step'])/30.),
            integrated_captures_total=self.total_captures,
            retained_capture_metadata=len(captures), capacity_error=self.capacity_error,
            **self.submaps.report(),
            extra_clearance_m=0., camera_pose_source='ORB-SLAM3 RGB-D + same-capture public FK',
            clear_api='Mapper.clear_blocks; block_size=1',
            history_pose_correction='open-window chronological replay; sealed submaps rigid anchor correction',
            timings={**self.last_timings, 'snapshot_seconds':time.perf_counter()-began})
        return dict(**self.epoch.metadata(),keys=keys.cpu().numpy(), states=states.cpu().numpy(), captures=captures, report=report,
                    capture_names=tuple(self.names),
                    low=rows['low'].cpu().numpy(), high=rows['high'].cpu().numpy(),
                    sources=sources.cpu().numpy(),
                    correction_capture_ids=tuple(self.capture_metadata[i]['capture_id'] for i in sorted(enabled)),
                    last_cleared_keys=self.last_cleared.copy())


class CuRoboMappingEngine:
    """Dedicated Mapper owner; navigation RPCs never enter its replay queue."""
    def __init__(self,config):
        self.mapper=CuRoboMapper(config)
        self.report=dict(backend='curobo_v2_mapper_worker',worker_pid=os.getpid(),
            device='cuda:0',physical_gpu_index=os.environ.get('CUDA_VISIBLE_DEVICES'),
            gpu_name=torch.cuda.get_device_name(0),isolated_worker=True)

    def handle(self,request):
        if request['operation']=='mapper_begin_epoch':
            result=self.mapper.begin_epoch(request)
            return dict(result,snapshot=self.mapper.snapshot())
        if request['operation']=='mapper_apply':
            result=self.mapper.apply(request)
            return dict(result,**self.mapper.epoch.metadata(),snapshot=self.mapper.snapshot())
        if request['operation']=='reset_session':
            self.mapper.reset()
            self.mapper.epoch.session_reset()
            return dict(status='ready',reset_count=self.mapper.reset_count,**self.report)
        raise ValueError('Unsupported Mapper operation: '+str(request['operation']))
