"""Sparse metric 3-D geometry with explicit observed-free evidence.

Inputs are metric model estimates, not simulator states. Arrays use OpenCV
camera axes and map_from_camera transforms. Unknown cells never query as free.
"""
from __future__ import annotations

import json
import gzip
from pathlib import Path
import numpy as np


def voxel_dimensions(resolution):
    value=np.asarray(resolution,dtype=float)
    if value.ndim==0:
        value=np.repeat(value,3)
    if value.shape!=(3,) or not np.isfinite(value).all() or np.any(value<=0):
        raise ValueError('resolution must be a positive scalar or XYZ metric lengths')
    return value.copy()


class VoxelMap:
    def __init__(self, resolution=.05, *, min_confidence=.5, min_depth=.10,
                 max_depth=8., clear_tolerance=0., stride=8, frustum_history=4):
        self.resolution_xyz=voxel_dimensions(resolution)
        if not 0 < min_depth < max_depth or clear_tolerance < 0 or int(stride) < 1:
            raise ValueError('invalid depth, tolerance or sampling configuration')
        self.resolution = (float(resolution) if np.asarray(resolution).ndim==0
                           else tuple(float(x) for x in self.resolution_xyz))
        self.voxel_size = self.resolution
        self.min_confidence = float(min_confidence)
        self.min_depth, self.max_depth = float(min_depth), float(max_depth)
        self.clear_tolerance, self.stride = float(clear_tolerance), int(stride)
        if int(frustum_history) < 0:
            raise ValueError('frustum_history must be nonnegative')
        self.frustum_history = int(frustum_history)
        self.frusta = []
        self.voxels = {}
        self.reprojection_collisions = {}
        self.captures = {}
        self.last_cleared_keys = set()
        self.last_stats = {}
        self.total_stats = {'updates': 0, 'cleared': 0, 'occupied_observations': 0,
                            'free_observations': 0, 'duplicate_captures': 0}

    def keys(self, points):
        p = np.asarray(points, float).reshape(-1, 3)
        if not np.isfinite(p).all():
            raise ValueError('voxel coordinates must be finite')
        return np.floor(p / self.resolution_xyz).astype(np.int64)

    def centers(self, keys):
        return (np.asarray(keys, float).reshape(-1, 3) + .5) * self.resolution_xyz

    def query(self, points):
        p = np.asarray(points, float).reshape(-1, 3)
        result = np.zeros(len(p), np.uint8)
        good = np.isfinite(p).all(axis=1)
        result[good] = [self.voxels.get(tuple(k), {}).get('state', 0) for k in self.keys(p[good])]
        pending = good & (result == 0)
        result[pending] = self._frustum_free(p[pending], self.frusta).astype(np.uint8)
        return result

    def query_occupied(self, points):
        """Exact ``query(points) == 2`` without classifying nonoccupied space."""
        p = np.asarray(points, float).reshape(-1, 3)
        values = np.zeros(len(p), np.uint8)
        good = np.isfinite(p).all(axis=1)
        values[good] = [self.voxels.get(tuple(k), {}).get('state', 0)
                        for k in self.keys(p[good])]
        if not np.isin(values, [0, 1, 2]).all():
            raise ValueError('Invalid stored voxel state')
        return values == 2

    def _frustum_free(self, points, frames):
        """Visible-free evidence only; newer occlusion prevents older fallback."""
        p = np.asarray(points, float).reshape(-1, 3)
        result = np.zeros(len(p), bool)
        pending = np.isfinite(p).all(axis=1)
        margin = self.clear_tolerance + np.linalg.norm(self.resolution_xyz)/2
        offsets = np.array([(x, y) for x in (-1, 0, 1) for y in (-1, 0, 1)])
        for frame in reversed(frames):
            indices = np.flatnonzero(pending)
            if not len(indices):
                break
            t, k = frame['map_from_camera'], frame['intrinsic']
            cam = (p[indices]-t[:3, 3]) @ t[:3, :3]
            positive = (cam[:, 2] >= self.min_depth) & (cam[:, 2] <= self.max_depth)
            uv = np.zeros((len(cam), 2), np.int64)
            projected = cam[positive] @ k.T
            uv[positive] = np.rint(projected[:, :2]/projected[:, 2:3]).astype(np.int64)
            h, w = frame['depth'].shape
            inside = positive & (uv[:, 0] >= 1) & (uv[:, 0] < w-1) & (uv[:, 1] >= 1) & (uv[:, 1] < h-1)
            local = np.flatnonzero(inside)
            patch = uv[local, None, :] + offsets[None, :, :]
            valid = frame['valid'][patch[:, :, 1], patch[:, :, 0]].all(axis=1)
            local = local[valid]
            patch = patch[valid]
            if not len(local):
                continue
            depth = frame['depth'][patch[:, :, 1], patch[:, :, 0]].min(axis=1)
            observed = indices[local]
            body = self._body_mask(p[observed], frame['self_filter'])
            free = (cam[local, 2] + margin < depth) & ~body
            result[observed[free]] = 1
            # A newer valid occluding surface blocks fallback to older frames.
            pending[observed] = False
        return result

    def integrate_observed_surface(self, points, *, capture_id, step):
        """Add already depth/confidence/body/cluster-filtered metric samples.

        Returns accepted voxel keys, never a filled box or neighborhood.
        The caller must provide actual same-capture model surface points.
        """
        p = np.asarray(points, float).reshape(-1, 3)
        p = p[np.isfinite(p).all(axis=1)]
        step = int(step)
        keys = self.keys(p)
        recent_free = self._frustum_free(
            p, [f for f in self.frusta if f['step'] > step])
        eligible = np.array([
            self.voxels.get(tuple(k), {}).get('step', -1) <= step
            for k in keys], dtype=bool) & ~recent_free
        accepted = np.unique(keys[eligible], axis=0)
        count = self._write(accepted, 2, capture_id, step, 'semantic_surface')
        self._surface_heights(p[eligible],step)
        if count:
            self.total_stats['semantic_surface_observations'] = (
                self.total_stats.get('semantic_surface_observations', 0) + count)
        return accepted

    def is_observed_free(self, points):
        return self.query(points) == 1

    def occupied_points(self):
        return self.centers([k for k, v in self.voxels.items() if v['state'] == 2])

    @staticmethod
    def _body_mask(points, self_filter):
        if self_filter is None:
            return np.zeros(len(points), bool)
        mask = np.asarray(self_filter(points), bool)
        if mask.shape != (len(points),):
            raise ValueError('self_filter must return one boolean per map point')
        return mask

    def _write(self, keys, state, capture_id, step, kind):
        count = 0
        for row in keys:
            key = tuple(int(x) for x in row)
            old = self.voxels.get(key)
            if old is not None and old['step'] > step:
                continue
            if old is not None and old['state'] == 2 and state == 1 and kind == 'ray_free':
                continue
            if old is not None and old['step'] == step and old['state'] == 2 and state == 1:
                # Across cameras at one step occupied support wins conservatively.
                continue
            item = old or {'sources': [], 'semantics': {}}
            item.pop('_reprojection_own',None)
            if state == 1:
                item['semantics'] = {}
                item.pop('surface_z_min',None);item.pop('surface_z_max',None)
                self.reprojection_collisions.pop(key,None)
            item['point'] = ((np.asarray(key, float)+.5)*self.resolution_xyz).tolist()
            item.update(state=int(state), capture_id=str(capture_id), step=int(step))
            source = {'capture_id': str(capture_id), 'step': int(step), 'kind': kind}
            if source not in item['sources']:
                item['sources'] = (item['sources'] + [source])[-8:]
            self.voxels[key] = item
            count += 1
        return count

    def _surface_heights(self,points,step):
        """Measured support keeps ground-only tall cells out of the base BEV."""
        points=np.asarray(points,float).reshape(-1,3)
        if not len(points):return
        keys,inverse=np.unique(self.keys(points),axis=0,return_inverse=True)
        minimum=np.full(len(keys),np.inf);maximum=np.full(len(keys),-np.inf)
        np.minimum.at(minimum,inverse,points[:,2]);np.maximum.at(maximum,inverse,points[:,2])
        counts=np.bincount(inverse,minlength=len(keys))
        means=np.column_stack([np.bincount(inverse,weights=points[:,axis],minlength=len(keys))/counts for axis in range(3)])
        for key,low,high,point in zip(keys,minimum,maximum,means):
            item=self.voxels.get(tuple(key))
            if item is not None and item['state']==2 and item['step']<=int(step):
                item['surface_z_min']=min(item.get('surface_z_min',low),float(low))
                item['surface_z_max']=max(item.get('surface_z_max',high),float(high))
                item['point']=point.tolist()

    def reproject_captures(self, camera_updates):
        """Move fused evidence with its corrected capture, without dropping history.

        Navigation uses planar base poses. Camera FK therefore cancels in each
        old-to-new correction, preserving the measured vertical support interval.
        Stored surface samples avoid accumulating cell-centre rounding on each BA.
        """
        corrections = {}
        matched=[(key,self.captures[key]['map_from_camera'],updated)
                 for key,updated in camera_updates.items()
                 if key in self.captures and 'map_from_camera' in self.captures[key]]
        if matched:
            old=np.asarray([item[1] for item in matched],float)
            new=np.asarray([item[2] for item in matched],float)
            if old.shape!=new.shape or old.shape[1:]!=(4,4) or not np.isfinite(new).all() or not np.isfinite(old).all():
                raise ValueError('Capture reprojection requires finite 4x4 camera transforms')
            changed=np.flatnonzero(np.max(np.abs(new-old),axis=(1,2))>1e-8)
            if len(changed):
                deltas=new[changed]@np.linalg.inv(old[changed])
                rotations=deltas[:,:3,:3]
                if not (np.allclose(deltas[:,3,:],[0,0,0,1],atol=1e-6)
                        and np.allclose(rotations.transpose(0,2,1)@rotations,np.eye(3),atol=1e-6)
                        and np.allclose(deltas[:,2,:3],[0,0,1],atol=1e-6)):
                    raise ValueError('Capture correction must preserve the planar navigation frame')
                corrections={matched[index][0]:delta for index,delta in zip(changed,deltas)}
        if not corrections:
            return {'changed_captures': 0, 'retained_captures': len(self.captures), 'moved_voxels': 0}
        entries = list(self.voxels.items())
        entries.extend((key,value) for key,values in self.reprojection_collisions.items() for value in values)
        points = np.asarray([value['point'] if 'point' in value else (np.asarray(key)+.5)*self.resolution_xyz
                             for key,value in entries], float).reshape(-1,3)
        groups = {}
        for index, (_, value) in enumerate(entries):
            if value['capture_id'] in corrections:
                groups.setdefault(value['capture_id'], []).append(index)
        for capture_id, indices in groups.items():
            delta = corrections[capture_id]
            points[indices] = points[indices] @ delta[:3,:3].T + delta[:3,3]
        keys = np.floor(points/self.resolution_xyz+1e-9).astype(np.int64)
        rebuilt, remapped, collisions = {}, {}, {}
        # Chronological merge retains occupied support against mere ray-free
        # evidence; only newer measured visible-clear evidence can remove it.
        for index in sorted(range(len(entries)), key=lambda i:(entries[i][1]['step'], entries[i][1]['state'])):
            old_key, original = entries[index]
            key, value = tuple(int(x) for x in keys[index]), dict(original)
            own=value.pop('_reprojection_own',None)
            if own is not None:
                for field in ('semantics','surface_z_min','surface_z_max'):
                    value.pop(field,None)
                value.update(own)
            value['point'] = points[index].tolist()
            delta = corrections.get(value['capture_id'])
            if delta is not None:
                for field in ('surface_z_min','surface_z_max'):
                    if field in value:
                        value[field] += float(delta[2,3])
            previous = rebuilt.get(key)
            if previous is not None:
                kind = value.get('sources', [{}])[-1].get('kind')
                if previous['state']==2 and value['state']==1 and kind=='ray_free':
                    collisions.setdefault(key,[]).append(value)
                    remapped[old_key] = key
                    continue
                collisions.setdefault(key,[]).append(previous)
                if previous['state']==value['state']==2:
                    value['_reprojection_own']={field:value[field] for field in
                        ('semantics','surface_z_min','surface_z_max') if field in value}
                    value['semantics'] = {**previous['semantics'], **value['semantics']}
                    for field, reducer in (('surface_z_min',min),('surface_z_max',max)):
                        if field in previous:
                            value[field]=reducer(value.get(field,previous[field]),previous[field])
                value['sources'] = (previous.get('sources',[]) + value.get('sources',[]))[-8:]
            rebuilt[key] = value
            remapped[old_key] = key
        frames = []
        for original in self.frusta:
            frame = dict(original)
            delta = corrections.get(frame['capture_id'])
            if delta is not None:
                frame['map_from_camera'] = delta @ frame['map_from_camera']
                body_filter = frame.get('_original_self_filter', frame['self_filter'])
                if body_filter is not None:
                    inverse = frame.get('_filter_from_map', np.eye(4)) @ np.linalg.inv(delta)
                    frame['_original_self_filter'], frame['_filter_from_map'] = body_filter, inverse
                    frame['self_filter'] = lambda p, fn=body_filter, t=inverse: fn(np.asarray(p) @ t[:3,:3].T + t[:3,3])
            frames.append(frame)
        captures = dict(self.captures)
        for capture_id in corrections:
            captures[capture_id] = {**captures[capture_id], 'map_from_camera': np.asarray(camera_updates[capture_id]).tolist()}
        cleared = {remapped[k] for k in self.last_cleared_keys if k in remapped and rebuilt[remapped[k]]['state']==1}
        self.voxels, self.captures, self.frusta, self.last_cleared_keys = rebuilt, captures, frames, cleared
        self.reprojection_collisions=collisions
        self.total_stats['pose_reprojections'] = self.total_stats.get('pose_reprojections',0)+1
        return {'changed_captures': len(corrections), 'retained_captures': len(captures),
                'moved_voxels': sum(map(len,groups.values())), 'voxels': len(rebuilt)}

    def update(self, depth, intrinsic, map_from_camera, *, capture_id, step,
               confidence=None, self_filter=None, pixel_mask=None):
        capture_id = str(capture_id)
        if capture_id in self.captures:
            self.total_stats['duplicate_captures'] += 1
            self.last_stats = {'capture_id': capture_id, 'step': int(step), 'duplicate': True}
            return dict(self.last_stats)
        d = np.asarray(depth, float)
        k, t = np.asarray(intrinsic, float), np.asarray(map_from_camera, float)
        if d.ndim != 2 or k.shape != (3, 3) or t.shape != (4, 4):
            raise ValueError('expected HxW depth, 3x3 K and 4x4 map_from_camera')
        if not np.isfinite(k).all() or not np.isfinite(t).all() or min(k[0, 0], k[1, 1]) <= 0:
            raise ValueError('invalid camera parameters')
        conf = np.ones(d.shape) if confidence is None else np.asarray(confidence, float)
        if conf.shape != d.shape:
            raise ValueError('confidence must align exactly with depth')
        valid = np.isfinite(d) & (d >= self.min_depth) & (d <= self.max_depth)
        confident = np.isfinite(conf) & (conf >= self.min_confidence)
        rejected_confidence = int((valid & ~confident).sum())
        valid &= confident
        # A trusted self-surface depth still proves that space strictly in
        # front of that surface is empty. It cannot prove anything behind it.
        # Excluding an endpoint from fusion must not disable that evidence.
        clear_valid=valid.copy()
        ray_self = np.zeros(d.shape, bool) if pixel_mask is None else np.asarray(pixel_mask, bool)
        if ray_self.shape != d.shape:
            raise ValueError('pixel_mask must align with depth')
        ray_removed = int((valid & ray_self).sum())
        valid &= ~ray_self
        # Filter all valid surface pixels before either clearing or sampling rays.
        yy, xx = np.where(valid)
        if pixel_mask is None and self_filter is not None:
            z = d[yy, xx]
            rays_full = np.column_stack((xx, yy, np.ones(len(xx)))) @ np.linalg.inv(k).T
            rays_full /= rays_full[:, 2:3]
            camera = rays_full*z[:, None]
            surface = camera @ t[:3, :3].T + t[:3, 3]
            body = self._body_mask(surface, self_filter)
            valid[yy[body], xx[body]] = False
            endpoint_removed = int(body.sum())
        else:
            # The same-capture pixel mask already excludes all body endpoints.
            endpoint_removed = 0
        self.last_cleared_keys = set()
        old_keys = np.asarray([key for key, item in self.voxels.items()
                               if item['state'] == 2 and item['step'] < int(step)], dtype=np.int64).reshape(-1, 3)
        if len(old_keys):
            points = self.centers(old_keys)
            cam = (points-t[:3, 3]) @ t[:3, :3]
            positive = cam[:, 2] > self.min_depth
            uv = np.zeros((len(cam), 2), np.int64)
            projected = cam[positive] @ k.T
            uv[positive] = np.rint(projected[:, :2]/projected[:, 2:3]).astype(np.int64)
            h, w = d.shape
            inside = positive & (uv[:, 0] >= 1) & (uv[:, 0] < w-1) & (uv[:, 1] >= 1) & (uv[:, 1] < h-1)
            indices = np.flatnonzero(inside)
            if len(indices):
                offsets = np.array([(x, y) for x in (-1, 0, 1) for y in (-1, 0, 1)])
                patch = uv[indices, None, :] + offsets[None, :, :]
                good = clear_valid[patch[:, :, 1], patch[:, :, 0]].all(axis=1)
                observed = d[patch[:, :, 1], patch[:, :, 0]].min(axis=1)
                margin = self.clear_tolerance + np.linalg.norm(self.resolution_xyz)/2
                cleared = old_keys[indices[good & (cam[indices, 2] + margin < observed)]]
                self.last_cleared_keys = {tuple(row) for row in cleared.tolist()}
                self._write(cleared, 1, capture_id, int(step), 'visible_clear')
        yy, xx = np.mgrid[0:d.shape[0]:self.stride, 0:d.shape[1]:self.stride]
        selected = valid[yy, xx]
        yy, xx = yy[selected], xx[selected]
        z = d[yy, xx]
        rays = np.column_stack((xx, yy, np.ones(len(z)))) @ np.linalg.inv(k).T
        rays /= rays[:, 2:3]
        endpoints = rays*z[:, None] @ t[:3, :3].T + t[:3, 3]
        occupied = np.unique(self.keys(endpoints), axis=0)
        free_batches = []
        # Chunked vectorized ray sampling. Exclude a shell before each surface.
        distances = np.arange(self.min_depth, self.max_depth, self.resolution_xyz.min()*.5)
        for start in range(0, len(rays), 512):
            r, end = rays[start:start+512], z[start:start+512]
            before = distances[None, :] < end[:, None] - self.clear_tolerance - self.resolution_xyz.max()
            i, j = np.where(before)
            samples = r[i]*distances[j, None]
            samples = samples @ t[:3, :3].T + t[:3, 3]
            samples = samples[~self._body_mask(samples, self_filter)]
            free_batches.append(np.unique(self.keys(samples), axis=0))
        free = np.unique(np.concatenate(free_batches), axis=0) if free_batches else np.empty((0, 3), np.int64)
        free_count = self._write(free, 1, capture_id, int(step), 'ray_free')
        occ_count = self._write(occupied, 2, capture_id, int(step), 'surface')
        self._surface_heights(endpoints,int(step))
        stats = {'capture_id': capture_id, 'step': int(step), 'duplicate': False,
                 'map_from_camera': t.tolist(),
                 'confidence_provided': confidence is not None, 'confidence_threshold': self.min_confidence,
                 'valid_pixels': int(valid.sum()), 'self_pixels_removed': endpoint_removed+ray_removed,
                 'ray_self_pixels_removed': ray_removed, 'endpoint_self_pixels_removed': endpoint_removed,
                 'low_confidence_pixels': rejected_confidence, 'cleared': len(self.last_cleared_keys),
                 'voxel_resolution_xyz_m':self.resolution_xyz.tolist(),
                 'occupied_observations': occ_count, 'free_observations': free_count}
        self.captures[capture_id] = dict(stats)
        if self.frustum_history:
            self.frusta.append({'capture_id': capture_id, 'step': int(step),
                                'depth': d.astype(np.float32, copy=True), 'valid': clear_valid.copy(),
                                'intrinsic': k.copy(), 'map_from_camera': t.copy(),
                                'self_filter': self_filter})
            self.frusta.sort(key=lambda frame: frame['step'])
            self.frusta = self.frusta[-self.frustum_history:]
        self.last_stats = stats
        self.total_stats['updates'] += 1
        for field in ('cleared', 'occupied_observations', 'free_observations'):
            self.total_stats[field] += stats[field]
        return dict(stats)

    def integrate_semantics(self, points, label, object_id, capture_id, step):
        """Annotate existing occupied geometry; never invent occupied cells."""
        count = 0
        for row in np.unique(self.keys(points), axis=0):
            item = self.voxels.get(tuple(row))
            if item is None or item['state'] != 2 or item['step'] > int(step):
                continue
            previous = item['semantics'].get(str(object_id))
            if previous is not None and previous['step'] > int(step):
                continue
            item['semantics'][str(object_id)] = {'label': str(label), 'object_id': str(object_id),
                                                 'capture_id': str(capture_id), 'step': int(step)}
            count += 1
        return count

    def object_support(self, object_id):
        return self.centers([key for key, item in self.voxels.items()
                             if item['state'] == 2 and str(object_id) in item['semantics']])

    def json(self):
        return {'source': 'metric depth and calibrated camera estimates; sparse 3D voxels',
                'resolution': self.resolution,'resolution_xyz_m':self.resolution_xyz.tolist(),
                'voxel_volume_m3':float(np.prod(self.resolution_xyz)), 'total_stats': dict(self.total_stats),
                'reprojection_collision_observations':sum(map(len,self.reprojection_collisions.values())),
                'captures': self.captures,
                'frustum_cache': {
                    'source': 'original metric depth pixels, confidence and self-filter validity',
                    'max_frames': self.frustum_history,
                    'self_filter_replay': 'rebuild endpoint filter from capture proprioception/public FK; original pixel mask is archived in self_masks and perception RGBD packets when visual_raycast is enabled',
                    'frames': [{key: value for key, value in f.items()
                                if key in ('capture_id', 'step')} for f in self.frusta]},
                'voxels': [{'key': list(key), **value} for key, value in sorted(self.voxels.items())]}

    def snapshot(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(self.json(), ensure_ascii=False)
        if path.suffix == '.gz':
            with gzip.open(path, 'wt', encoding='utf-8', compresslevel=1) as out:
                out.write(payload)
        else:
            path.write_text(payload, encoding='utf-8')
        arrays = {f'{key}_{i}': f[key] for i, f in enumerate(self.frusta)
                  for key in ('depth', 'valid', 'intrinsic', 'map_from_camera')}
        np.savez_compressed(str(path)+'.frusta.npz', **arrays)
        return path
