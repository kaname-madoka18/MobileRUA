"""Object identities grounded in metric 3D semantic voxels and raw views."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import re

import cv2
import numpy as np
from scipy.spatial import cKDTree


def normalize(label):
    return re.sub(r'\s+', ' ', str(label).strip().lower()).removeprefix('a ')


def project_box(depth, box, intrinsic, world_from_camera, min_depth=.15,
                confidence=None, min_confidence=.5, pixel_mask=None):
    """Central depth-mode support rejects background before 3D clustering."""
    d, k, t = np.asarray(depth, float), np.asarray(intrinsic, float), np.asarray(world_from_camera, float)
    x1, y1, x2, y2 = np.rint(box).astype(int)
    x1, x2 = max(0, x1), min(d.shape[1]-1, x2)
    y1, y2 = max(0, y1), min(d.shape[0]-1, y2)
    if x2-x1 < 3 or y2-y1 < 3:
        return np.empty((0, 3))
    v, u = np.mgrid[y1:y2+1:2, x1:x2+1:2]
    z = d[v, u]
    valid = np.isfinite(z) & (z >= min_depth) & (z <= 8.)
    if confidence is not None:
        c = np.asarray(confidence, float)
        if c.shape != d.shape:
            raise ValueError('semantic confidence must align with depth')
        valid &= np.isfinite(c[v, u]) & (c[v, u] >= min_confidence)
    if pixel_mask is not None:
        excluded = np.asarray(pixel_mask, bool)
        if excluded.shape != d.shape:
            raise ValueError('semantic pixel_mask must align with depth')
        valid &= ~excluded[v,u]
    center = (abs(u-(x1+x2)/2) <= (x2-x1)*.25) & (abs(v-(y1+y2)/2) <= (y2-y1)*.25)
    support = z[valid & center]
    if len(support) < 6:
        return np.empty((0, 3))
    bins = np.floor(support/.05).astype(int)
    values, counts = np.unique(bins, return_counts=True)
    mode = (values[np.argmax(counts)]+.5)*.05
    # Keep a narrow depth slab; large depth-spanning objects may be split
    # conservatively instead of merging background into a manipulable target.
    valid &= abs(z-mode) <= .10
    z, u, v = z[valid], u[valid], v[valid]
    rays = np.column_stack((u, v, np.ones(len(z)))) @ np.linalg.inv(k).T
    rays /= rays[:,2:3]
    points = rays*z[:,None]
    return points @ t[:3, :3].T + t[:3, 3]


def largest_3d_cluster(points, resolution=.05):
    size = np.asarray(resolution, float)
    if size.ndim == 0:
        size = np.repeat(size, 3)
    if size.shape != (3,) or not np.isfinite(size).all() or np.any(size <= 0):
        raise ValueError('Semantic voxel resolution must be a positive scalar or XYZ dimensions')
    points = np.asarray(points, float).reshape(-1, 3)
    if len(points) < 6:
        return np.empty((0, 3))
    cells, inverse, counts = np.unique(np.floor(points/size).astype(np.int64),
                                        axis=0, return_inverse=True, return_counts=True)
    # Chebyshev distance <=1 is exact 26-neighbor adjacency in 3D, not BEV.
    neighbors = cKDTree(cells).query_pairs(1.01, p=np.inf, output_type='ndarray')
    parent = np.arange(len(cells))
    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for a, b in neighbors:
        a, b = root(a), root(b)
        if a != b:
            parent[b] = a
    labels = np.array([root(i) for i in range(len(cells))])
    masses = np.bincount(labels, weights=counts, minlength=len(cells))
    return points[labels[inverse] == int(np.argmax(masses))]


def _iou(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    overlap = np.maximum(0, np.minimum(a[2:], b[2:])-np.maximum(a[:2], b[:2]))
    intersection = float(np.prod(overlap))
    return intersection/max(1., float(np.prod(a[2:]-a[:2])+np.prod(b[2:]-b[:2])-intersection))


class SemanticMap:
    def __init__(self, voxels=None, depth_label='VGGT'):
        self.voxels = voxels
        self.depth_label=depth_label
        self.objects = {}
        self.next_id = 1
        self.update_index = 0
        self.render_revision = 0
        self.rejections = []
        self.frame_assignments = {}

    def refresh_reprojected_support(self):
        """Preserve identities/raw observations when SLAM corrects their voxels."""
        if self.voxels is None:
            return
        self.render_revision += 1
        for key,node in self.objects.items():
            points=self.voxels.object_support(key)
            if not len(points):
                node.update(valid_geometry=False,confirmed=False,confirmation=None,
                            support_keys=[],points=[],semantic_voxel_count=0,
                            geometry_status='no_occupied_voxel_support_after_reprojection')
                continue
            node.update(point=np.median(points,axis=0).tolist(),
                        points=points[::max(1,len(points)//600)].tolist(),
                        support_keys=self.voxels.keys(points).tolist(),
                        bbox_world=[points.min(0).tolist(),points.max(0).tolist()],
                        semantic_voxel_count=len(points))
            for observation in node.get('observations',[]):
                updated=self.voxels.captures.get(observation['capture_id'],{}).get('map_from_camera')
                if updated is None or 'map_from_camera' not in observation:
                    continue
                old=np.asarray(observation['map_from_camera'],float)
                # Head observations share this exact captured camera. Wrist
                # observations need their own FK, so retain their raw transform.
                if observation.get('camera')!='head':
                    continue
                delta=np.asarray(updated)@np.linalg.inv(old)
                observation['map_from_camera']=updated
                if observation.get('point') is not None:
                    observation['point']=(delta[:3,:3]@np.asarray(observation['point'])+delta[:3,3]).tolist()

    def invalidate_cleared_geometry(self):
        if self.voxels is None:
            return []
        invalidated = []
        for key, node in self.objects.items():
            before = node['valid_geometry'], node['confirmed']
            support = np.asarray(node.get('support_keys', []), int).reshape(-1, 3)
            if not len(support):
                continue
            state = self.voxels.query(self.voxels.centers(support))
            fraction = float(np.mean(state == 1))
            node['observed_free_support_fraction'] = fraction
            if fraction > 0:
                node['confirmed'] = False
                node['confirmation'] = None
                node['geometry_status'] = 'some_support_observed_free'
            if fraction >= .5:
                node['valid_geometry'] = False
                node['geometry_status'] = 'support_observed_free'
                invalidated.append(key)
            if before != (node['valid_geometry'], node['confirmed']):
                self.render_revision += 1
        return invalidated

    def fuse(self, detections, depth, intrinsic, transform, evidence, self_filter=None, confidence=None, pixel_mask=None):
        self.invalidate_cleared_geometry()
        changed = []
        self.rejections = []
        frame = (str(evidence['capture_id']), str(evidence['camera']))
        assignments = self.frame_assignments.setdefault(frame, [])
        # A caller may attach an in-memory confidence array, never serialize it.
        if confidence is None:
            confidence = evidence.get('confidence')
        resolution = (getattr(self.voxels, 'resolution_xyz', None) if self.voxels is not None else None)
        if resolution is None:
            resolution = self.voxels.resolution if self.voxels is not None else .05
        threshold = self.voxels.min_confidence if self.voxels is not None else .5
        for detection in detections:
            label = normalize(detection['label'])
            box = list(detection['box'])
            reason = None
            h, w = np.asarray(depth).shape
            if not np.isfinite(box).all() or box[0] < 2 or box[1] < 2 or box[2] > w-3 or box[3] > h-3:
                reason = 'Detection touches image boundary or has invalid coordinates'
            elif any(a['label'] == label and _iou(a['box'], box) > .75 for a in assignments):
                reason = 'Duplicate same-frame detection; not an independent raw observation'
            if reason:
                self.rejections.append({'capture_id': frame[0], 'camera': frame[1],
                                        'step': evidence['step'], 'box': box, 'label': label, 'reason': reason})
                continue
            points = project_box(depth, box, intrinsic, transform,
                                 .015 if 'wrist' in frame[1] else .15, confidence, threshold, pixel_mask=pixel_mask)
            if pixel_mask is None and self_filter is not None and len(points):
                body = np.asarray(self_filter(points), bool)
                if body.shape != (len(points),):
                    raise ValueError('semantic self_filter must return N booleans')
                points = points[~body]
            points = largest_3d_cluster(points, resolution)
            if len(points) < 6:
                self.rejections.append({'capture_id': frame[0], 'camera': frame[1], 'step': evidence['step'],
                                        'box': box, 'label': label, 'reason': 'Insufficient confident 3D component'})
                continue
            if self.voxels is not None:
                # Detection chooses pixels; only their filtered model depths
                # contribute geometry missed by coarse whole-image sampling.
                accepted = self.voxels.integrate_observed_surface(
                    points, capture_id=frame[0], step=int(evidence['step']))
                accepted = {tuple(k) for k in accepted}
                points = points[np.array([tuple(k) in accepted for k in self.voxels.keys(points)], dtype=bool)]
                if len(points) < 6:
                    self.rejections.append({'capture_id': frame[0], 'camera': frame[1],
                                            'step': evidence['step'], 'box': box, 'label': label,
                                            'reason': 'Surface superseded by newer geometric evidence'})
                    continue
            center = np.median(points, axis=0)
            low, high = points.min(0), points.max(0)
            extent = high-low
            used = {a['object_id'] for a in assignments}
            candidates = []
            for key, prior in self.objects.items():
                if key in used or not prior['valid_geometry'] or prior['label'] != label or prior['floor_id'] != evidence.get('floor_id', 0):
                    continue
                delta = center-np.asarray(prior['point'])
                plow, phigh = np.asarray(prior['bbox_world'])
                previous_extent = phigh-plow
                limit = min(.35, max(.075, .4*(np.linalg.norm(extent)+np.linalg.norm(previous_extent))))
                overlap = np.minimum(high, phigh)-np.maximum(low, plow)
                height_limit = min(.20, max(.06, .5*(extent[2]+previous_extent[2])))
                if np.linalg.norm(delta) <= limit and abs(delta[2]) <= height_limit and np.all(overlap >= -.025):
                    candidates.append((float(np.linalg.norm(delta)), key))
            _, key = min(candidates, default=(float('inf'), None))
            if key is None:
                key = f'obj_{self.next_id:04d}'
                self.next_id += 1
                self.objects[key] = {'id': key, 'label': label, 'point': center.tolist(),
                                     'floor_id': evidence.get('floor_id', 0), 'observations': [],
                                     'confirmed': False, 'confirmation': None, 'valid_geometry': True,
                                     'bbox_world': [low.tolist(), high.tolist()]}
            node = self.objects[key]
            # Delayed responses must not replace newer metric geometry.
            if int(evidence['step']) < node.get('last_step', -1):
                self.rejections.append({'capture_id': frame[0], 'camera': frame[1], 'step': evidence['step'],
                                        'object_id': key, 'reason': 'Out-of-order geometry response'})
                continue
            if np.linalg.norm(center-np.asarray(node['point'])) > .15:
                node['confirmed'], node['confirmation'] = False, None
            node.update(point=center.tolist(), valid_geometry=True, last_step=int(evidence['step']),
                        geometry_status='current_metric_model_support',
                        points=points[::max(1, len(points)//600)].tolist(),
                        bbox_world=[low.tolist(), high.tolist()])
            if self.voxels is not None:
                count = self.voxels.integrate_semantics(points, label, key, frame[0], int(evidence['step']))
                keys = np.unique(self.voxels.keys(points), axis=0)
                supported = self.voxels.query(self.voxels.centers(keys)) == 2
                node['support_keys'] = keys[supported].tolist()
                node['semantic_voxel_count'] = count
                if not count:
                    node.update(valid_geometry=False, confirmed=False, confirmation=None,
                                geometry_status='no_occupied_voxel_support')
            observation = {k: v for k, v in evidence.items() if k != 'confidence'}
            identity = ':'.join(frame)
            observation.update(id=key+'_'+hashlib.sha256(identity.encode()).hexdigest()[:12],
                               box=box, detector_label=detection['label'], detector='GroundingPI',
                               point=center.tolist(), intrinsic=np.asarray(intrinsic).tolist(),
                               map_from_camera=np.asarray(transform).tolist(),
                               depth_source=evidence.get('depth_source', 'VGGT_metric'))
            if not any(o['id'] == observation['id'] for o in node['observations']):
                node['observations'] = (node['observations']+[observation])[-3:]
            assignments.append({'label': label, 'box': box, 'object_id': key})
            changed.append(key)
        if changed:
            self.render_revision += 1
        return changed

    def confirm(self, value):
        self.invalidate_cleared_geometry()
        node = self.objects[value['object_id']]
        observations = node['observations']
        cited = set(value['observation_ids'])
        available = {o['id'] for o in observations}
        independent = {(o['capture_id'], o['camera']) for o in observations if o['id'] in cited}
        if value['confirmed'] and (len(cited) < 3 or not cited <= available or len(independent) < 3 or not node['valid_geometry']):
            raise ValueError('Three independent raw views and valid 3D geometry required')
        node['confirmed'] = bool(value['confirmed'])
        node['confirmation'] = value
        node['visual_status'] = 'confirmed' if value['confirmed'] else 'rejected_by_astra'
        self.render_revision += 1

    def target(self, key):
        self.invalidate_cleared_geometry()
        node = self.objects.get(key)
        if node is None or not node['confirmed'] or not node['valid_geometry']:
            raise ValueError('Navigation target is not currently confirmed: '+str(key))
        return node

    def json(self):
        self.invalidate_cleared_geometry()
        return {'source': f'GroundingPI + metric {self.depth_label} depth; sparse 3D semantic voxels',
                'update_index': self.update_index,
                'objects': {key: {k: v for k, v in value.items() if k not in ('points', 'support_keys')}
                            for key, value in self.objects.items()}, 'rejections': self.rejections}

    def snapshot(self, directory, grid, step):
        self.invalidate_cleared_geometry()
        self.update_index += 1
        folder = Path(directory)/'semantic_snapshots'
        folder.mkdir(parents=True, exist_ok=True)
        semantic = np.zeros_like(grid.grid, dtype=np.uint32)
        for key, node in self.objects.items():
            if not node['valid_geometry']:
                continue
            points = self.voxels.object_support(key) if self.voxels is not None else np.asarray(node.get('points', []))
            if len(points):
                cells = grid.cells(points)
                cells = cells[grid.inside(cells)]
                semantic[cells[:, 1], cells[:, 0]] = int(key.split('_')[1])
        np.savez_compressed(folder/f'step_{step:06d}.npz', occupancy=grid.grid, semantic=semantic,
                            origin=grid.origin, resolution=grid.config.resolution)
        (Path(directory)/'semantic_graph.json').write_text(json.dumps(self.json(), ensure_ascii=False), encoding='utf-8')
        if self.voxels is not None:
            self.voxels.snapshot(folder/f'voxels_{step:06d}.json.gz')
        return semantic

    @staticmethod
    def viewport(grid, pose, size=720):
        from mobilerua.perception.mapping.common.bev_viewport import viewport
        return viewport(grid, pose, size)

    def render(self, grid, pose, path=(), size=720, *, view=None, navigation=False, cache_key=None):
        from mobilerua.perception.mapping.common.bev_viewport import map_to_pixel
        validation_key = (cache_key, self.render_revision)
        if cache_key is None or getattr(self, '_render_validation_key', None) != validation_key:
            self.invalidate_cleared_geometry()
            self._render_validation_key = (cache_key, self.render_revision)
        view = self.viewport(grid, pose, size) if view is None else view
        low, span = view['low_cell'], view['span']
        def pixel(xy):
            return tuple(np.rint(map_to_pixel(view, xy)).astype(int))
        # Keep at most the raw and navigation backgrounds. Moving the pose or
        # path only copies a raster and draws overlays; it does not reproject
        # all semantic support or resize the occupancy grid again.
        bases = getattr(self, '_render_bases', {})
        layer_key = (cache_key, self.render_revision, tuple(low), span, size,
                     tuple(view['origin']), view['resolution'])
        cached = bases.get(bool(navigation)) if cache_key is not None else None
        if cached is not None and cached[0] == layer_key:
            image = cached[1].copy()
        else:
            crop = grid.grid[low[1]:low[1]+span, low[0]:low[0]+span]
            palette = np.array([[30, 37, 49], [221, 230, 235], [80, 93, 110]], np.uint8)
            # Nearest-neighbour sampling commutes with the fixed palette. Do
            # the resize on one byte/cell, then use a contiguous palette take.
            sampled = cv2.resize(crop[::-1], (size, size), interpolation=cv2.INTER_NEAREST)
            image = np.take(palette, sampled, axis=0)
            for key, node in self.objects.items():
                if not node['valid_geometry']:
                    continue
                color = tuple(70+int(v)%175 for v in hashlib.sha256(key.encode()).digest()[:3])
                points = self.voxels.object_support(key) if self.voxels is not None else np.asarray(node.get('points', []))
                points = points[::max(1, len(points)//200)]
                if len(points):
                    bounds = view['bounds']
                    pixels = np.rint(np.column_stack((
                        (points[:, 0]-bounds['x_min'])/(bounds['x_max']-bounds['x_min'])*view['width'],
                        (bounds['y_max']-points[:, 1])/(bounds['y_max']-bounds['y_min'])*view['height']))).astype(int)
                    for point in pixels:
                        cv2.circle(image, tuple(point), 2, color, -1)
                loc = pixel(node['point'])
                cv2.circle(image, loc, 7, color, 2 if node['confirmed'] else 1)
                cv2.putText(image, key+':'+node['label'][:20], (loc[0]+8, loc[1]), cv2.FONT_HERSHEY_SIMPLEX, .36, color, 1, cv2.LINE_AA)
            if cache_key is not None:
                bases[bool(navigation)] = (layer_key, image.copy())
                self._render_bases = bases
        if len(path) > 1:
            cv2.polylines(image, [np.array([pixel(p) for p in path], np.int32)], False, (32, 170, 230), 2)
        endpoint = np.asarray(pose[:2])+.4*np.array([math.cos(pose[2]), math.sin(pose[2])])
        cv2.arrowedLine(image, pixel(pose[:2]), pixel(endpoint), (245, 124, 80), 3)
        title=('Navigation BEV / body-height circles, no second inflation' if navigation else
               f'Raw {self.depth_label} semantic voxels / BEV projection')
        cv2.putText(image, title, (15, 23), cv2.FONT_HERSHEY_SIMPLEX, .42, (240, 240, 240), 1)
        return image
