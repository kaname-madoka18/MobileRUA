"""Color visible surfaces using current-torso, seven-joint TCP workspace witnesses.

Position-only FK evidence is a visual hint; it never accepts/rejects actions.
"""
import hashlib
import io
import json
from functools import lru_cache
from pathlib import Path

import numpy as np


COLORS = {1: (44, 123, 229), 2: (233, 145, 44), 3: (174, 85, 200)}
ALPHA = .42
LEGEND = {'left': '#2c7be5', 'right': '#e9912c', 'both': '#ae55c8'}


@lru_cache(maxsize=2)
def cached_workspace(path, modified_ns, size):
    """Decode immutable FK witnesses and spatial indexes once per file version."""
    content = Path(path).read_bytes()
    arrays = {}
    with np.load(io.BytesIO(content), allow_pickle=False) as data:
        source = json.loads(str(data['metadata_json']))
        if source.get('format_version') != 2 or source.get('active_dof') != 7:
            raise ValueError('Rebuild a single-arm format-2 workspace; torso-union atlases are unsupported')
        for arm in ('left', 'right'):
            points = np.asarray(data[arm+'_points'], float)
            if points.ndim != 2 or points.shape[1] != 3 or not len(points) or not np.isfinite(points).all():
                raise ValueError('Expected finite FK witnesses [N,3] for '+arm)
            arrays[arm+'_points'] = points
            arrays[arm+'_lookup'] = np.asarray(data[arm+'_lookup'],np.int32)
            arrays[arm+'_lookup_origin'] = np.asarray(data[arm+'_lookup_origin'],float)
            grid = arrays[arm+'_lookup']
            if grid.ndim != 3 or min(grid.shape) < 2 or np.any(grid < -1) or np.any(grid >= len(points)):
                raise ValueError('Invalid cached workspace index grid for '+arm)
        for value in arrays.values():value.setflags(write=False)
    return hashlib.sha256(content).hexdigest(), source, arrays


class ReachabilityAtlas:
    def __init__(self, path, *, device='cuda:0'):
        from mobilerua.robots.r1_pro.kinematics import URDFKinematics
        from mobilerua.robots.r1_pro.paths import robot_urdf
        from mobilerua.envs.b1k.profile import TCP_OFFSET_EEF_M
        from mobilerua.perception.b1k.arm_workspace import length_bound
        self.path = Path(path).resolve()
        signature = self.path.stat()
        self.sha256, self.source, self.arrays = cached_workspace(
            str(self.path), signature.st_mtime_ns, signature.st_size)
        self.kin = URDFKinematics(robot_urdf())
        if self.source.get('urdf_sha256') != hashlib.sha256(robot_urdf().read_bytes()).hexdigest():
            raise ValueError('Rebuild workspace after URDF changes')
        if self.source.get('tcp_offset_eef_m') != TCP_OFFSET_EEF_M:
            raise ValueError('Rebuild workspace after TCP calibration changes')
        self.spacing = float(self.source['sample_spacing_m'])
        self.tolerance = float(self.source['position_tolerance_m'])
        if not 0 < self.spacing <= .025 or not 0 < self.tolerance <= .025:
            raise ValueError('Expected workspace sampling and position tolerance within 2.5cm')
        self.tcp_radius = {arm:length_bound(self.kin, arm) for arm in ('left', 'right')}
        from mobilerua.perception.b1k.gpu_workspace import GPUWorkspace
        self.gpu = GPUWorkspace(self,device)

    def classify(self, points_base, proprio):
        labels, transforms = self.gpu.classify(points_base, proprio)
        return labels, dict(zip(('left','right'),transforms))

    def close(self):
        self.gpu.close()

    def render(self, rgb, depth, intrinsic, base_from_camera, proprio, step, self_mask=None):
        image = np.asarray(rgb)
        depth = np.asarray(depth, float)
        k = np.asarray(intrinsic, float)
        tf = np.asarray(base_from_camera, float)
        q = np.asarray(proprio, float)
        if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8 or depth.shape != image.shape[:2]:
            raise ValueError('Expected uint8 RGB and paired HxW optical-Z depth')
        if (k.shape != (3, 3) or not np.isfinite(k).all() or k[0, 0] <= 0 or k[1, 1] <= 0
                or not np.allclose(k[2], [0., 0., 1.], atol=1e-7)
                or abs(np.linalg.det(k)) < 1e-12):
            raise ValueError('Expected calibrated paired intrinsic with positive focal lengths and optical Z')
        if (tf.shape != (4, 4) or not np.isfinite(tf).all()
                or not np.allclose(tf[3], [0, 0, 0, 1], atol=1e-7)
                or not np.allclose(tf[:3, :3].T @ tf[:3, :3], np.eye(3), atol=1e-5)
                or not np.isclose(np.linalg.det(tf[:3, :3]), 1., atol=1e-5)):
            raise ValueError('Expected rigid base_link_from_optical_camera transform')
        if q.shape != (65,) or not np.isfinite(q).all():
            raise ValueError('Expected finite current public proprio[65]')
        body = None if self_mask is None else np.asarray(self_mask, bool)
        if body is not None and body.shape != depth.shape:
            raise ValueError('Self mask must match this RGB-D frame')
        out = image.copy()
        mask = np.zeros(depth.shape, np.uint8)
        metadata = dict(status='ready', step=int(step), visual_only=True,
            asset_sha256=self.sha256, source=self.source, colors=LEGEND, alpha=ALPHA,
            grid_spacing_m=self.spacing, position_tolerance_m=self.tolerance,
            lookup='distance to actual seven-joint FK witness; no hull or image dilation',
            coordinate_frame='current base_link; paired optical-Z depth and public camera FK',
            torso_yaw_rad=float(q[60]), self_filtered=body is not None,
            current_environment_validated=False, current_path_validated=False,
            orientation_validated=False, physically_verified=False)
        out, mask, transforms, counts = self.gpu.render(image,depth,k,tf,q,body)
        mounts = dict(zip(('left','right'),transforms))
        metadata['compute'] = dict(self.gpu.last_timing)
        metadata['workspace'] = dict(active_dof=7, base_locked=True, torso_locked=True,
            tool='default_tcp', orientation_free=True, position_tolerance_m=self.tolerance,
            base_from_arm_mount={arm:value.tolist() for arm,value in mounts.items()},
            sample_counts={arm:len(self.arrays[arm+'_points']) for arm in ('left','right')},
            body_side_filter=True, changes_planning_acceptance=False)
        metadata['current_torso_reach_bound'] = dict(
            applied=True, tool='default_tcp', shoulders_base={arm:value[:3,3].tolist() for arm,value in mounts.items()},
            maximum_distance_m=self.tcp_radius.copy(),
            criterion='URDF path length upper bound; coloring uses the full sampled arm workspace',
            native_current_configuration_checked=False, changes_planning_acceptance=False)
        metadata['pixels'] = {name:int(counts[label]) for label,name in
            ((0,'uncolored'),(1,'left'),(2,'right'),(3,'both'))}
        return out, mask, metadata
