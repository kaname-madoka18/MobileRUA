"""B1K public-state swept capsule checks."""
import math
import numpy as np
from mobilerua.planning.navigation.common.clearance import _resolution_xyz, _voxel_size

class TraversabilityChecker:
    def __init__(self, kin, *, translation_step=.04, angular_step=.06,
                 joint_step=.06, sampling_margin=.04,
                 known_occupied_only=False, ignore_unknown=False):
        self.kin = kin
        # Explicit aliases; compatibility mode remains the default.
        self.known_occupied_only = bool(known_occupied_only or ignore_unknown)
        self.ignore_unknown = self.known_occupied_only
        self.translation_step = float(translation_step)
        self.angular_step = float(angular_step)
        self.joint_step = float(joint_step)
        self.sampling_margin = float(sampling_margin)
        if min(translation_step, angular_step, joint_step) <= 0 or sampling_margin <= 0:
            raise ValueError('Sampling steps must be positive; margin positive')

    @staticmethod
    def _posture(proprio):
        q = np.asarray(proprio, float)
        if q.shape != (65,) or not np.isfinite(q).all():
            raise ValueError('Expected finite 61-dimensional proprio')
        return {'trunk': q[57:61].copy(), 'left': q[3:11].copy(), 'right': q[30:38].copy()}

    def _validate(self, p):
        for part, names in [('trunk', self.kin.TRUNK_JOINTS), *self.kin.ARM_JOINTS.items()]:
            a = np.asarray(p[part], float)
            if a.shape != (len(names),) or not np.isfinite(a).all():
                raise ValueError('Invalid posture ' + part)
            for name, value in zip(names, a):
                j = self.kin.joints[name]
                if not j.lower <= value <= j.upper:
                    raise ValueError(f'Joint limit: {name}={value}')

    def _capsules(self, p, pose, held):
        qm = dict(zip(self.kin.TRUNK_JOINTS, p['trunk']))
        for arm, names in self.kin.ARM_JOINTS.items():
            qm.update(zip(names, p[arm]))
        caps = [('base', np.array([0., 0., .34]), np.array([0., 0., .38]), .32)]
        for part, names, radius in [('torso', self.kin.TRUNK_JOINTS, .18),
                                     ('left', self.kin.ARM_JOINTS['left'], .085),
                                     ('right', self.kin.ARM_JOINTS['right'], .085)]:
            for name in names:
                j = self.kin.joints[name]
                a = self.kin.fk(j.parent, qm)[:3, 3]
                b = self.kin.fk(j.child, qm)[:3, 3]
                if name == self.kin.TRUNK_JOINTS[0]:
                    a = b.copy()  # Chassis separately covers the mounting base.
                caps.append((part, a, b, radius))
        for arm in ('left', 'right'):
            t = self.kin.eef_fk(arm, p['trunk'], p[arm])
            a = self.kin.fk(self.kin.GRIPPER_LINK[arm], qm)[:3, 3]
            caps.append((arm + '_gripper', a, t[:3, 3], .11))
            for obj in held:
                if obj['arm'] == arm:
                    c = t[:3, :3] @ np.asarray(obj['center'], float) + t[:3, 3]
                    caps.append((arm + '_held', c, c, float(obj['radius'])))
        c = self.kin.camera_fk('head', p['trunk'])[:3, 3]
        caps.append(('head', c, c, .13))
        x, y, yaw = pose
        cs, sn = math.cos(yaw), math.sin(yaw)
        r = np.array([[cs, -sn, 0], [sn, cs, 0], [0, 0, 1]])
        offset = np.array([x, y, 0.])
        return [(n, r @ a + offset, r @ b + offset, rad) for n, a, b, rad in caps]

    @staticmethod
    def _inside(points, a, b, radius):
        d = b - a
        u = np.clip((points - a) @ d / max(float(d @ d), 1e-20), 0, 1)
        return np.sum((points - a - u[:, None] * d)**2, axis=1) <= radius**2

    def _cells(self, cap, resolution):
        name, a, b, radius = cap
        size = _resolution_xyz(resolution)
        radius += float(np.linalg.norm(size)) / 2 + self.sampling_margin
        lo = np.floor((np.minimum(a, b) - radius) / size).astype(int)
        hi = np.floor((np.maximum(a, b) + radius) / size).astype(int)
        grid = np.stack(np.meshgrid(*(np.arange(l, h+1) for l, h in zip(lo, hi)), indexing='ij'), -1).reshape(-1, 3)
        pts = (grid + .5) * size
        keep = self._inside(pts, a, b, radius)
        if name == 'base':
            keep &= pts[:, 2] > .04
        return pts[keep]

    def _check(self, voxels, caps, initial, inherited, new_unknown):
        unknown = None
        count = 0
        size = _voxel_size(voxels)
        for cap in caps:
            pts = self._cells(cap, size)
            occupied_query = getattr(voxels, 'query_occupied', None)
            if self.known_occupied_only and callable(occupied_query):
                occupied = np.asarray(occupied_query(pts))
                if occupied.shape != (len(pts),) or occupied.dtype != np.dtype(bool):
                    raise ValueError('Invalid occupied query mask')
                hit = np.flatnonzero(occupied)
            else:
                values = np.asarray(voxels.query(pts))
                if values.shape != (len(pts),) or not np.isin(values, [0, 1, 2]).all():
                    raise ValueError('Invalid voxel query values')
                hit = np.flatnonzero(values == 2)
            if cap[0] == 'base' and len(hit):
                # A 20cm-tall occupied voxel may contain only a floor sample.
                # Keep low obstacles and cells lacking explicit height evidence.
                records = getattr(voxels, 'voxels', {})
                if callable(getattr(records, 'get', None)):
                    keys = np.floor(pts[hit]/size).astype(np.int64)
                    retained = []
                    for index, key in zip(hit, keys):
                        top = records.get(tuple(key), {}).get('surface_z_max')
                        floor_only = (isinstance(top, (int, float, np.integer, np.floating))
                            and not isinstance(top, (bool, np.bool_))
                            and np.isfinite(top) and top <= .04)
                        if not floor_only:
                            retained.append(index)
                    hit = np.asarray(retained, dtype=int)
            count += len(pts)
            if len(hit):
                return {'status': 'blocked', 'part': cap[0], 'point': pts[hit[0]].tolist(), 'checked_cells': count}
            if self.known_occupied_only:
                continue  # Same occupied sampling; unknown evidence is not rewritten.
            missing = pts[values == 0]
            if len(missing):
                keys = [tuple(key) for key in np.floor(missing/size).astype(np.int64)]
                inside = np.array([key in initial for key in keys], dtype=bool)
                inherited.update(key for key, known in zip(keys, inside) if known)
                new_unknown.update(key for key, known in zip(keys, inside) if not known)
                missing = missing[~inside]
                if len(missing) and unknown is None:
                    unknown = {'status': 'unknown', 'part': cap[0], 'point': missing[0].tolist()}
        return {**(unknown or {'status': 'clear'}), 'checked_cells': count}

    @staticmethod
    def _held(held_objects):
        if held_objects is None:
            return []
        if not isinstance(held_objects, (list, tuple)):
            raise ValueError('Held objects require a list of measured envelopes')
        for obj in held_objects:
            if (not isinstance(obj, dict) or obj.get('arm') not in ('left', 'right')
                or np.asarray(obj.get('center', [])).shape != (3,)
                or not np.isfinite(np.asarray(obj.get('center', []), float)).all()
                or not np.isfinite(float(obj.get('radius', -1))) or float(obj.get('radius', -1)) <= 0):
                raise ValueError('Held object envelope missing: arm, EEF-local center and positive radius required')
        return held_objects

    def _poses(self, path, start, radius, keep_heading=False, end_yaw=None):
        current = np.array(start, float)
        yield current.copy()
        for xy in path:
            delta = xy - current[:2]
            distance = np.linalg.norm(delta)
            if distance < 1e-9:
                continue
            yaw = current[2] if keep_heading else math.atan2(delta[1], delta[0])
            angle = (yaw-current[2]+math.pi) % (2*math.pi)-math.pi
            n = max(1, int(math.ceil(abs(angle)/min(self.angular_step, 2*self.sampling_margin/max(radius, 1e-6)))))
            original = current.copy()
            for i in range(1, n+1):
                current = original + np.array([0, 0, angle*i/n])
                yield current.copy()
            original = current.copy()
            n = max(1, int(math.ceil(distance/min(self.translation_step, 2*self.sampling_margin))))
            for i in range(1, n+1):
                current = original.copy()
                current[:2] += delta*i/n
                yield current.copy()

        if end_yaw is not None:
            original = current.copy()
            angle = float(end_yaw) - original[2]
            n = max(1, int(math.ceil(abs(angle)/min(self.angular_step, 2*self.sampling_margin/max(radius, 1e-6)))))
            for i in range(1, n+1):
                current = original + np.array([0., 0., angle*i/n])
                yield current.copy()

    def check_rotation(self, voxels, proprio, *, start_pose, delta_yaw, held_objects=None):
        """Check the specified signed angular arc, without synthetic translation."""
        try:
            start = np.asarray(start_pose, float)
            if start.shape != (3,):
                raise ValueError('Invalid rotation start pose')
            end_yaw = float(start[2]) + float(delta_yaw)
        except (ValueError, TypeError) as exc:
            return {'status': 'unsupported', 'reason': str(exc), 'physically_verified': False,
                    'posture_actions': [], 'known_occupied_only': self.known_occupied_only}
        return self.check_path(voxels, [], proprio, start_pose=start,
                               held_objects=held_objects, end_yaw=end_yaw)

    def check_motion(self, voxels, proprio, *, start_pose, velocity, duration, held_objects=None):
        """Check the actual constant body-frame twist over its maximum hold time."""
        from mobilerua.planning.navigation.common.heading_control import rollout_twist
        try:
            poses = rollout_twist(start_pose, velocity, duration,
                translation_step=min(self.translation_step, self.sampling_margin),
                angular_step=self.angular_step/2)
        except (ValueError, TypeError, OverflowError) as exc:
            return {'status': 'unsupported', 'reason': str(exc), 'physically_verified': False,
                    'posture_actions': [], 'known_occupied_only': self.known_occupied_only}
        return self.check_path(voxels, [], proprio, start_pose=start_pose,
                               held_objects=held_objects, trajectory_poses=poses)

    def _trajectory_poses(self, poses, radius):
        """Refine measured rollout chords to the existing sweep sampling bounds."""
        yield poses[0].copy()
        angle_step = min(self.angular_step, 2*self.sampling_margin/max(radius, 1e-6))
        for start, end in zip(poses[:-1], poses[1:]):
            delta = end-start
            count = max(1, math.ceil(np.linalg.norm(delta[:2])/min(self.translation_step, self.sampling_margin)),
                        math.ceil(abs(delta[2])/angle_step))
            for i in range(1, count+1):
                yield start + delta*(i/count)

    def check_path(self, voxels, path_xy, proprio, *, start_pose, posture=None, held_objects=None, keep_heading=False, end_yaw=None, trajectory_poses=None):
        """Return JSON report. None/[] held_objects asserts empty hands.

        path_xy: map-frame metres; start_pose: permitted estimated [x,y,yaw].
        posture is partial dict trunk(4), left(7), right(7); transition included.
        Optional end_yaw adds a signed, unwrapped final rotation at the path endpoint.
        trajectory_poses supplies explicit unwrapped SE(2) samples, starting at
        start_pose, instead of constructing a turn-then-straight path.
        """
        base = {'physically_verified': False, 'posture_actions': [],
                'known_occupied_only': self.known_occupied_only}
        try:
            held = self._held(held_objects)
        except (ValueError, TypeError) as exc:
            return {**base, 'status': 'unsupported', 'reason': str(exc)}
        try:
            start = np.asarray(start_pose, float)
            path = np.asarray(path_xy, float).reshape(-1, 2)
            if start.shape != (3,) or not np.isfinite(start).all() or not np.isfinite(path).all():
                raise ValueError('Invalid path/start pose')
            if end_yaw is not None and not np.isfinite(float(end_yaw)):
                raise ValueError('Invalid rotation end yaw')
            trajectory = None if trajectory_poses is None else np.asarray(trajectory_poses, float)
            if trajectory is not None:
                if (trajectory.ndim != 2 or trajectory.shape[1] != 3 or len(trajectory) < 2
                        or not np.isfinite(trajectory).all() or not np.allclose(trajectory[0], start, atol=1e-10, rtol=0)
                        or path.size or end_yaw is not None):
                    raise ValueError('Invalid explicit motion trajectory')
            size = _voxel_size(voxels)
            current = self._posture(proprio)
            goal = {k: np.asarray((posture or {}).get(k, v), float) for k, v in current.items()}
            self._validate(current)
            self._validate(goal)
        except (ValueError, KeyError, TypeError) as exc:
            return {**base, 'status': 'unsupported', 'reason': str(exc)}
        initial_caps = self._capsules(current, start, held)
        initial = set() if self.known_occupied_only else {
            tuple(key) for cap in initial_caps for key in
            np.floor(self._cells(cap, size)/size).astype(np.int64)}
        cell_volume = float(np.prod(size))
        inherited, new_unknown = set(), set()
        def uncertainty():
            if self.known_occupied_only:
                return {'inherited_unknown_cells': None,
                        'inherited_unknown_volume_m3': None,
                        'unknown_cells': None, 'unknown_volume_m3': None,
                        'initial_padded_cells': None, 'unknown_statistics_collected': False,
                        'unknown_policy': 'known_occupied_only: unknown ignored, not counted or rewritten; map not modified'}
            return {'inherited_unknown_cells': len(inherited),
                    'inherited_unknown_volume_m3': len(inherited)*cell_volume,
                    'unknown_cells': len(new_unknown),
                    'unknown_volume_m3': len(new_unknown)*cell_volume,
                    'initial_padded_cells': len(initial),
                    'unknown_policy': 'inherit only initial equally padded cells; map not modified'}
        # Sum of chain lengths bounds the lever arm of any revolute joint.
        chain_lengths = []
        for link in self.kin.links:
            length = 0.
            while link in self.kin.parent_joint:
                joint = self.kin.parent_joint[link]
                length += float(np.linalg.norm(joint.origin[:3, 3]))
                link = joint.parent
            chain_lengths.append(length)
        reach_bound = max(chain_lengths) + .2 + max((float(np.linalg.norm(o['center']))+o['radius'] for o in held), default=0.)
        changes = {k: abs(goal[k]-current[k]) for k in current}
        angular_sum = float(changes['trunk'].sum()+max(changes['left'].sum(), changes['right'].sum()))
        steps = max(1, int(math.ceil(max(float(np.max(v)) for v in changes.values())/self.joint_step)),
                    int(math.ceil(reach_bound*angular_sum/(2*self.sampling_margin))))
        actions = []
        first_unknown = None
        total = 0
        for i in range(steps+1):
            p = {k: current[k]+(goal[k]-current[k])*i/steps for k in current}
            report = self._check(voxels, self._capsules(p, start, held), initial, inherited, new_unknown)
            total += report['checked_cells']
            report.update(phase='posture_transition', sample=i)
            if report['status'] == 'blocked':
                return {**base, **report, **uncertainty()}
            if report['status'] == 'unknown' and first_unknown is None:
                first_unknown = report
            if i and any(np.any(goal[k] != current[k]) for k in current):
                actions.append({'action': 'posture', **{k: v.tolist() for k, v in p.items()}})
        goal_caps = self._capsules(goal, [0, 0, 0], held)
        turn_radius = max(max(np.linalg.norm(a[:2]), np.linalg.norm(b[:2]))+r for _, a, b, r in goal_caps)
        poses = (self._poses(path, start, turn_radius, keep_heading, end_yaw) if trajectory is None
                 else self._trajectory_poses(trajectory, turn_radius))
        for i, pose in enumerate(poses):
            report = self._check(voxels, self._capsules(goal, pose, held), initial, inherited, new_unknown)
            total += report['checked_cells']
            report.update(phase='path', sample=i, base_pose=pose.tolist())
            if report['status'] == 'blocked':
                return {**base, **report, **uncertainty()}
            if report['status'] == 'unknown' and first_unknown is None:
                first_unknown = report
        if first_unknown:
            return {**base, **first_unknown, **uncertainty()}
        return {**base, **uncertainty(), 'status': 'clear', 'checked_cells': total,
                'posture': {k: v.tolist() for k, v in goal.items()}, 'posture_actions': actions,
                'reason': ('No known occupied cells in sampled swept volume; unknown ignored, execution unverified'
                           if self.known_occupied_only else
                           'No occupied cells or new unknown swept cells; initial padded unknown inherited, execution unverified')}

    def choose_posture(self, voxels, path_xy, proprio, *, start_pose, held_objects=None, candidates=None, keep_heading=False):
        """Try current then explicit templates. All transitions are checked."""
        if candidates is None:
            folded = {'left': [0, .45, 0, -1.8, 0, 0, 0], 'right': [0, -.45, 0, -1.8, 0, 0, 0]}
            candidates = [('current', {}), ('folded', folded),
                          ('low_folded', {**folded, 'trunk': [1.55, -2.15, -.2, 0]})]
        reports = []
        for name, posture in candidates:
            report = self.check_path(voxels, path_xy, proprio, start_pose=start_pose,
                                     posture=posture, held_objects=held_objects, keep_heading=keep_heading)
            report['candidate'] = str(name)
            reports.append(report)
            if report['status'] == 'clear':
                return {**report, 'attempts': reports[:-1]}
        status = 'unsupported' if all(x['status'] == 'unsupported' for x in reports) else ('unknown' if any(x['status'] == 'unknown' for x in reports) else 'blocked')
        return {'status': status, 'physically_verified': False, 'posture_actions': [],
                'known_occupied_only': self.known_occupied_only,
                'unknown_policy': ('known_occupied_only: unknown ignored, not counted or rewritten; map not modified'
                                   if self.known_occupied_only else
                                   'inherit only initial equally padded cells; map not modified'),
                'attempts': reports}
