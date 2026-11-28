"""B1K forward/reverse route tracker."""
import json
import math
import time
import numpy as np
from mobilerua.planning.navigation.common.heading_control import HEADING_MODES, HeadingPreference, rollout_twist
from mobilerua.planning.navigation.common.navigation_reference import shift_pose, base_velocity, navigation_path_to_base
from mobilerua.planning.navigation.common.path_tracking import segment_is_safe

class StablePathTracker:
    """Reuse route geometry, never reuse a 3-D clearance certificate.

    ``checker`` is the existing TraversabilityChecker (strict/known-only is
    configured there). This class does not choose posture or alter thresholds.
    The caller may inspect ``traversability`` and handle a rejected posture.
    Instances are owned by one controller thread, not shared concurrently.
    """
    def __init__(self, *, lookahead=.45, max_speed=.16, speed_gain=.7,
                 control_dt=1/30, max_route_deviation=.25, heading_mode='auto',
                 action_hold_seconds=None, reference_offset_xy=(0., 0.)):
        action_hold_seconds = control_dt if action_hold_seconds is None else action_hold_seconds
        values = [lookahead, max_speed, speed_gain, control_dt, max_route_deviation]
        if (not np.isfinite(values+[action_hold_seconds]).all() or min(values) <= 0
                or action_hold_seconds < control_dt or heading_mode not in HEADING_MODES):
            raise ValueError('Tracker parameters must be finite and positive')
        self.lookahead = float(lookahead)
        self.max_speed = float(max_speed)
        self.speed_gain = float(speed_gain)
        self.control_dt = float(control_dt)
        self.max_route_deviation = float(max_route_deviation)
        self.heading_mode = heading_mode
        self.action_hold_seconds = float(action_hold_seconds)
        self.reference_offset_xy = np.asarray(reference_offset_xy, float)
        if self.reference_offset_xy.shape != (2,) or not np.isfinite(self.reference_offset_xy).all():
            raise ValueError('Invalid navigation reference offset')
        self.heading = HeadingPreference()
        self.reset()

    def reset(self):
        self._key = None
        self._route = None
        self._resolved_goal = None
        self._arc = None
        self._safe = None
        self._progress = 0.
        self._body_key = None
        self._heading_key = None
        self.heading.reset()

    def _point(self, arc):
        i = min(int(np.searchsorted(self._arc, arc, side='right'))-1, len(self._route)-2)
        i = max(i, 0)
        length = self._arc[i+1]-self._arc[i]
        f = np.clip((arc-self._arc[i])/max(length, 1e-12), 0., 1.)
        return self._route[i]+f*(self._route[i+1]-self._route[i])

    def _project(self, xy):
        # Only a nearby arc interval is eligible: a close hairpin farther along
        # the route must not silently skip intervening corners.
        best = None
        for i, (a, b) in enumerate(zip(self._route[:-1], self._route[1:])):
            if self._arc[i+1] < self._progress-.1 or self._arc[i] > self._progress+2*self.lookahead:
                continue
            d = b-a
            f = np.clip(float((xy-a)@d)/max(float(d@d), 1e-12), 0., 1.)
            point = a+f*d
            candidate = (float(np.linalg.norm(xy-point)), self._arc[i]+f*np.linalg.norm(d))
            if best is None or candidate < best:
                best = candidate
        return best if best is not None else (float('inf'), self._progress)

    def step(self, grid, voxels, checker, *, pose, proprio, goal, map_version,
             held_objects=None, localization_ok=True, tolerance=.05,
             clearance_enabled=True, heading_mode=None, goal_yaw=None, elapsed_seconds=None,
             goal_search_center=None):
        """Return a JSON record; rejected routes/checks have zero velocity.

        ``pose`` and route points refer to the navigation reference point;
        returned ``velocity`` is the native base_link twist after compensating
        its fixed offset. ``checked_motion_poses`` describes reference motion.
        Rotating motion uses that SE(2) sweep, including the async hold bound.
        With clearance_enabled=False only the 2-D footprint is checked;
        the 3-D report explicitly says disabled and the checker is not called.
        """
        began = time.perf_counter()
        result = {'velocity': [0., 0., 0.], 'status': 'unsupported', 'route': [],
                  'checked_path': [], 'traversability': None, 'route_reused': False,
                  'invalidation_reason': None, 'posture_or_held_changed': False,
                  'planning_seconds': 0., 'check_seconds': 0.,
                  'keep_heading': True, 'safety_report_reused': False,
                  'valid_control_period_seconds': self.control_dt,
                  'three_dimensional_clearance_enabled': bool(clearance_enabled),
                  'checked_motion_duration_seconds': self.action_hold_seconds,
                  'physically_verified': False}
        def finish(status, reason=None):
            result['status'] = status
            if reason is not None:
                result['reason'] = reason
            result['total_seconds'] = time.perf_counter()-began
            return result
        try:
            pose, q, goal = np.asarray(pose, float), np.asarray(proprio, float), np.asarray(goal, float)
            if pose.shape != (3,) or q.shape != (65,) or goal.shape != (2,):
                raise ValueError('Expected pose[3], proprio[65], goal[2]')
            if not all(np.isfinite(v).all() for v in (pose, q, goal)):
                raise ValueError('Nonfinite tracking input')
            if not np.isfinite(tolerance) or tolerance <= 0:
                raise ValueError('Tolerance must be finite and positive')
            if goal_search_center is not None:
                goal_search_center=np.asarray(goal_search_center,float)
                if goal_search_center.shape!=(2,) or not np.isfinite(goal_search_center).all():
                    raise ValueError('Invalid original navigation goal')
            mode = self.heading_mode if heading_mode is None else heading_mode
            dt = self.control_dt if elapsed_seconds is None else elapsed_seconds
            if (mode not in HEADING_MODES or not np.isfinite(dt) or dt < 0
                    or (goal_yaw is not None and not np.isfinite(goal_yaw))):
                raise ValueError('Invalid heading mode, final yaw or elapsed simulation time')
            held = [] if held_objects is None else held_objects
            body_key = (q[np.r_[3:11, 26:28, 30:38, 53:55, 57:61]].tobytes(),
                        json.dumps(held, sort_keys=True, allow_nan=False))
            result['posture_or_held_changed'] = self._body_key != body_key
            self._body_key = body_key
            key = (id(grid), id(voxels), repr(map_version), tuple(goal),
                   bool(grid.ignore_unknown), grid.config.resolution,
                   grid.config.robot_radius, tuple(grid.origin), bool(clearance_enabled))
        except (ValueError, TypeError, AttributeError) as exc:
            self.reset()
            return finish('unsupported', str(exc))
        result.update(pose=pose.tolist(), proprio=q.tolist(), held_objects=json.loads(json.dumps(held)),
                      map_version=map_version.item() if isinstance(map_version, np.generic) else map_version,
                      goal=goal.tolist(), requested_goal=goal.tolist(), goal_yaw=goal_yaw)
        native_pose = shift_pose(pose, -self.reference_offset_xy)
        result['base_link_pose'] = native_pose.tolist()
        result['reference_offset_base_xy_m'] = self.reference_offset_xy.tolist()
        if not localization_ok:
            self.reset()
            return finish('localization_unavailable', 'Metric localization is not valid')
        planning_at = time.perf_counter()
        reason = None
        if self._route is None:
            reason = 'new_route'
        elif self._key != key:
            reason = 'map_goal_or_policy_changed'
        else:
            distance, progress = self._project(pose[:2])
            if distance > self.max_route_deviation:
                reason = 'left_route_corridor'
            else:
                self._progress = max(self._progress, float(progress))
        if reason is not None:
            self._key, self._route, self._arc = key, None, None
            self._progress = 0.
            self._safe = np.asarray(grid.navigable()[0], bool).copy()
            self._resolved_goal = grid.resolve_navigation_goal(pose[:2], goal, safe=self._safe)
            if self._resolved_goal is None:
                result['planning_seconds'] = time.perf_counter()-planning_at
                return finish('unreachable', 'Blocked target has no reachable position within 1 m')
        requested_goal, goal = goal, self._resolved_goal.copy()
        adjustment_distance = float(np.linalg.norm(goal-requested_goal))
        adjusted = adjustment_distance > 1e-9
        result['goal'] = goal.tolist()
        result['goal_adjustment'] = (dict(requested_goal=requested_goal.tolist(),
            resolved_goal=goal.tolist(), distance_m=adjustment_distance, search_radius_m=1.)
            if adjusted else None)
        # An arrival tolerance must not put the actual stop outside the user's
        # one-metre bound when a replacement lies near that bound.
        inside_search_radius = (np.linalg.norm(goal_search_center-pose[:2]) <= 1.+1e-9
            if goal_search_center is not None else
            not adjusted or np.linalg.norm(requested_goal-pose[:2]) <= 1.+1e-9)
        if np.linalg.norm(goal-pose[:2]) < tolerance and inside_search_radius:
            result['planning_seconds'] = time.perf_counter()-planning_at
            self.reset()
            return finish('arrived')
        if reason is not None:
            try:
                path = grid.path(pose[:2], goal, max_snap=.5)
            except TimeoutError as error:
                result['planning_seconds'] = time.perf_counter()-planning_at
                return finish('planning_timeout', str(error))
            planner = getattr(grid, 'gpu_planner', None)
            if planner is not None:
                result['planner'] = dict(planner.report)
            if path is None:
                result['planning_seconds'] = time.perf_counter()-planning_at
                return finish('unreachable', 'Footprint A* returned no path')
            points = [pose[:2].copy(), *np.asarray(path, float)[1:], goal.copy()]
            route = [points[0]]
            for point in points[1:]:
                if np.linalg.norm(point-route[-1]) > 1e-9:
                    route.append(point)
            if len(route) < 2:
                result['planning_seconds'] = time.perf_counter()-planning_at
                return finish('unreachable', 'No nonzero route segment')
            self._route = np.asarray(route)
            self._arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(self._route, axis=0), axis=1))]
        result['route_reused'] = reason is None
        result['invalidation_reason'] = reason
        result['route'] = self._route.tolist()
        horizon = min(self._arc[-1], self._progress+self.lookahead)
        candidates = [(horizon, self._point(horizon))]
        candidates += [(float(s), p) for s, p in zip(self._arc, self._route)
                       if self._progress+1e-8 < s < horizon]
        candidates.sort(key=lambda item: item[0], reverse=True)
        aim = None
        for arc, candidate in candidates:
            if np.linalg.norm(candidate-pose[:2]) > 1e-8 and segment_is_safe(grid, self._safe, pose[:2], candidate):
                aim = candidate
                result['aim_arc_m'] = float(arc)
                break
        result['planning_seconds'] = time.perf_counter()-planning_at
        if aim is None:
            self._route = None
            return finish('blocked', 'No footprint-safe local segment; route invalidated')
        segment = [pose[:2].tolist(), aim.tolist()]
        result['lookahead_path'] = segment
        heading_key = (tuple(goal), mode, goal_yaw)
        if self._heading_key != heading_key:
            self.heading.reset()
            self._heading_key = heading_key
        delta = aim-pose[:2]
        distance = float(np.linalg.norm(delta))
        remaining = float(self._arc[-1]-self._progress)
        heading = self.heading.step(path_yaw=math.atan2(delta[1], delta[0]), yaw=pose[2],
            remaining=remaining, dt=dt, mode=mode, goal_yaw=goal_yaw)
        result.update(heading)
        speed = min(self.max_speed, self.speed_gain*float(np.linalg.norm(goal-pose[:2])),
                    distance/self.action_hold_seconds)*heading['heading_speed_scale']
        cs, sn = math.cos(pose[2]), math.sin(pose[2])
        xy = np.array([[cs, sn], [-sn, cs]]) @ (delta/distance*speed)
        velocity = np.r_[xy, heading['yaw_rate']]
        # A held body-frame velocity curves as yaw changes. Check its actual XY
        # rollout, even when the original lookahead connector was admissible.
        for scale in (1., .5, .25, 0.):
            candidate = np.r_[xy*scale, velocity[2]]
            poses = rollout_twist(pose, candidate, self.action_hold_seconds)
            if all(segment_is_safe(grid, self._safe, a[:2], b[:2]) for a, b in zip(poses[:-1], poses[1:])):
                velocity = candidate
                result['footprint_speed_scale'] = scale
                break
        else:
            self.heading.previous_omega = 0.
            return finish('blocked', 'Held twist leaves the admissible footprint grid')
        keep_heading = bool(abs(velocity[2]) < 1e-12)
        result['keep_heading'] = keep_heading
        result['checked_motion_poses'] = poses.tolist()
        result['checked_path'] = segment if keep_heading else poses[:, :2].tolist()
        native_velocity = base_velocity(velocity, self.reference_offset_xy)
        if clearance_enabled:
            check_at = time.perf_counter()
            try:
                if keep_heading:
                    native_path = navigation_path_to_base(segment, native_pose, self.reference_offset_xy)
                    report = checker.check_path(voxels, native_path, q.copy(), start_pose=native_pose.copy(),
                                                held_objects=held, keep_heading=True)
                else:
                    report = checker.check_motion(voxels, q.copy(), start_pose=native_pose.copy(),
                        velocity=native_velocity.copy(), duration=self.action_hold_seconds, held_objects=held)
            except Exception as exc:
                result['check_seconds'] = time.perf_counter()-check_at
                return finish('unsupported', 'Local swept-volume check failed: '+str(exc))
            result['check_seconds'] = time.perf_counter()-check_at
        else:
            report = {'status': 'disabled', 'physically_verified': False,
                      'three_dimensional_clearance_enabled': False,
                      'reason': '3-D swept-volume checking disabled by run configuration; only 2-D footprint checked'}
        result['traversability'] = report
        if clearance_enabled and report.get('status') != 'clear':
            self.heading.previous_omega = 0.
            return finish(report.get('status', 'unsupported'), 'Local swept volume is not clear')
        result['reference_velocity'] = velocity.tolist()
        result['velocity'] = native_velocity.tolist()
        result['execution_direction_map'] = (delta/distance).tolist()
        result['execution_yaw_rad'] = float(pose[2])
        result['remaining_route_m'] = remaining
        return finish('moving')
