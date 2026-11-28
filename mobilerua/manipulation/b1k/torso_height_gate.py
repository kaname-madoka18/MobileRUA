"""Measured public-FK height prerequisite; no simulator or image access."""
from collections import deque
import numpy as np
from mobilerua.manipulation.b1k.torso_height import TorsoHeightPlanner
from mobilerua.planning.navigation.clearance import TraversabilityChecker


class TorsoHeightGate:
    STARTUP_ARM_SPEED = .6
    STARTUP_TRUNK_SPEED = .3
    STARTUP_TRACKING_TOLERANCE = .03
    STARTUP_MAX_ADVANCE_SECONDS = .2

    def __init__(self, kin, config):
        self.clearance_enabled = bool(config.get('three_dimensional_clearance_enabled', True))
        self.enabled = bool(config.get('torso_height_rule_enabled', False))
        self.height_reference = config.get('torso_height_reference', 'constrained_travel')
        self.startup_fraction = float(config.get('torso_startup_height_fraction', .5))
        self.simulation_hz = float(config.get('control_hz', 30))
        if not np.isfinite(self.simulation_hz) or self.simulation_hz <= 0:
            raise ValueError('control_hz must be finite and positive')
        if self.enabled and (self.height_reference != 'constrained_travel' or self.startup_fraction != .5):
            raise ValueError('Torso rule supports constrained_travel at fraction 0.5')
        self.planner = TorsoHeightPlanner(kin)
        self.checker = TraversabilityChecker(kin, ignore_unknown=True)
        self.state = 'pending' if self.enabled else 'disabled'
        self.mode = None
        self.plan = None
        self.index = 0
        self.stable = 0
        self.elapsed = 0
        self.checked = False
        self.floor_intent = False
        self.minimum_target = None
        self.initial_height = None
        self.failure = None
        self.startup_times = None

    @property
    def active(self):
        return self.state == 'lowering'

    def height(self, q):
        return float(self.planner.height(q))

    def at_minimum(self, q):
        if self.state != 'ready' or self.mode != 'minimum' or self.minimum_target is None:
            return False
        q = np.asarray(q, float)
        trunk = q[57:61]
        # Identical repeated queries cannot flush a drift sample from history.
        previous = self.minimum_window[-1] if self.minimum_window else trunk
        adjacent_ok = np.max(np.abs(trunk-previous)) <= .0005
        if not np.array_equal(trunk, previous):
            self.minimum_window.append(trunk.copy())
        span_ok = not self.minimum_window or np.max(np.ptp(np.asarray(self.minimum_window), axis=0)) <= .001
        trunk_ok = np.max(np.abs(trunk-self.final_target[:4])) <= .003
        if (not trunk_ok or not adjacent_ok or not span_ok
                or abs(self.height(q)-self.minimum_target) > .005
                or not np.isfinite(q).all()
                or np.max(np.abs(q[:3])) >= .01
                or np.max(np.abs(q[61:65])) >= .1):
            # Returning through the same height cannot resurrect an old certificate.
            self.state = 'minimum_invalidated'
            return False
        return True

    def start(self, q, mode, *, lean_forward_degrees=None):
        if self.initial_height is None:
            self.initial_height = self.height(q)
        self.mode = mode
        if mode == 'minimum':
            self.minimum_target = None
            self.floor_intent = True
        options = {}
        if lean_forward_degrees is not None:
            options['lean_forward_degrees'] = lean_forward_degrees
        self.plan = self.planner.plan(q, mode=mode,
            reference_height_m=self.initial_height if mode == 'half' else None, **options)
        q = np.asarray(q, float)
        final = {'trunk': q[57:61].copy(), 'left': q[3:11].copy(), 'right': q[30:38].copy()}
        if self.plan.get('postures'):
            final.update(self.plan['postures'][-1])
        if self.plan.get('target_trunk') is not None:
            final['trunk'] = self.plan['target_trunk']
        self.final_target = np.r_[final['trunk'], final['left'], final['right']].astype(float)
        self.index = self.stable = self.elapsed = 0
        self.checked = False
        self.previous_actual = None
        self.position_window = deque(maxlen=8)
        self.minimum_window = deque(maxlen=8)
        self.failure = None
        self.startup_times = None
        if self.plan.get('status') not in ('planned', 'clamped'):
            self.state = 'failed'
            self.failure = self.plan.get('reason', 'Height planning failed')
        elif not np.isfinite(float(self.plan.get('target_height_m', float('nan')))):
            self.state = 'failed'; self.failure = 'Nonfinite height target'
        else:
            self.state = 'lowering'
            if mode == 'minimum':
                self.minimum_target = float(self.plan['target_height_m'])
                self.floor_intent = True
            if self.plan.get('execution_profile') == 'continuous_time_v1':
                self._start_trajectory(q)
        return self.report(q)

    @staticmethod
    def _posture(vector):
        return dict(trunk=vector[:4].tolist(), left=vector[4:11].tolist(), right=vector[11:].tolist())

    def _start_trajectory(self, q):
        initial = np.r_[q[57:61], q[3:11], q[30:38]]
        self.startup_nodes = np.array([initial, *[
            np.r_[p['trunk'], p['left'], p['right']] for p in self.plan['postures']]])
        speed = np.r_[np.full(4, self.STARTUP_TRUNK_SPEED), np.full(14, self.STARTUP_ARM_SPEED)]
        durations = np.max(np.abs(np.diff(self.startup_nodes, axis=0))/speed, axis=1)
        self.startup_times = np.r_[0., np.cumsum(durations)]
        self.startup_time = 0.
        self.startup_command = initial.copy()
        self.startup_phases = self.plan['phase_end_indices']
        self.startup_phase = 0
        self.startup_stall_steps = 0
        self.startup_tracking_error = 0.

    def _trajectory_target(self, q, actual, quiet, voxels, pose, held, elapsed_steps):
        """Traverse screened samples in simulation time; never bank time while lagging."""
        self.startup_tracking_error = float(np.max(np.abs(actual-self.startup_command)))
        boundary = self.startup_phases[self.startup_phase]
        boundary_time = self.startup_times[boundary]
        at_boundary = self.startup_time >= boundary_time-1e-10
        if at_boundary:
            self.stable = self.stable+1 if quiet and self.startup_tracking_error <= .003 else 0
            if self.stable >= 2:
                self.startup_phase += 1
                self.stable = self.elapsed = self.startup_stall_steps = 0
                self.position_window.clear()
                boundary = self.startup_phases[self.startup_phase]
                boundary_time = self.startup_times[boundary]
                at_boundary = False
        if not at_boundary and self.startup_tracking_error <= self.STARTUP_TRACKING_TOLERANCE:
            duration = min(elapsed_steps/self.simulation_hz, self.STARTUP_MAX_ADVANCE_SECONDS)
            candidate_time = min(boundary_time, self.startup_time+duration)
        else:
            candidate_time = self.startup_time
        next_index = min(int(np.searchsorted(self.startup_times, candidate_time+1e-10, side='right')-1), boundary)
        if candidate_time >= boundary_time-1e-10:
            command = self.startup_nodes[boundary].copy()
        else:
            segment = min(next_index, len(self.startup_nodes)-2)
            duration = self.startup_times[segment+1]-self.startup_times[segment]
            fraction = (candidate_time-self.startup_times[segment])/duration
            command = self.startup_nodes[segment]+fraction*(self.startup_nodes[segment+1]-self.startup_nodes[segment])
        # A decimated control update can span several 0.025-rad screening nodes.
        # Retain every intermediate environment/held-object check before issuing it.
        if self.clearance_enabled:
            for vector in [*self.startup_nodes[self.index+1:next_index+1], command]:
                report = self.checker.check_path(voxels, [np.asarray(pose)[:2].tolist()], q,
                    start_pose=pose, posture=self._posture(vector), held_objects=held)
                self.last_check = report
                if report['status'] != 'clear':
                    self.state = 'failed'; self.failure = 'Height prerequisite clearance: '+report['status']
                    return None
        else:
            self.last_check = {'status': 'disabled', 'physically_verified': False,
                'reason': 'three_dimensional_clearance_enabled=false; no 3D torso environment or held sweep executed'}
        self.startup_stall_steps = (0 if candidate_time > self.startup_time+1e-10
                                   else self.startup_stall_steps+elapsed_steps)
        if self.startup_stall_steps >= 240:
            self.state = 'failed'; self.failure = 'Height prerequisite measured joint tracking failed'
            return None
        self.startup_time = candidate_time
        self.startup_command = command
        self.index = next_index
        if self.index == len(self.plan['postures']):
            self.stable = self.elapsed = 0
            self.position_window.clear()
        return self._posture(command)

    def report(self, q):
        return {'clearance_enabled': self.clearance_enabled, 'last_check': getattr(self, 'last_check', None),
                'enabled': self.enabled, 'state': self.state, 'mode': self.mode,
                'initial_height_m': self.initial_height, 'actual_height_m': self.height(q),
                'planning_status': None if self.plan is None else self.plan.get('status'),
                'requested_height_m': None if self.plan is None else self.plan.get('requested_height_m'),
                'minimum_is_constrained': True,
                'height_reference': self.height_reference, 'startup_fraction': self.startup_fraction,
                'target_height_m': None if self.plan is None else self.plan.get('target_height_m'),
                'requested_lean_forward_degrees': None if self.plan is None else self.plan.get('requested_lean_forward_degrees'),
                'target_upper_pitch_degrees': None if self.plan is None else self.plan.get('target_upper_pitch_degrees'),
                'minimum_pickup_target_m': self.minimum_target,
                'planned_range_min_height_m': None if self.plan is None else self.plan.get('range_min_height_m', self.plan.get('minimum_height_m')),
                'planned_range_max_height_m': None if self.plan is None else self.plan.get('range_max_height_m', self.plan.get('maximum_height_m')),
                'normalized_fraction': None if self.plan is None else self.plan.get('normalized_fraction'),
                'bounds_scope': None if self.plan is None else self.plan.get('bounds_scope'),
                'posture_index': self.index,
                'execution_profile': None if self.plan is None else self.plan.get('execution_profile', 'measured_waypoints_v1'),
                'trajectory_time_seconds': getattr(self, 'startup_time', None) if self.startup_times is not None else None,
                'trajectory_duration_seconds': float(self.startup_times[-1]) if self.startup_times is not None else None,
                'trajectory_tracking_error_rad': getattr(self, 'startup_tracking_error', None) if self.startup_times is not None else None,
                'trajectory_arm_speed_rad_s': self.STARTUP_ARM_SPEED if self.startup_times is not None else None,
                'trajectory_trunk_speed_rad_s': self.STARTUP_TRUNK_SPEED if self.startup_times is not None else None,
                'stable_samples': self.stable, 'reason': self.failure,
                'position_window_range_rad': (float(np.max(np.ptp(np.asarray(self.position_window), axis=0)))
                    if getattr(self, 'position_window', None) else None),
                'raw_joint_velocity_limit_rad_s': .1,
                'floor_pickup': self.floor_intent, 'physical_grasp_success': False}

    def advance(self, q, voxels, pose, held, elapsed_steps=1):
        """Return one checked setpoint; success requires subsequent measured samples."""
        q = np.asarray(q, float)
        if not self.active:
            return None
        if q.shape != (65,) or not np.isfinite(q).all():
            self.state = 'failed'; self.failure = 'Nonfinite or invalid joint feedback'
            return None
        stages = self.plan['postures']
        actual = np.r_[q[57:61], q[3:11], q[30:38]]
        quiet = (self.previous_actual is not None and
                 np.max(np.abs(actual-self.previous_actual)) <= .0005 and
                 np.max(np.abs(q[:3])) < .01 and
                 np.max(np.abs(np.r_[q[11:19], q[38:46], q[61:65]])) < .1)
        self.previous_actual = actual.copy()
        self.position_window.append(actual.copy())
        if self.index >= len(stages):
            self.elapsed += elapsed_steps
            joint_ok = np.max(np.abs(actual-self.final_target)) <= .003
            self.stable = self.stable + 1 if quiet and joint_ok and abs(self.height(q)-float(self.plan['target_height_m'])) <= .005 else 0
            span_ok = len(self.position_window) == 8 and np.max(np.ptp(np.asarray(self.position_window), axis=0)) <= .001
            if self.stable >= 8 and span_ok:
                self.state = 'ready'
                self.minimum_window = deque((row[:4].copy() for row in self.position_window), maxlen=8)
            elif self.elapsed >= 240:
                self.state = 'failed'; self.failure = 'Measured FK height did not stabilize'
            return None
        if self.startup_times is not None:
            return self._trajectory_target(q, actual, quiet, voxels, pose, held, elapsed_steps)
        posture = {k: stages[self.index][k] for k in ('trunk', 'left', 'right')}
        if not self.checked:
            if not self.clearance_enabled:
                self.last_check = {'status': 'disabled', 'physically_verified': False,
                    'reason': 'three_dimensional_clearance_enabled=false; no 3D torso environment or held sweep executed'}
            else:
                report = self.checker.check_path(voxels, [np.asarray(pose)[:2].tolist()], q,
                    start_pose=pose, posture=posture, held_objects=held)
                self.last_check = report
                if report['status'] != 'clear':
                    self.state = 'failed'; self.failure = 'Height prerequisite clearance: '+report['status']
                    return None
            self.checked = True
        target = np.r_[posture['trunk'], posture['left'], posture['right']]
        actual = np.r_[q[57:61], q[3:11], q[30:38]]
        self.elapsed += elapsed_steps
        self.stable = self.stable + 1 if quiet and np.max(np.abs(actual-target)) <= .003 else 0
        if self.stable >= 2:
            self.index += 1; self.stable = self.elapsed = 0; self.checked = False
            self.position_window.clear()
        elif self.elapsed >= 240:
            self.state = 'failed'; self.failure = 'Height prerequisite measured joint tracking failed'
        return posture
