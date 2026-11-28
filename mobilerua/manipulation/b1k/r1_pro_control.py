"""Drive upstream action generators on the existing public observation loop."""
from copy import deepcopy
import inspect
import json
import os
from pathlib import Path
import secrets
import time

import numpy as np

from mobilerua.transport.b1k.files import write_json
from mobilerua.runtime.b1k.support.common import append
from mobilerua.commands.b1k.r1_pro_tools import tool_module
from mobilerua.robots.r1_pro.sensors import MAX_UNCONFIRMED_HELD_WIDTH_M
from mobilerua.robots.r1_pro.control.controller import JointController
from mobilerua.robots.r1_pro.control.observation import Observation, Snapshot
from mobilerua.robots.r1_pro.control.initialization import EpisodeGraspPrepController
from mobilerua.robots.r1_pro.geometry.tracked_object_distance import TrackedObjectDistanceMemory, tracker_frame_from_allowed_observation


class RoboHarnessControl(JointController):
    """All physical state comes from RGB-D, proprioception and the step clock."""

    def __init__(self, policy):
        self.policy = policy
        self.task_name = policy.task
        self._official_adapter = Observation()
        super().__init__(proprio_provider=self._official_adapter.proprio_vector,
            hold_action_provider=self._official_adapter.hold_action,
            eef_pose_provider=self._official_adapter.eef_pose, robot_dof=8)
        self.world = self
        self._official_tracked_object_distances = TrackedObjectDistanceMemory()
        self.initializer = EpisodeGraspPrepController(arm_dof=8)
        self.result = None
        self.last_result = None
        self.image_id = None
        self.execution = None
        self._primitive_execution_clock = None
        self.wide_grasp_steps = {'left': None, 'right': None}
        self.session_id = policy.config['human_session_id']
        self.workspace = policy.directory / 'primitives/roboharness'
        self.workspace.mkdir(parents=True, exist_ok=True)
        state = self.workspace / '.runtime'
        state.mkdir(exist_ok=True)
        (state / 'compile').mkdir(exist_ok=True)
        # Warp initializes lazily, after the source's short-lived /proc/fd
        # compilation window closes. Its cache must use a persistent NAS path.
        warp_cache = self.workspace / 'cache/warp'
        warp_cache.mkdir(parents=True, exist_ok=True)
        (state / 'plan.key').write_text(secrets.token_hex(32) + '\n')
        trajectories = policy.directory / 'roboharness'
        trajectories.mkdir(exist_ok=True)
        numerical_python = policy.config.get('ik_python', os.environ.get('BEHAVIOR_PYTHON'))
        if numerical_python is None:
            numerical_python = policy.config.get('curobo_python', os.environ.get('CUROBO_PYTHON'))
        config = dict(workspace=str(self.workspace), state_dir=str(state),
            session_id=self.session_id, episode_id=self.episode_id(),
            trajectory_dir=str(trajectories), numerical_python=numerical_python,
            compile_tmp=str(state / 'compile'), task_name=policy.task)
        write_json(self.workspace / '.session.json', config)
        os.environ.update(ROBOT_WORKSPACE=str(self.workspace),
            ROBOT_RECORDINGS=str(trajectories / 'recordings'),
            ROBOT_COMPILE_TMP=str(state / 'compile'),
            WARP_CACHE_PATH=str(warp_cache),
            BEHAVIOR_EVAL_TEST_ROBOT_PROFILE='r1pro_8dof_hf250',
            BEHAVIOR_EVAL_TEST_ENABLE_WRIST_ROLL_TOOL='0')
        if os.environ.get('CUDA_VISIBLE_DEVICES'):
            os.environ['IK_FILTER_CUDA_VISIBLE_DEVICES']=os.environ['CUDA_VISIBLE_DEVICES']
        if numerical_python:
            os.environ['BEHAVIOR_PYTHON'] = str(numerical_python)

    def update(self, obs, step):
        raw = {'robot::proprio': np.asarray(obs.get('native_proprio', obs['proprio']))}
        for role in ('head', 'left_wrist', 'right_wrist'):
            raw[role + '::rgb'] = obs[role + '_rgb']
            if role + '_depth' in obs:
                raw[role + '::depth_linear'] = obs[role + '_depth']
        if 'camera_relative_poses' in obs:
            raw['robot::cam_rel_poses'] = obs['camera_relative_poses']
        else:
            from scipy.spatial.transform import Rotation
            q = np.asarray(obs['proprio'])
            cameras = []
            for role in ('left_wrist', 'right_wrist', 'head'):
                arm = q[3:11] if role == 'left_wrist' else q[30:38]
                transform = self.policy.kin.camera_fk(role, q[57:61], arm)
                # camera_fk uses optical axes; the evaluator pose is the USD camera frame.
                transform = transform.copy()
                transform[:3, :3] = transform[:3, :3] @ np.diag([1., -1., -1.])
                cameras.extend([*transform[:3, 3], *Rotation.from_matrix(transform[:3, :3]).as_quat()])
            raw['robot::cam_rel_poses'] = np.asarray(cameras)
        previous = self._official_adapter.current.sequence
        self._official_adapter.current = Snapshot(raw, int(step) + 1, time.time(), self.episode_id())
        if previous != int(step) + 1:
            self.reconcile_base_odometry_from_proprio(1. / 30.)
            frame = tracker_frame_from_allowed_observation(raw, sequence=int(step) + 1,
                timestamp_s=self._official_adapter.current.received_ts, episode_id=self.episode_id(),
                base_xy_yaw=self.policy_local_base_pose(), copy_arrays=False)
            self._official_tracked_object_distances.ingest(frame, copy_frame=False)

    def set_result(self, result):
        self.result = result
        return result

    def log(self, message):
        append(self.policy.directory / 'roboharness_events.jsonl',
            dict(step=self.policy.t, message=str(message)))

    set_status = log

    def get_last_result(self):
        return self.result

    def is_cancelled(self):
        runtime = getattr(self.policy, 'primitive_runtime', None)
        return runtime is not None and runtime.cancelled.is_set()

    def raise_if_cancelled(self, where=''):
        if self.is_cancelled():
            raise InterruptedError('Cancelled RoboHarness operation: ' + where)

    def capture(self):
        saved = self.result
        try:
            tool_module('capture_head_camera').actions(self, session_id=self.session_id)
            result = self.result or {}
            if not result.get('ok'):
                raise RuntimeError('Head capture failed: ' + str(result.get('error')))
            self.image_id = result['image_id']
            return result
        finally:
            self.result = saved

    def start(self, name, arguments, *, deadline_clock=None):
        if deadline_clock is not None and (name != 'reset_body' or
                self.policy.config.get('purpose') != 'infrastructure_probe'):
            raise ValueError('Recorded deadlines are restricted to reset_body probes')
        self._primitive_execution_clock = deadline_clock
        self.result = None
        module = tool_module(name)
        values = dict(arguments)
        signature = inspect.signature(module.actions)
        if ('session_id' in signature.parameters or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in signature.parameters.values())):
            values['session_id'] = self.session_id
        produced = module.actions(self, **values)
        self.execution = ToolExecution(self, name, produced, deadline_clock=deadline_clock)
        return self.execution

    def adopt_targets(self):
        """Subsequent navigation preserves the body and finger intent actually left by the tool."""
        self.policy.arm_targets = {arm: np.asarray(self.arm_pin_qpos_list(arm)
            or self.arm_qpos_list(arm), float) for arm in ('left', 'right')}
        self.policy.trunk_target = np.asarray(self.trunk_pin_qpos_list(), float)
        self.policy.grips = {arm: -1. if self.gripper_close_keepalive_active(arm) else 1.
            for arm in ('left', 'right')}

    def record_wide_grasp(self, result):
        arm = result.get('arm')
        if arm not in self.wide_grasp_steps or not (result.get('ok') and result.get('grasp_confirmed')):
            return
        positions = result['gripper_qpos_after']
        if sum(abs(position) for position in positions) < MAX_UNCONFIRMED_HELD_WIDTH_M:
            self.wide_grasp_steps[arm] = None
            return
        # A stationary fully open gripper alone is ambiguous. Reuse the
        # upstream wrist-depth component evidence from the same closing tool.
        evidence = result.get('wrist_opening_depth_evidence') or {}
        component = evidence.get('spanning_component') or {}
        thresholds = evidence.get('thresholds') or {}
        supported = bool(evidence.get('ok') and component and thresholds and
            component['point_count'] >= thresholds['min_component_points'] and
            component['side_0_point_count'] >= thresholds['min_side_points'] and
            component['side_1_point_count'] >= thresholds['min_side_points'] and
            component['center_point_count'] >= thresholds['min_center_points'])
        confirmed = result.get('wrist_depth_contact_used') or supported
        self.wide_grasp_steps[arm] = self._official_adapter.current.sequence - 1 if confirmed else None


class ToolExecution:
    def __init__(self, controller, name, produced, *, deadline_clock=None):
        self.controller = controller
        self.deadline_clock = deadline_clock
        self.name = name
        self.generator = produced if inspect.isgenerator(produced) else None
        self.action = None
        self.steps = 0
        self.done = False

    def advance(self):
        if self.done:
            return self.outcome()
        try:
            if self.generator is None:
                raise StopIteration
            self.action = np.asarray(next(self.generator), np.float32)
            self.steps += 1
            return None
        except StopIteration:
            self.done = True
            self._finish_deadline()
            self.controller.last_result = deepcopy(self.controller.result or {})
            if self.name == 'close_gripper':
                self.controller.record_wide_grasp(self.controller.last_result)
            self.controller.adopt_targets()
            return self.outcome()
        except Exception as error:
            self.cancel(type(error).__name__ + ': ' + str(error))
            return self.outcome()

    def cancel(self, reason):
        if self.generator is not None:
            self.generator.close()
        self.done=True
        self.controller.result=dict(ok=False,error=str(reason))
        self._finish_deadline()
        self.controller.last_result=deepcopy(self.controller.result)
        self.controller.adopt_targets()

    def _finish_deadline(self):
        if self.deadline_clock is None:
            return
        self.controller.result = dict(self.controller.result or {},
            primitive_replay_deadline=self.deadline_clock.report())
        if self.controller._primitive_execution_clock is self.deadline_clock:
            self.controller._primitive_execution_clock = None

    def outcome(self):
        payload = deepcopy(self.controller.result or {})
        ok = bool(payload.get('ok', not payload.get('error')))
        reached=bool(payload.get('reached',payload.get('open_target_reached',ok)))
        return dict(ok=ok, reached=reached, status='completed' if ok else 'blocked',
            reason=payload.get('error'), steps_used=self.steps,
            tool=self.name, tool_result=payload)


R1ProControl = RoboHarnessControl
