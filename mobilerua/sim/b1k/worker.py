"""Official B1K evaluator with separate policy process and four continuous video tracks."""
from __future__ import annotations
from mobilerua.config.b1k.paths import ROOT

import argparse
from contextlib import contextmanager, nullcontext
import hashlib
import json
import os
from pathlib import Path
import pickle
import select
import signal
import struct
import subprocess
import sys
import time
import traceback

from mobilerua.transport.b1k.files import write_json
from mobilerua.runtime.b1k.support.common import append, now
from mobilerua.runtime.b1k.runtime_options import recording_options, native_step_limit, policy_environment

DRIVER_SOURCE = Path(__file__).read_bytes()


class TaskDeadline(Exception):
    pass


class AgentFinished(Exception):
    pass


def render_observation(evaluator, render, *, updates=1):
    """Refresh native observations after a render without advancing physics."""
    for _ in range(updates):
        render()
    observations, _ = evaluator.env.get_obs()
    state=evaluator.instance_eval_states[0]
    state.obs=evaluator._preprocess_obs(observations,state)
    return evaluator._batch_obs()



class PolicyBudgetClosed(TaskDeadline):
    """Budget expired at policy IPC / pre-action boundary, never inside env.step."""


_DEADLINE_STATE = None


def request_deadline(*_):
    if _DEADLINE_STATE is not None:
        _DEADLINE_STATE['deadline_requested'] = True
    else:
        raise TaskDeadline('Configured cumulative task wall-clock budget reached')


@contextmanager
def cooperative_deadline():
    global _DEADLINE_STATE
    previous = _DEADLINE_STATE
    state = {'deadline_requested': False}
    _DEADLINE_STATE = state
    try:
        yield state
    finally:
        _DEADLINE_STATE = previous


def budget_due(bridge):
    from mobilerua.runtime.b1k.support.execution_budget import effective_deadline
    return time.monotonic() >= effective_deadline(bridge) or bool(
        _DEADLINE_STATE is not None and _DEADLINE_STATE['deadline_requested'])


def native_boundary_step(evaluator, active_env_indices):
    """Original batched action flow with policy-only graceful truncation boundaries."""
    import torch
    bridge = evaluator.policy
    evaluation_clock=getattr(bridge,'official_evaluation_clock',None)
    def close(reason, extra_tick):
        bridge.closure = {'reason': reason, 'closure_tick': extra_tick,
                          'physical_action_steps': bridge.executed_steps,
                          'policy_action_count': bridge.action_count,
                          'native_steps_preserved': True}
        if evaluation_clock is not None:
            write_json(bridge.directory/'official_timing.json',evaluation_clock.report())
        return torch.zeros(evaluator.num_envs, dtype=torch.bool), torch.ones(evaluator.num_envs, dtype=torch.bool)
    runtime=getattr(bridge,'scene_runtime',None)
    if runtime is not None and runtime.poll() is not None:
        return close('same_task_scene_reload',1)
    if budget_due(bridge):
        return close('task_deadline_before_policy', 1)
    # Only this call can deliver a policy boundary closure. env/metrics below
    # are deliberately outside the catch and retain their real exceptions.
    cycle_started=time.perf_counter()
    native_timing=getattr(bridge,'native_stage_timing',None)
    if native_timing is not None:
        native_timing.bind_evaluator(evaluator)
        native_timing.reset()
    observation = evaluator._batch_obs()
    observation_finished=time.perf_counter()
    if evaluation_clock is not None:evaluation_clock.begin_query()
    try:
        batched_action = bridge.forward(obs=observation)
    except AgentFinished:
        return close('agent_finished', 1)
    except PolicyBudgetClosed:
        return close('task_deadline_policy_boundary', 1)
    finally:
        if evaluation_clock is not None:evaluation_clock.end_query()
    if evaluation_clock is not None and evaluation_clock.expired:
        return close(evaluation_clock.failure_reason or 'episode_wall_budget',1)
    forward_finished=time.perf_counter()
    if batched_action.ndim == 1:
        batched_action = batched_action.unsqueeze(0)
    action_dim = evaluator.instance_eval_states[0].env_accessor.robot.action_dim
    actions = torch.zeros((evaluator.num_envs, action_dim), dtype=torch.float32)
    for env_idx in active_env_indices:
        actions[env_idx] = batched_action[env_idx].to(actions.dtype)
    begin_velocity=getattr(bridge,'begin_velocity_interval',None)
    end_velocity=getattr(bridge,'end_velocity_interval',None)
    if begin_velocity is not None:begin_velocity()
    if evaluation_clock is not None:evaluation_clock.begin_step()
    try:
        with getattr(bridge,'render_step',nullcontext)():
            terminated, truncated, _ = evaluator._apply_actions(actions, active_env_indices)
        refresh_rendered = getattr(bridge, 'refresh_rendered_observation', None)
        if refresh_rendered is not None:
            refresh_rendered()
    except BaseException:
        try:
            if end_velocity is not None:end_velocity()
        except BaseException as error:
            bridge.finalize_errors.append({'stage':'velocity_interval_close',**error_detail(error)})
        raise
    else:
        if end_velocity is not None:end_velocity()
    finally:
        if evaluation_clock is not None:evaluation_clock.end_step()
    bridge.executed_steps += 1
    if getattr(bridge,'controller_async',False) and bridge.record_step_logs:
        finished=time.perf_counter()
        bridge.append_step('native_step_timing.jsonl',dict(at=now(),
            simulation_step=bridge.executed_steps,observation_seconds=observation_finished-cycle_started,
            bridge_seconds=forward_finished-observation_finished,
            native_action_seconds=finished-forward_finished,total_seconds=finished-cycle_started,
            native_stages=None if native_timing is None else native_timing.snapshot(),
            bridge_stages=getattr(bridge,'last_forward_timings',{})))
    if budget_due(bridge):
        _, truncated = close('task_deadline_after_completed_step', 0)
    if evaluation_clock is not None and (time.monotonic()-getattr(bridge,'_evaluation_report_at',0)>5):
        write_json(bridge.directory/'official_timing.json',evaluation_clock.report())
        bridge._evaluation_report_at=time.monotonic()
    return terminated, truncated


def error_detail(error):
    return {'type': type(error).__name__, 'message': str(error),
            'traceback': ''.join(traceback.format_exception(type(error), error, error.__traceback__))}


@contextmanager
def defer_alarm():
    timer = signal.setitimer(signal.ITIMER_REAL, 0)
    began = time.monotonic()
    failed = False
    try:
        yield
    except BaseException:
        failed = True
        raise
    finally:
        if timer[0] > 0:
            remaining = timer[0] - (time.monotonic() - began)
            if remaining > 0:
                signal.setitimer(signal.ITIMER_REAL, remaining, timer[1])
            elif not failed:
                request_deadline()


@contextmanager
def episode_lifecycle(directory, episode, bridge, get_observation, out, status):
    """Own every stage, including initialization and best-effort durable cleanup."""
    began = time.monotonic()
    try:
        yield
    except AgentFinished as error:
        episode.update(status='agent_finished', error=str(error))
    except TaskDeadline as error:
        official = episode.get('official_result')
        if isinstance(official, dict) and 'success' in official:
            episode.update(status='finalize_error', success=bool(official['success']),
                           error=str(error), finalize_failure=error_detail(error))
        else:
            episode.update(status='timeout', success=False, error=str(error), failure=error_detail(error))
        raise
    except BaseException as error:
        if episode.get('status') == 'completed':
            episode.update(status='finalize_error', error=str(error), failure=error_detail(error))
        else:
            episode.update(status='error', success=False, error=str(error), failure=error_detail(error))
        if not isinstance(error, Exception):
            raise
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        if bridge.directory == directory:
            episode.update(physical_action_steps=bridge.executed_steps,
                           policy_action_count=bridge.action_count, native_closure=bridge.closure)
        errors = episode.setdefault('finalize_errors', [])
        try:
            directory.mkdir(parents=True, exist_ok=True)
        except BaseException as error:
            errors.append({'stage': 'episode_directory', **error_detail(error)})
        if bridge.directory == directory and not bridge.terminal_recorded:
            try:
                bridge.terminal(get_observation(), verify=False)
            except BaseException as error:
                errors.append({'stage': 'terminal_capture', **error_detail(error)})
                if bridge.last_safe is not None and not bridge.terminal_recorded:
                    try:
                        bridge.record(bridge.last_safe, terminal=True)
                        bridge.terminal_recorded = True
                        episode['terminal_frame_source'] = 'cached_last_real_observation'
                        episode['terminal_observation_step'] = getattr(bridge,'last_safe_step',None)
                    except BaseException as fallback:
                        errors.append({'stage': 'terminal_cached_capture', **error_detail(fallback)})
        try:
            errors.extend(bridge.close())
        except BaseException as error:
            errors.append({'stage': 'bridge_close', **error_detail(error)})
        if episode['status'] in ('running', 'initializing'):
            episode.update(status='error', success=False, error='Episode exited without a terminal outcome')
        if errors and episode['status'] == 'completed':
            episode['status'] = 'finalize_error'
        episode.update(finished_at=now(), elapsed_seconds=time.monotonic()-began,
                       actions=bridge.action_count if bridge.directory == directory else 0,
                       video_frames=dict(bridge.frame_counts) if bridge.directory == directory else {})
        if getattr(bridge,'episode_budget_clock',None) is not None:
            episode['execution_budget']=bridge.episode_budget_clock.report()
        official_clock=getattr(bridge,'official_evaluation_clock',None)
        if official_clock is not None:
            official_clock.finish()
            episode['official_timing']=official_clock.report()
            write_json(directory/'official_timing.json',episode['official_timing'])
        status['episodes'].append(episode)
        # Attempt every independent persistence destination even if one fails.
        for name, save in [('episode_result', lambda: write_json(directory/'result.json', episode)),
                           ('episode_index', lambda: append(out/'episodes.jsonl', episode)),
                           ('task_status', lambda: write_json(out/'status.json', status))]:
            try:
                save()
            except BaseException as error:
                errors.append({'stage': name, **error_detail(error)})
                status['status'] = 'infrastructure_error'
        if errors:
            if episode['status'] == 'completed':
                episode['status'] = 'finalize_error'
            try:
                write_json(directory/'result.json', episode)
                write_json(out/'status.json', status)
            except BaseException:
                traceback.print_exc()

def episode_self_mask_options(config, environ=None):
    """Freeze the new worker's renderer/device choice before simulator startup.

    Existing operator managers clone older requests. Migrate a new visual-mask
    episode to EGL unless numba was explicitly selected; never edit that request
    or an old episode. Direct legacy Navigator configs retain their own default.
    B1K_GPU is the launcher's physical index and is stripped from the policy
    subprocess environment, so the saved episode configuration is authoritative.
    """
    environ = os.environ if environ is None else environ
    default = 'egl' if config.get('navigation_self_filter') == 'visual_raycast' else 'numba'
    backend = config.get('navigation_self_mask_backend', default)
    if backend not in ('egl', 'numba'):
        raise ValueError('Self-mask backend must be egl or numba')
    raw_gpu = environ.get('B1K_GPU')
    gpu = None
    if raw_gpu is not None:
        if not isinstance(raw_gpu, str) or not raw_gpu.isascii() or not raw_gpu.isdecimal():
            raise ValueError('B1K_GPU must be one nonnegative nvidia-smi physical GPU index')
        gpu = int(raw_gpu)
    if backend == 'egl' and gpu is None:
        raise ValueError('EGL self-mask requires B1K_GPU with the actual physical GPU index')
    options={'navigation_self_mask_backend': backend, 'self_mask_gpu_physical_index': gpu}
    if config.get('subagent_rollout') and config.get('motion_backend')=='curobo':
        # Each batch slot owns its native Mapper process on the allocated card.
        # Do not route all three slots into the web deployment's fixed mapper GPU.
        options['curobo_mapper_gpu_physical_index']=gpu
    return options


def episode_performance_options(config):
    """Freeze interactive defaults even when a manager clones an old request."""
    human = bool(config.get('human_in_loop', False))
    defaults = dict(human_live_preview=human, simulator_toggle_cpu_cache=False,
        record_map_snapshots=not human, record_rgbd_archives=not human,
        record_self_mask_archives=not human)
    result = {key: config.get(key, default) for key, default in defaults.items()}
    if any(type(value) is not bool for value in result.values()):
        raise ValueError('Performance and archive switches must be booleans')
    return result


def _bind_frozen_robot_assets(destination, *, source_root=ROOT):
    from mobilerua.robots.r1_pro import asset_cache

    source_root = Path(source_root)
    if not (source_root / asset_cache.MANIFEST).is_file():
        return None
    meta = asset_cache.manifest(source_root)
    for rel in meta.get('resource_roots', ()):
        link = source_root / rel
        if not link.is_symlink():
            continue
        resolved = link.resolve(strict=True)
        cache_root = resolved.parents[len(Path(rel).parts) - 1]
        if (cache_root / asset_cache.MARKER).is_file() and resolved == (cache_root / rel).resolve():
            return asset_cache.bind(cache_root, checkout=destination, create=True)
    return None


def freeze(destination):
    from mobilerua.runtime.b1k.common.scene_runtime import source_paths
    paths=source_paths(ROOT)
    hashes = {}
    for path in paths:
        relative = path.relative_to(ROOT)
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        data = DRIVER_SOURCE if path == ROOT / 'mobilerua/sim/b1k/worker.py' else path.read_bytes()
        target.write_bytes(data)
        hashes[str(relative)] = hashlib.sha256(data).hexdigest()
    bound_assets = _bind_frozen_robot_assets(destination, source_root=ROOT)
    effective = {name: digest for name, digest in hashes.items() if name.endswith('.py')}
    result={'files': hashes, 'digest': hashlib.sha256(json.dumps(effective, sort_keys=True).encode()).hexdigest()}
    if bound_assets is not None:
        result['robot_assets'] = bound_assets
    if (ROOT/'simulator/b1k/.git').exists():
        from mobilerua.config.b1k import simulator_manifest
        result['simulator']=simulator_manifest(ROOT)
    return result


class Video:
    def __init__(self, path, width, height, fps=30):
        import av
        self.av = av
        self.container = av.open(str(path), 'w')
        self.stream = self.container.add_stream('libx264', rate=fps)
        self.stream.width, self.stream.height, self.stream.pix_fmt = width, height, 'yuv420p'
        self.stream.options = {'crf': '23', 'preset': 'veryfast', 'threads': '1'}
        self.frames = 0

    def write(self, image):
        for packet in self.stream.encode(self.av.VideoFrame.from_ndarray(image, format='rgb24')):
            self.container.mux(packet)
        self.frames += 1

    def close(self):
        try:
            for packet in self.stream.encode():
                self.container.mux(packet)
        except BaseException as error:
            try:
                self.container.close()
            except BaseException as secondary:
                error.add_note(f'Container close also failed: {type(secondary).__name__}: {secondary}')
            raise
        else:
            self.container.close()


class Bridge:
    def __init__(self, cameras, deadline):
        self.cameras, self.deadline = cameras, deadline
        self.process = self.log = None
        self.videos = {}
        self.directory = None
        self.steps = 0
        self.actions = []
        self.frame_counts = {}
        self.last_safe = None
        self.last_safe_step = None
        self.terminal_recorded = False
        self.last_recorded_step = None
        self.finalize_errors = []
        self.executed_steps = 0
        self.closure = None
        self.record_video = True
        self.dual_bev_enabled = False
        self.record_step_logs = True
        self.record_public_joint_trace = False
        self.controller_transport = None
        self.controller_async = False
        self.controller_period_steps = 1
        self.controller_native_timed_execution = False
        self.controller_native_joint_samples = None
        self.controller_max_age_steps = 30
        self.controller_source_step = 0
        self.controller_last_action = None
        self.base_velocity_servo = None
        self.primitive_contact_estimator = None
        self.wide_grasp_steps = (None, None)
        self.controller_motion = []
        self.controller_joint_observations = []
        self.pause_while_waiting_controller=False
        self.controller_interpolate_joint_targets=False
        self._position_interpolation_source=None;self._position_interpolation_start=None
        self.controller_ack_step = 0
        self.live_preview = None
        self.simulator_skill_service = None
        self.simulator_skill_server = None
        self.simulator_skill_mailbox = None
        self.orb_tracking_publisher = None
        self.orb_tracking_period_steps = 3
        self.record_video_async=False
        self._map_frame_cache={}
        self.last_forward_timings={}
        self.last_record_seconds=0.
        self.last_controller_pause_seconds=0.
        self.render_period_steps=1
        self.rendering_context=None
        self.rendered_observation_provider=None
        self.curobo_service_future=None
        self.scene_runtime=None
        self.step_writer=None
        self.official_evaluation_clock=None

    @property
    def action_count(self):
        return len(self.actions) if self.record_step_logs else self.steps

    def begin_velocity_interval(self):
        interval=getattr(self,'physics_angular_interval',None)
        if interval is not None:interval.begin()

    def end_velocity_interval(self):
        interval=getattr(self,'physics_angular_interval',None)
        if interval is not None:
            record=interval.end()
            if self.record_step_logs:
                self.append_step('physics_velocity_intervals.jsonl',dict(control_step=self.executed_steps+1,**record))

    def begin(self, directory, task):
        self.close()
        self.directory, self.steps, self.actions = directory, 0, []
        self.frame_counts, self.last_safe = {}, None
        self.last_safe_step = None
        self.terminal_recorded = False
        self.last_recorded_step = None
        self.finalize_errors = []
        self.executed_steps = 0
        self.closure = None
        config_path=directory/'run_config.json'
        config=json.loads(config_path.read_text()) if config_path.exists() else {}
        if self.curobo_service_future is not None:
            service=self.curobo_service_future.result(timeout=config.get('curobo_startup_timeout_seconds',240.))
            config['curobo_service']=service.descriptor
            write_json(config_path,config)
        self.record_video,self.record_step_logs=recording_options(config)
        self.record_public_joint_trace=bool(config.get('record_public_joint_trace',False))
        self.record_video_async=bool(config.get('record_video_async',True))
        self._map_frame_cache={}
        if self.record_step_logs and config.get('record_logs_async',True):
            from mobilerua.envs.b1k.recording.async_jsonl import AsyncJsonl
            self.step_writer=AsyncJsonl(directory)
        self.dual_bev_enabled=bool(config.get("dual_bev_enabled",False))
        from mobilerua.runtime.b1k.timing import period_steps, render_period_steps
        self.controller_period_steps=period_steps(config.get('controller_update_hz',30))
        self.render_period_steps=render_period_steps(config)
        self.controller_async=bool(config.get('controller_async',False))
        self.pause_while_waiting_controller=bool(config.get('pause_while_waiting_controller',False))
        self.exclude_controller_wait_from_budget=bool(config.get('exclude_controller_wait_from_budget',False))
        self.official_evaluation_clock=None
        if config.get('evaluation_timing_mode')=='official_accounted_wall':
            if self.exclude_controller_wait_from_budget:
                raise ValueError('Official timing cannot exempt agent decision waits')
            from mobilerua.runtime.b1k.support.evaluation_clock import EvaluationClock, DEFAULT_QUERY_LIMIT_SECONDS
            self.official_evaluation_clock=EvaluationClock(
                float(config['official_wall_budget_seconds']),environments=1,query_limit=DEFAULT_QUERY_LIMIT_SECONDS)
        self.primitive_agent=bool(config.get('primitive_agent',False))
        self.base_velocity_servo=None
        if self.primitive_agent and config.get('motion_backend')=='curobo':
            from mobilerua.robots.r1_pro.base_velocity_servo import BaseVelocityServo
            from mobilerua.robots.r1_pro.base_limits import BASE_COMMAND_MARGIN
            self.base_velocity_servo=BaseVelocityServo(config)
            config['base_velocity_feedback']=dict(frequency_hz=30.,gain=self.base_velocity_servo.gain,
                command_headroom_fraction=BASE_COMMAND_MARGIN,
                maximum_linear_command_m_s=self.base_velocity_servo.linear_limit,
                maximum_yaw_command_rad_s=self.base_velocity_servo.angular_limit)
            write_json(config_path,config)
        self.controller_interpolate_joint_targets=bool(config.get('controller_interpolate_joint_targets',False))
        if self.controller_interpolate_joint_targets and not (self.controller_async
                and self.pause_while_waiting_controller and self.primitive_agent
                and config.get('motion_backend')=='curobo'):
            raise ValueError('Joint interpolation requires same-frame paused cuRobo primitive control')
        self._position_interpolation_source=None;self._position_interpolation_start=None
        if self.primitive_agent and config.get('gt_grasp_enabled'):
            raise ValueError('Physical primitive agent cannot enable simulator GT operations')
        self.controller_request_timeout=float(config.get('controller_request_timeout_seconds',660))
        self.controller_max_age_steps=int(config.get('controller_max_action_age_steps',30))
        self.controller_source_step=self.controller_ack_step=0
        self.controller_native_timed_execution=False
        self.controller_native_joint_samples=None
        self.controller_last_action=None;self.controller_motion=[]
        self.controller_joint_observations=[]
        self.primitive_contact_estimator=None
        self.wide_grasp_steps = (None, None)
        if config.get('localization_backend')=='orbslam3_rgbd':
            from mobilerua.perception.localization.b1k.orb_tracking_stream import TrackingPublisher
            self.orb_tracking_publisher=TrackingPublisher()
            self.orb_tracking_period_steps=period_steps(config.get('orbslam3_tracking_hz',10.))
            config.update(orbslam3_tracking_mailbox=str(self.orb_tracking_publisher.path),
                          orbslam3_tracking_hz=30./self.orb_tracking_period_steps,
                          localization_update_hz=30./self.orb_tracking_period_steps)
            write_json(config_path,config)
        interval=getattr(self,'physics_angular_interval',None)
        if interval is not None:interval.reset()
        joint_interval=getattr(self,'joint_velocity_interval',None)
        if joint_interval is not None:joint_interval.reset()
        base_interval=getattr(self,'base_velocity_interval',None)
        if base_interval is not None:base_interval.reset()
        self.log = (directory / 'policy.log').open('wb')
        env = policy_environment(os.environ)
        env.update({key: '1' for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS',
                                        'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS')})
        env['PYTHONPATH'] = str(directory / 'source')
        if config.get('evaluation_job'):
            # Paths in the prepared request already use the remote NAS alias.
            # Keep frozen URDF/source paths bound to this episode's snapshot.
            env['HARNESS_REMOTE_ROOT']=str(directory/'source')
        self.process = subprocess.Popen([sys.executable, '-m', 'mobilerua.runtime.b1k.policy_process', str(directory), task],
                                        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log,
                                        cwd=directory / 'source', env=env)
        if (config.get('human_live_preview') or config.get('human_control_url')
                or (not config.get('primitive_agent', False) and config.get('human_in_loop', False))):
            raise ValueError('Legacy human_live_preview / human_in_loop mode is removed')
        if config.get('gt_grasp_enabled', False):
            raise ValueError('Legacy gt_grasp_enabled mode is removed')

    def request(self, value):
        if budget_due(self):
            raise PolicyBudgetClosed('Task budget expired before policy request')
        data = pickle.dumps(value, protocol=5)
        self.process.stdin.write(struct.pack('!Q', len(data)))
        self.process.stdin.write(data)
        self.process.stdin.flush()
        request_deadline_at = time.monotonic() + getattr(self,'controller_request_timeout',660)
        request_clock=None
        if getattr(self,'primitive_agent',False) and getattr(self,'exclude_controller_wait_from_budget',False):
            from mobilerua.commands.b1k.timing import RequestClock
            request_clock=RequestClock(self,getattr(self,'controller_request_timeout',660))
        def read_exact(size):
            buffer = bytearray()
            while len(buffer) < size:
                from mobilerua.runtime.b1k.support.execution_budget import effective_deadline
                remaining = effective_deadline(self) - time.monotonic()
                if budget_due(self) or remaining <= 0:
                    raise PolicyBudgetClosed('Task budget expired while waiting for policy response')
                request_remaining = (request_clock.remaining() if request_clock is not None
                                     else request_deadline_at-time.monotonic())
                if request_remaining <= 0:
                    limit=getattr(self,'controller_request_timeout',660)
                    scope='execution ' if request_clock is not None else ''
                    raise TimeoutError(f'Policy response exceeded {limit:g}-second {scope}request limit')
                if not select.select([self.process.stdout], [], [], min(remaining, request_remaining, 1.0))[0]:
                    continue
                chunk = os.read(self.process.stdout.fileno(), size - len(buffer))
                if not chunk:
                    raise EOFError('Policy returned an incomplete packet')
                buffer.extend(chunk)
            return bytes(buffer)
        header = read_exact(8)
        size = struct.unpack('!Q', header)[0]
        return pickle.loads(read_exact(size))

    def _publish_execution_budget(self,force=False):
        clock=getattr(self,'task_budget_clock',None)
        if clock is None or not getattr(self,'exclude_controller_wait_from_budget',False):return
        now_mono=time.monotonic()
        if not force and now_mono-getattr(self,'_budget_report_time',-1e10)<5:return
        write_json(self.directory.parent/'execution_budget.json',dict(clock.report(),worker_pid=os.getpid(),
            episode=self.directory.name,exclude_controller_wait=True,
            controller_wait_limit_seconds=getattr(self,'controller_request_timeout',3600),
            controller_request_timeout_clock='execution' if getattr(self,'primitive_agent',False) else 'wall'))
        self._budget_report_time=now_mono

    def observation(self, obs, *, include_depth=True):
        import numpy as np
        from mobilerua.perception.b1k.common.observation_transfer import copy_tensors_to_numpy
        values={}
        for role in ('head', 'left_wrist', 'right_wrist'):
            prefix = self.cameras[role]
            values[role+'_rgb']=obs[prefix+'::rgb'][0][..., :3]
            if include_depth:
                values[role+'_depth']=obs[prefix+'::depth_linear'][0].squeeze()
        key = next(key for key in obs if key.endswith('::proprio'))
        values['proprio']=obs[key][0]
        camera_key=next((key for key in obs if key.endswith('::cam_rel_poses')),None)
        if camera_key is not None:values['camera_relative_poses']=obs[camera_key][0]
        velocity_provider = getattr(self, 'base_angular_velocity_provider', None)
        if velocity_provider is not None:values['_base_angular_velocity']=velocity_provider()
        safe=copy_tensors_to_numpy(values,readonly=[role+'_rgb' for role in self.cameras])
        safe['native_proprio']=safe['proprio'].copy()
        safe['proprio']=safe['proprio'].astype(np.float32)
        raw_base_proprio=safe['proprio'].copy()
        base_provider=getattr(self,'base_joint_state_provider',None)
        angular_evidence=None
        if velocity_provider is not None:
            angular=safe.pop('_base_angular_velocity')
            if base_provider is None:
                from mobilerua.robots.r1_pro.base_velocity import select_base_yaw_rate
                sampling={}
                if self.base_yaw_rate_source=='physics_interval_angular_velocity':
                    if self.executed_steps:
                        angular,sampling=self.physics_angular_interval.measurement()
                    else:
                        sampling=dict(initial_no_interval=True,integrated_as_displacement=False)
                safe['proprio'],evidence=select_base_yaw_rate(safe['proprio'],angular,self.base_yaw_rate_source)
                angular_evidence=evidence
                if self.record_step_logs:
                    self.append_step('base_velocity_observations.jsonl',dict(at=now(),
                        control_step=self.steps+1,physics_interval=sampling,**evidence))
            else:
                legacy_interval=getattr(self,'physics_angular_interval',None)
                angular_evidence=dict(source=self.base_yaw_rate_source,used_for_policy=False,
                    body_angular_velocity=angular.tolist(),
                    physics_interval=None if legacy_interval is None else legacy_interval.last)
        if base_provider is not None:
            from mobilerua.robots.r1_pro.base_velocity import select_base_interval_velocity
            positions,native_estimates=base_provider()
            safe['base_virtual_joint_positions']=np.asarray(positions,float).copy()
            velocity,interval_evidence=self.base_velocity_interval.observe(
                positions,self.executed_steps,native_estimates)
            safe['proprio'],evidence=select_base_interval_velocity(raw_base_proprio,velocity,interval_evidence)
            evidence['legacy_yaw_selection']=angular_evidence
            safe['base_velocity_source']='control_interval_position_difference'
            if self.record_step_logs:
                self.append_step('base_velocity_observations.jsonl',dict(at=now(),
                    control_step=self.steps+1,**evidence))
        joint_provider = getattr(self, 'joint_velocity_provider', None)
        if joint_provider is not None:
            from mobilerua.robots.r1_pro.joint_velocity import select_joint_velocities
            safe['reported_joint_proprio'] = safe['proprio'].copy()
            native_estimates=joint_provider()
            interval=getattr(self,'joint_velocity_interval',None)
            control_estimates=interval_evidence=None
            if interval is not None:
                control_estimates,interval_evidence=interval.observe(
                    safe['proprio'],self.executed_steps,native_estimates)
            safe['proprio'], evidence = select_joint_velocities(
                safe['proprio'], native_estimates, self.joint_velocity_source,
                control_estimates=control_estimates)
            evidence['control_interval']=interval_evidence
            safe['joint_velocity_source'] = self.joint_velocity_source
            if getattr(self, 'directory', None) is not None:
                self.append_step('joint_velocity_observations.jsonl', dict(at=now(),
                    control_step=self.steps+1, **evidence))
        provider = getattr(self, 'head_intrinsic_provider', None)
        if provider is not None:
            # Only the 3x3 optical calibration crosses the policy boundary.
            safe['head_intrinsic'] = provider()
        provider = getattr(self, 'wrist_intrinsic_provider', None)
        if provider is not None:
            for role, intrinsic in provider().items():safe[role+'_intrinsic']=intrinsic
        return safe

    def append_step(self,name,value):
        if self.step_writer is None:append(self.directory/name,value)
        else:self.step_writer.append(name,value)

    def record(self, safe, terminal=False):
        began=time.perf_counter();self.last_record_seconds=0.
        if not self.record_video:return
        with defer_alarm():
            import numpy as np
            from PIL import Image
            if terminal and self.last_recorded_step == self.steps:
                if self.record_step_logs:
                    self.append_step('video_timeline.jsonl', {'frame': self.videos['head'].frames - 1,
                           'control_step': self.steps, 'video_time_seconds': self.steps / 30,
                           'wall_utc': now(), 'terminal': True, 'kind': 'existing_last_frame_terminal_annotation'})
                return
            images = {role: safe[role + '_rgb'] for role in ('head', 'left_wrist', 'right_wrist')}
            map_tracks = ('semantic_map', 'navigation_map') if self.dual_bev_enabled else ('semantic_map',)
            for name in map_tracks:
                map_path = self.directory / (name + '.png')
                if map_path.exists():
                    stat=map_path.stat();key=(stat.st_ino,stat.st_mtime_ns,stat.st_size)
                    cached=self._map_frame_cache.get(name)
                    if cached is None or cached[0]!=key:
                        with Image.open(map_path) as image:
                            if self.dual_bev_enabled and image.size != (720, 720):
                                raise ValueError('Dual BEV tracks must be 720x720: ' + str(map_path))
                            frame=np.array(image.convert('RGB'))
                            frame.flags.writeable=False
                        self._map_frame_cache[name]=(key,frame)
                    images[name]=self._map_frame_cache[name][1]
                else:
                    # Startup frames precede the first map; preserve aligned simulation frames.
                    images[name] = np.zeros((720, 720, 3), np.uint8)
            for name, image in images.items():
                if name not in self.videos:
                    arguments=(self.directory / (name + '.mp4'), image.shape[1], image.shape[0])
                    if self.record_video_async:
                        from mobilerua.envs.b1k.recording.async_video import AsyncVideo
                        self.videos[name]=AsyncVideo(Video,*arguments)
                    else:self.videos[name]=Video(*arguments)
                if self.record_video_async and not image.flags.writeable and image.flags.c_contiguous:
                    self.videos[name].write_frozen(image)
                else:self.videos[name].write(np.ascontiguousarray(image, dtype=np.uint8))
            if self.record_step_logs:
                self.append_step('video_timeline.jsonl', {'frame': self.videos['head'].frames - 1,
                       'control_step': self.steps, 'video_time_seconds': self.steps / 30,
                       'wall_utc': now(), 'terminal': terminal})
            self.last_recorded_step = self.steps
        self.last_record_seconds=time.perf_counter()-began

    def reset(self):
        if self.controller_async and self.steps:
            raise RuntimeError('Async episode reset requires Bridge.begin with a fresh episode clock')
        if self.controller_transport is not None:
            if not self.controller_transport.close(timeout=2.):
                raise RuntimeError('Controller IPC still active at reset')
            self.controller_transport=None
        self.request({'op': 'reset'})
        if self.scene_runtime is not None:
            service=(self.curobo_service_future.result() if self.curobo_service_future is not None else None)
            self.scene_runtime.ready(service.descriptor['worker_pid'] if service else None)
        if self.controller_async:
            from mobilerua.transport.b1k.controller_transport import AsyncControllerTransport
            self.controller_transport=AsyncControllerTransport(self.process,request_fn=self.request)

    def controller_execution_period_steps(self):
        # Native trajectories keep the configured cadence (normally 5 steps).
        # Native interior samples are played locally; no additional requests.
        return self.controller_period_steps

    def render_step(self):
        # Rendering the fifth completed native step makes its observation
        # available to the next (sixth) policy call. Physics still runs four
        # substeps and state updates still run once per native step.
        if self.rendering_context is None or self.render_period_steps==1:
            return nullcontext()
        return self.rendering_context((self.executed_steps+1)%self.render_period_steps==0)

    def refresh_rendered_observation(self):
        # Kit renders the preceding articulated-camera pose on its first
        # update. Flush that pipeline once more at each camera capture, then
        # reread native observations. This update advances no physics.
        if (self.render_period_steps>1
                and (self.executed_steps+1)%self.render_period_steps==0
                and self.rendered_observation_provider is not None):
            self.rendered_observation_provider()

    def controller_packet(self,op,safe):
        return {'op':op,'obs':safe,'simulation_step':self.steps+1,
            'motion_samples':list(self.controller_motion),
            'joint_observations':list(self.controller_joint_observations),
            'decision_period_steps':self.controller_execution_period_steps()}

    def accept_wide_grasp_steps(self, response):
        if 'wide_grasp_steps' not in response:
            return
        steps = response['wide_grasp_steps']
        if (not isinstance(steps, tuple) or len(steps) != 2
                or any(step is not None and (type(step) is not int or step < 0) for step in steps)):
            raise ValueError('Expected two optional wide-grasp confirmation steps')
        self.wide_grasp_steps = steps

    def observe_gripper_holding(self, observation):
        import numpy as np
        from mobilerua.robots.r1_pro.sensors import FingerContactEstimator
        if self.primitive_contact_estimator is None:
            self.primitive_contact_estimator = FingerContactEstimator()
        estimator = self.primitive_contact_estimator
        action = self.controller_last_action
        if action is None:
            action = np.zeros(27)
        observation['gripper_holding'] = estimator.update_effort(
            observation['proprio'], action, self.steps + 1, self.wide_grasp_steps)
        observation['gripper_contact_stability'] = tuple(dict(item) for item in estimator.evidence)

    def take_controller_result(self):
        import numpy as np
        transport=self.controller_transport
        result=transport.take()
        error=transport.last_error
        if error:
            if error['type']=='PolicyBudgetClosed':raise PolicyBudgetClosed(error['message'])
            raise RuntimeError('Asynchronous controller failed: '+error['type']+': '+error['message'])
        if result is None:return None
        response=result['response'];source_step=result['simulation_step']
        if response.get('simulation_step')!=source_step:
            raise ValueError('Controller reply simulation step mismatch')
        action=np.asarray(response['action'],np.float32)
        from mobilerua.robots.r1_pro.contract import validate_native_action
        validate_native_action(action)
        self.controller_ack_step=source_step
        self.controller_motion=[sample for sample in self.controller_motion if sample[0]>source_step]
        self.controller_joint_observations=[sample for sample in self.controller_joint_observations
            if sample['step']>source_step]
        self.controller_source_step=source_step
        native_timed=response.get('native_timed_execution',False)
        if not isinstance(native_timed,bool):raise ValueError('Invalid native execution cadence flag')
        if native_timed and not (self.primitive_agent and self.pause_while_waiting_controller):
            raise ValueError('Native timed execution requires synchronized primitive control')
        samples=response.get('native_joint_samples')
        if native_timed:
            from mobilerua.manipulation.b1k.native_execution import validate_joint_samples
            samples=validate_joint_samples(samples,action,self.controller_period_steps)
        elif samples is not None:
            raise ValueError('Native joint samples require a native execution flag')
        self.controller_native_timed_execution=native_timed
        self.controller_native_joint_samples=samples
        self.accept_wide_grasp_steps(response)
        self.controller_last_action=action.copy()
        if self.record_step_logs:
            self.append_step('controller_results.jsonl',
                {key:value for key,value in result.items() if key not in ('response','error')})
        return response

    def forward_async(self,safe):
        import numpy as np
        import torch
        from mobilerua.runtime.b1k.support.execution_budget import effective_deadline
        step=self.steps+1
        self.controller_motion.append((step,tuple(float(v) for v in safe['proprio'][:3])))
        response=self.take_controller_result()
        if self.controller_native_timed_execution:
            from mobilerua.manipulation.b1k.native_execution import joint_observation
            self.controller_joint_observations.append(joint_observation(safe,step))
            self.controller_joint_observations=self.controller_joint_observations[-(self.controller_period_steps+1):]
        done=bool(response and response.get('done'))
        submitted=False
        if not done and (step-1)%self.controller_execution_period_steps()==0:
            submitted=self.controller_transport.submit(self.controller_packet('act',safe))
            if not submitted:raise RuntimeError('Controller transport rejected action submission')
        paused_seconds=0.
        if submitted and getattr(self,'pause_while_waiting_controller',False):
            began=time.monotonic()
            write_json(self.directory/'rollout/simulation_pause.json',dict(paused=True,
                simulation_step=step,reason='waiting_controller',at_unix=time.time()))
            clocks=[getattr(self,name,None) for name in ('task_budget_clock','episode_budget_clock')]
            clocks=[c for c in clocks if c is not None] if getattr(self,'exclude_controller_wait_from_budget',False) else []
            eligible_clocks=clocks
            if getattr(self,'primitive_agent',False):clocks=[]
            old_alarm=None
            if clocks:
                old_alarm=signal.setitimer(signal.ITIMER_REAL,0)
                for clock in clocks:clock.pause()
            budget_pause_published=False
            try:
                while self.controller_ack_step<step:
                    if getattr(self,'primitive_agent',False) and eligible_clocks:
                        try:
                            thinking=json.loads((self.directory/'primitives/control_wait.json').read_text()).get('waiting_agent',False)
                        except FileNotFoundError:thinking=False
                        if thinking and not clocks:
                            old_alarm=signal.setitimer(signal.ITIMER_REAL,0)
                            clocks=eligible_clocks
                            for clock in clocks:clock.pause()
                        elif not thinking and clocks:
                            for clock in clocks:clock.resume()
                            clocks=[]
                            signal.setitimer(signal.ITIMER_REAL,max(.001,effective_deadline(self)-time.monotonic()))
                    if clocks and time.monotonic()-began>1:
                        self._publish_execution_budget(force=not budget_pause_published)
                        budget_pause_published=True
                    if budget_due(self):raise PolicyBudgetClosed('Task budget expired while simulator paused')
                    skills=getattr(self,'simulator_skill_service',None)
                    if skills is not None:skills.pump(step)
                    received=self.take_controller_result()
                    if received is not None:
                        response=received;done=bool(response.get('done'))
                    if self.controller_ack_step<step:time.sleep(.005)
            finally:
                paused_seconds=time.monotonic()-began
                if clocks:
                    for clock in clocks:clock.resume()
                    from mobilerua.runtime.b1k.support.execution_budget import effective_deadline
                    if old_alarm and old_alarm[0]>0:
                        signal.setitimer(signal.ITIMER_REAL,max(.001,effective_deadline(self)-time.monotonic()))
                    self._publish_execution_budget(force=budget_pause_published)
                write_json(self.directory/'rollout/simulation_pause.json',dict(paused=False,
                    simulation_step=step,wait_seconds=paused_seconds,at_unix=time.time()))
        self.last_controller_pause_seconds=paused_seconds
        if self.controller_last_action is None:
            # Joint controls are absolute targets: zero is not a neutral hold.
            q=np.asarray(safe['proprio']);action=np.zeros(27,np.float32)
            action[3:7]=q[57:61];action[7:15]=q[3:11];action[17:25]=q[30:38]
        else:action=self.controller_last_action.copy()
        interpolation_fraction=None
        native_sample_index=None
        if self.controller_native_timed_execution:
            if response is not None and self.controller_source_step!=step:
                raise ValueError('Cannot play native samples from a late unchecked start')
            from mobilerua.manipulation.b1k.native_execution import apply_joint_sample
            native_sample_index=min(step-self.controller_source_step,self.controller_period_steps-1)
            action=apply_joint_sample(action,self.controller_native_joint_samples,step-self.controller_source_step)
        elif self.controller_interpolate_joint_targets and self.controller_last_action is not None:
            positions=np.r_[3:15,17:25]
            if self._position_interpolation_source!=self.controller_source_step:
                if self.controller_source_step!=step:
                    raise ValueError('Cannot interpolate a late controller result from an unchecked start')
                q=np.asarray(safe['proprio'])
                self._position_interpolation_start=np.r_[q[57:61],q[3:11],q[30:38]].copy()
                self._position_interpolation_source=self.controller_source_step
            interpolation_fraction=min(1.,(step-self.controller_source_step+1)/self.controller_period_steps)
            start=self._position_interpolation_start
            action[positions]=start+interpolation_fraction*(action[positions]-start)
        age=step-self.controller_source_step
        stale=age>self.controller_max_age_steps
        if stale:action[:3]=0.
        tracking=getattr(self,'orb_tracking_publisher',None)
        if tracking is not None and not tracking.navigation_allowed(step):
            action[:3]=0.
        self.record(safe,terminal=done)
        if done:
            self.terminal_recorded=True
            raise AgentFinished('Human policy requested closure; official success remains independent')
        if budget_due(self):raise PolicyBudgetClosed('Task budget expired before asynchronous action')
        action=self.base_feedback_action(safe,action,step)
        if self.record_step_logs:
            self.append_step('controller_timeline.jsonl',dict(at=now(),simulation_step=step,
                controller_source_step=self.controller_source_step,action_age_steps=age,
                decision_submitted=submitted,response_taken=response is not None,
                action_reused=response is None,stale_base_stopped=stale,
                paused_seconds=paused_seconds,
                joint_interpolation_fraction=interpolation_fraction,
                native_joint_sample_index=native_sample_index,
                controller_period_steps=self.controller_period_steps,transport=self.controller_transport.stats))
            self.actions.append(action)
        self.steps+=1
        return torch.from_numpy(action[None])

    def base_feedback_action(self,safe,action,step):
        import numpy as np
        servo=self.base_velocity_servo
        if servo is not None:
            from mobilerua.robots.r1_pro.base_limits import BASE_LINEAR_SPEED, BASE_YAW_RATE
            scale=np.array([BASE_LINEAR_SPEED,BASE_LINEAR_SPEED,BASE_YAW_RATE])
            target=action[:3]*scale
            measured=np.asarray(safe['proprio'])[:3]
            sent=servo.update(target,measured,step)
            action[:3]=sent/scale
            if self.record_step_logs:
                self.append_step('base_velocity_feedback.jsonl',dict(simulation_step=step,
                    target_velocity=target.tolist(),measured_velocity=measured.tolist(),
                    command_velocity=sent.tolist(),gain=servo.gain,
                    maximum_linear_command_m_s=servo.linear_limit,
                    maximum_yaw_command_rad_s=servo.angular_limit))
        return action

    def forward(self, obs):
        import numpy as np
        import torch
        began=time.perf_counter()
        depth_due = (not self.controller_async or self.steps % self.controller_period_steps == 0
            or (getattr(self,'orb_tracking_publisher',None) is not None
                and self.steps % self.orb_tracking_period_steps == 0))
        safe = self.observation(obs, include_depth=depth_due) if self.controller_async else self.observation(obs)
        if getattr(self,'primitive_agent',False):
            self.observe_gripper_holding(safe)
        elif depth_due:
            service=getattr(self,'simulator_skill_service',None)
            held=service.holding_flags() if service is not None else {}
            safe['gripper_holding']=np.asarray([bool(held.get(arm,False)) for arm in ('left','right')])
        contact_provider=getattr(self,'navigation_contact_provider',None)
        if contact_provider is not None:
            safe['navigation_contact']=contact_provider(safe.get('gripper_holding',(False,False)))
            if self.record_step_logs:
                self.append_step('navigation_physical_contact.jsonl',dict(
                    step=self.steps+1,**safe['navigation_contact']))
        observation_finished=time.perf_counter()
        if depth_due:
            # Cache only complete same-step RGB-D, never combine older depth
            # with a newer preview. Terminal capture always requests fresh depth.
            self.last_safe = safe
            self.last_safe_step = self.steps+1
        if getattr(self,'orb_tracking_publisher',None) is not None:
            self.orb_tracking_publisher.offer(safe,self.steps+1)
        if self.live_preview is not None and self.steps%self.render_period_steps==0:
            self.live_preview.offer(safe, self.steps+1)
        publishers_finished=time.perf_counter()
        skills=self.simulator_skill_service
        if skills is not None:
            skills.capture(self.steps+1,safe)
            skills.pump(self.steps+1)
        skills_finished=time.perf_counter()
        if self.controller_async:
            action=self.forward_async(safe)
            action=self.skill_action(skills,action)
            finished=time.perf_counter()
            self.last_forward_timings=dict(observation_copy_seconds=observation_finished-began,
                publishers_seconds=publishers_finished-observation_finished,
                skill_capture_seconds=skills_finished-publishers_finished,
                controller_pause_seconds=self.last_controller_pause_seconds,
                record_enqueue_seconds=self.last_record_seconds,
                controller_and_record_seconds=finished-skills_finished)
            if self.record_step_logs and self.record_public_joint_trace:
                self.append_step('public_joint_trace.jsonl',dict(simulation_step=self.steps,
                    observation_wall_monotonic=began,command_wall_monotonic=finished,
                    controller_pause_seconds=self.last_controller_pause_seconds,
                    proprio=safe['proprio'].tolist(),action=action.detach().cpu().numpy().reshape(27).tolist()))
            return action
        step=self.steps+1
        self.controller_motion.append((step,tuple(float(v) for v in safe['proprio'][:3])))
        response = self.request(self.controller_packet('act',safe))
        self.controller_motion.clear()
        self.record(safe, terminal=bool(response.get('done')))
        if response.get('done'):
            self.terminal_recorded = True
            raise AgentFinished('Astra requested closure; official success remains independent')
        if budget_due(self):
            raise PolicyBudgetClosed('Task budget expired after policy recording before action')
        action = np.asarray(response['action'], np.float32)
        self.accept_wide_grasp_steps(response)
        if not response.get('roboharness_action',False):
            tracking=getattr(self,'orb_tracking_publisher',None)
            if tracking is not None and not tracking.navigation_allowed(step):
                action[:3]=0.
            action=self.base_feedback_action(safe,action,step)
        self.controller_last_action=action.copy()
        if self.record_step_logs:self.actions.append(action)
        self.steps += 1
        action=torch.from_numpy(action[None])
        return self.skill_action(skills,action)

    def skill_action(self,skills,action):
        if skills is None:return action
        action=skills.override_grippers(action)
        # actions.npy must record the command actually sent to the simulator,
        # including native settling, forced grasp closure and base pauses.
        if self.record_step_logs and self.actions:
            self.actions[-1]=action.detach().cpu().numpy().reshape(27).copy()
        return action

    def terminal(self, obs, verify=True):
        import numpy as np
        from PIL import Image
        if (self.render_period_steps>1 and self.executed_steps%self.render_period_steps
                and self.rendered_observation_provider is not None):
            obs=self.rendered_observation_provider(updates=2)
        safe = self.observation(obs)
        if getattr(self, 'primitive_agent', False):
            self.observe_gripper_holding(safe)
        self.last_safe = safe
        self.last_safe_step = self.steps+1
        for camera in ('head', 'left_wrist', 'right_wrist'):
            Image.fromarray(safe[camera + '_rgb']).save(self.directory / ('final_' + camera + '.jpg'), quality=95)
        np.savez_compressed(self.directory / 'terminal_rgbd.npz', **safe)
        try:
            if self.controller_transport is not None:
                idle=self.controller_transport.close(timeout=2.)
                if verify and not idle:
                    raise TimeoutError('Controller still owns IPC during terminal capture')
                if verify and self.controller_transport.last_error:
                    raise RuntimeError('Controller protocol failed before terminal finalize')
            if verify:
                if self.controller_async:
                    self.controller_motion.append((self.steps+1,tuple(float(v) for v in safe['proprio'][:3])))
                    self.request(self.controller_packet('finalize',safe))
                else:
                    self.controller_motion.append((self.steps+1,tuple(float(v) for v in safe['proprio'][:3])))
                    self.request(self.controller_packet('finalize',safe))
        finally:
            self.record(safe, terminal=True)
            self.terminal_recorded = True

    def close(self):
        import numpy as np
        errors = self.finalize_errors
        def attempt(stage, function):
            try:
                function()
            except BaseException as error:
                errors.append({'stage': stage, **error_detail(error)})
        if self.simulator_skill_mailbox is not None:
            mailbox,self.simulator_skill_mailbox=self.simulator_skill_mailbox,None
            attempt('gt_skill_mailbox_close',mailbox.close)
        if self.simulator_skill_server is not None:
            server,self.simulator_skill_server=self.simulator_skill_server,None
            attempt('gt_grasp_server_close',server.close)
        if self.simulator_skill_service is not None:
            attempt('gt_grasp_service_close',self.simulator_skill_service.close)
        self.simulator_skill_service=None
        if self.live_preview is not None:
            preview, self.live_preview = self.live_preview, None
            preview.close()
            if self.directory is not None:
                attempt('preview_stats_save', lambda: write_json(self.directory/'live_preview_transport.json', preview.stats))
        with defer_alarm():
            transport=self.controller_transport
            if transport is not None:
                # A busy owner keeps the pipes until the process is stopped below.
                transport.close(timeout=.1)
            for name, video in list(self.videos.items()):
                self.frame_counts[name] = video.frames
                attempt('video_close:' + name, video.close)
            self.videos = {}
            if self.process is not None:
                process = self.process
                def stop_policy():
                    if process.poll() is None:
                        attempt('policy_terminate', process.terminate)
                        try:
                            process.wait(timeout=5)
                        except subprocess.TimeoutExpired:
                            attempt('policy_kill', process.kill)
                            attempt('policy_wait', lambda: process.wait(timeout=5))
                    self.process = None if process.poll() is not None else process
                attempt('policy_stop', stop_policy)
                if transport is not None:
                    if not transport.close(timeout=2.):
                        errors.append({'stage':'controller_close','type':'TimeoutError',
                            'message':'Controller IPC thread did not exit after stopping policy','traceback':''})
                for pipe in (process.stdin, process.stdout):
                    if pipe is not None:
                        attempt('policy_pipe_close', pipe.close)
            if self.log is not None:
                attempt('policy_log_close', self.log.close)
                self.log = None
            if transport is not None:
                attempt('controller_stats_save',lambda:write_json(self.directory/'controller_transport.json',
                    dict(transport.stats,last_error=transport.last_error)))
            self.controller_transport=None
            tracking=getattr(self,'orb_tracking_publisher',None)
            if tracking is not None:
                self.orb_tracking_publisher=None
                attempt('orb_tracking_stats_save',lambda:write_json(self.directory/'orb_tracking_transport.json',tracking.stats))
                attempt('orb_tracking_publisher_close',tracking.close)
            if self.directory is not None:
                if self.step_writer is not None:
                    writer,self.step_writer=self.step_writer,None
                    attempt('step_logs_close',writer.close)
                if self.record_step_logs:
                    attempt('actions_save', lambda: np.save(self.directory/'actions.npy', np.asarray(self.actions, np.float32)))
                expected_tracks = {'head','left_wrist','right_wrist','semantic_map'}
                if self.dual_bev_enabled:expected_tracks.add('navigation_map')
                complete = (not self.record_video or (self.terminal_recorded and set(self.frame_counts) == expected_tracks
                            and all(n == self.action_count+1 for n in self.frame_counts.values())))
                if not complete and not any(e['stage'] == 'video_integrity' for e in errors):
                    errors.append({'stage': 'video_integrity', 'type': 'IncompleteRecording',
                                   'message': 'Expected aligned tracks with actions+1 frames and a recorded terminal',
                                   'traceback': ''})
                manifest = {'enabled':self.record_video,'step_logs_enabled':self.record_step_logs,
                            'dual_bev_enabled':self.dual_bev_enabled,'expected_tracks':sorted(expected_tracks),
                            'fps':30 if self.record_video else None,'frames':self.frame_counts,'actions':self.action_count,
                            'stored_actions':len(self.actions),
                            'expected_frames_with_terminal':self.action_count+1 if self.record_video else 0,
                            'terminal_recorded': self.terminal_recorded, 'finalize_errors': errors,
                            'complete': complete and not errors}
                manifest['head_affordance']=dict(enabled=False,scope='model_requests_only')
                attempt('video_manifest_save', lambda: write_json(self.directory/'video_manifest.json', manifest))
        return errors


def resume_episode_prefix(config, task, out):
    """Resume an explicitly archived startup failure without replaying native results."""
    start = config.get('resume_episode_start', {}).get(str(task['id']), 1)
    if (isinstance(start, bool) or not isinstance(start, int)
            or start < 1 or start > config['max_episodes']):
        raise ValueError('Invalid resume episode start')
    if start == 1:
        return 0, []
    if not config.get('subagent_rollout') or config.get('persistent_scene_enabled'):
        raise ValueError('Episode resume requires a nonpersistent file rollout')
    prefix = []
    for number in range(1, start):
        saved = json.loads((out / f'episode_{number:03d}' / 'result.json').read_text())
        if (saved.get('status') != 'completed' or saved.get('episode') != number
                or saved.get('task', {}).get('id') != task['id']
                or not isinstance(saved.get('official_result'), dict)):
            raise ValueError('Episode resume requires every preceding native result')
        prefix.append(saved)
    if any((out / f'episode_{number:03d}').exists()
           for number in range(start, config['max_episodes'] + 1)):
        raise ValueError('Archive the failed startup before resuming; never overwrite an episode')
    return start - 1, prefix


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--task-id', type=int, required=True)
    args = parser.parse_args()
    config = json.loads((args.run / 'request.json').read_text())
    config.setdefault('joint_velocity_source','control_interval_position_difference')
    mask_options = episode_self_mask_options(config)
    performance_options = episode_performance_options(config)
    task = next(item for item in config['tasks'] if item['id'] == args.task_id)
    out = args.run / 'tasks' / f'{task["id"]:02d}_{task["name"]}'
    out.mkdir(parents=True, exist_ok=True)
    import fcntl
    execution_lock = (out / '.execution.lock').open('a')
    fcntl.flock(execution_lock, fcntl.LOCK_EX)
    prior_status = out / 'status.json'
    if prior_status.exists():
        prior = json.loads(prior_status.read_text())
        if prior.get('status') in ('completed', 'task_budget_exhausted', 'infrastructure_error', 'finalize_error'):
            print('H3_TASK_REUSE_FINISHED', task['name'], prior['status'], prior.get('worker_pid'), flush=True)
            return
        raise RuntimeError('Task already has an unfinished execution; inspect its saved process before restarting')
    first_episode, previous_episodes = resume_episode_prefix(config, task, out)
    start = time.monotonic()
    deadline = start + config['task_budget_seconds']
    from mobilerua.runtime.b1k.support.execution_budget import ExecutionBudget, effective_deadline
    task_clock=ExecutionBudget(config['task_budget_seconds'],start=start)
    status = {'task': task, 'started_at': now(), 'status': 'initializing', 'episodes': previous_episodes,
              'budget_seconds': config['task_budget_seconds'], 'worker_pid': os.getpid(),
              'gpu': os.environ.get('B1K_GPU'),
              'execution_origin': os.environ.get('MOBILERUA_SCHEDULE_ORIGIN', 'supervisor')}
    write_json(out / 'status.json', status)
    signal.signal(signal.SIGALRM, request_deadline)
    evaluator = bridge = og = None
    scene_runtime=prewarm_executor=prewarm_future=None
    try:
        signal.setitimer(signal.ITIMER_REAL, config['task_budget_seconds'])
        from mobilerua.robots.r1_pro.profile import dataset_overlay, evaluator_robot_config
        os.environ['OMNIGIBSON_DATA_PATH']=str(dataset_overlay(
            os.environ.get('OMNIGIBSON_DATA_PATH',ROOT/'data/datasets'),args.run/'runtime/robot_assets'))
        import torch
        import omnigibson as og
        from omegaconf import OmegaConf
        from omnigibson.eval.evaluator import resolve_instance_ids
        from mobilerua.sim.b1k.evaluator_v391 import Evaluator as SingleEvaluator
        from omnigibson.eval.utils.eval_utils import flatten_obs_dict, seed_everything
        from omnigibson.macros import gm
        from mobilerua.sim.b1k.r1_pro_compat import install_effort_gripper_no_op_compat, install_eager_assisted_grasp_quat2mat, install_prepared_usd_cache
        from omnigibson.controllers.multi_finger_gripper_controller import MultiFingerGripperController,cb
        from omnigibson.objects.usd_object import USDObject
        from omnigibson.utils import transform_utils
        write_json(out/'roboharness_simulator_compat.json',dict(
            effort_gripper_no_op=install_effort_gripper_no_op_compat(MultiFingerGripperController,cb),
            eager_grasp_quat2mat=install_eager_assisted_grasp_quat2mat(transform_utils),
            prepared_usd_cache=install_prepared_usd_cache(USDObject)))
        gm.HEADLESS = True
        gm.RENDER_VIEWER_CAMERA = False
        torch.set_num_threads(4)
        toggle_adapter = {'enabled': False}
        if performance_options['simulator_toggle_cpu_cache']:
            from mobilerua.sim.b1k.simulator_performance import install_toggle_cpu_cache
            toggle_adapter = install_toggle_cpu_cache()
        write_json(out/'simulator_performance.json', toggle_adapter)
        from mobilerua.sim.b1k.scene_runtime import SceneRuntime
        scene_runtime=SceneRuntime(ROOT,args.run,config,DRIVER_SOURCE)
        if scene_runtime.enabled and config.get('motion_backend')=='curobo':
            from concurrent.futures import ThreadPoolExecutor
            from mobilerua.planning.b1k.curobo_client import CuRoboService
            prewarm_executor=ThreadPoolExecutor(max_workers=1,thread_name_prefix='curobo-prewarm')
            from mobilerua.robots.r1_pro.paths import robot_urdf
            urdf=robot_urdf()
            prewarm_future=prewarm_executor.submit(CuRoboService,{**config,**mask_options},
                args.run/'runtime/curobo',urdf)
        class Evaluator(SingleEvaluator):
            def load_metrics(self):
                if not config.get('record_native_metrics',True):return []
                return super().load_metrics()
            def load_policy(self):
                policy = Bridge(self.robot_camera_names, deadline)
                if config.get('navigation_physical_contact_stop',False):
                    from mobilerua.sim.b1k.navigation_contact import NavigationContactSensor
                    sensor=NavigationContactSensor(self.instance_eval_states[0].env_accessor.robot)
                    policy.navigation_contact_provider=sensor.sample
                policy.rendering_context=og.sim.render_on_step
                if config.get('record_control_timing',False):
                    from mobilerua.sim.b1k.simulator_performance import NativeStageTiming
                    profile_scope=config.get('profile_native_scope','context')
                    policy.native_stage_timing=NativeStageTiming(og.sim._sim_context,simulator=og.sim,
                        profile_path=args.run/('native_action_profile.pstats' if profile_scope=='apply_actions'
                            else 'native_context_profile.pstats'),
                        profile_steps=config.get('profile_native_steps',0),profile_scope=profile_scope)
                if config.get('exclude_controller_wait_from_budget',False):policy.task_budget_clock=task_clock
                if config.get('gt_grasp_enabled', False):
                    raise ValueError('Legacy gt_grasp_enabled mode is removed')
                joint_source=config.get('joint_velocity_source','control_interval_position_difference')
                if joint_source not in ('reported_proprio','native_position_difference','control_interval_position_difference'):
                    raise ValueError('Unsupported joint velocity source')
                if joint_source!='reported_proprio' or config.get('joint_velocity_diagnostics',False):
                    from mobilerua.robots.r1_pro.joint_velocity import native_position_velocities
                    robot=self.instance_eval_states[0].env_accessor.robot
                    policy.joint_velocity_provider=lambda: native_position_velocities(robot)
                    policy.joint_velocity_source=joint_source
                    if joint_source=='control_interval_position_difference':
                        from mobilerua.robots.r1_pro.joint_velocity import ControlIntervalJointVelocity
                        policy.joint_velocity_interval=ControlIntervalJointVelocity()
                base_source=config.get('base_velocity_source','reported_proprio')
                if base_source not in ('reported_proprio','control_interval_position_difference'):
                    raise ValueError('Unsupported base velocity source')
                if base_source=='control_interval_position_difference':
                    from mobilerua.robots.r1_pro.base_velocity import native_base_joint_state, ControlIntervalBaseVelocity
                    robot=self.instance_eval_states[0].env_accessor.robot
                    policy.base_joint_state_provider=lambda: native_base_joint_state(robot)
                    policy.base_velocity_interval=ControlIntervalBaseVelocity()
                source=config.get('base_yaw_rate_source','base_qvel')
                if source not in ('base_qvel','body_angular_velocity','physics_interval_angular_velocity'):
                    raise ValueError('Unsupported base yaw-rate source')
                if config.get('base_velocity_diagnostics',False) or source!='base_qvel':
                    robot=self.instance_eval_states[0].env_accessor.robot
                    policy.base_angular_velocity_provider=lambda: robot.get_angular_velocity()
                    policy.base_yaw_rate_source=source
                    if source=='physics_interval_angular_velocity':
                        from mobilerua.robots.r1_pro.base_velocity import PhysicsAngularInterval
                        policy.physics_angular_interval=PhysicsAngularInterval(og.sim.get_sim_step_dt())
                        def sample_velocity(_):
                            if policy.physics_angular_interval.active:
                                policy.physics_angular_interval.sample(robot.get_angular_velocity().detach().cpu().numpy(),og.sim.get_physics_dt())
                        policy.velocity_subscription=og.sim._physics_context._physx_interface.subscribe_physics_on_step_events(
                            sample_velocity,pre_step=False,order=100)
                if config.get('navigation_geometry_source','vggt')=='gt_depth':
                    sensor_name=self.robot_camera_names['head'].split('::',1)[1]
                    sensor=self.instance_eval_states[0].env_accessor.robot.sensors[sensor_name]
                    from mobilerua.perception.localization.b1k.gt_depth import read_gt_intrinsic
                    policy.head_intrinsic_provider=lambda: read_gt_intrinsic(sensor,og.sim.render,
                        record=(lambda row: policy.append_step('GT_intrinsic_readiness.jsonl',dict(at=now(),**row)))
                            if policy.record_step_logs else None)
                    wrist_sensors={role:self.instance_eval_states[0].env_accessor.robot.sensors[
                        self.robot_camera_names[role].split('::',1)[1]] for role in ('left_wrist','right_wrist')}
                    policy.wrist_intrinsic_provider=lambda: {role:read_gt_intrinsic(camera,og.sim.render)
                        for role,camera in wrist_sensors.items()}
                return policy
            def _step_fn(self, active_env_indices):
                return native_boundary_step(self, active_env_indices)
        settings = OmegaConf.create({'env_wrapper': {'_target_': 'mobilerua.sim.b1k.rgbd_wrapper.RGBDFullResWrapper'},
                    'policy_name': 'harness_v5', 'headless': True, 'partial_scene_load': True,
                    'max_steps':native_step_limit(config),'write_video':False,'mode':'public_test',
                    'seed': config.get('evaluation_seed',20261020), 'num_envs': 1, 'task': {'name': task['name']}, 'robot': evaluator_robot_config()})
        evaluator = Evaluator(settings)
        from mobilerua.runtime.b1k.startup_prewarm import wait_navigation_prewarm
        wait_navigation_prewarm()
        bridge = evaluator.policy
        def rendered_observation(*, updates=1):
            return render_observation(evaluator, og.sim.render, updates=updates)
        bridge.rendered_observation_provider=rendered_observation
        bridge.scene_runtime=scene_runtime
        bridge.curobo_service_future=prewarm_future
        import itertools
        indices=itertools.count() if scene_runtime.enabled else range(first_episode, config['max_episodes'])
        for iteration in indices:
            if iteration and scene_runtime.enabled:
                transition=scene_runtime.wait()
                args.run,config=transition['run'],transition['config']
                scene_runtime.reload_requested_at=transition['requested_at']
                task=config['tasks'][0]
                out=args.run/'tasks'/f'{task["id"]:02d}_{task["name"]}'
                out.mkdir(parents=True,exist_ok=True)
                start=time.monotonic();task_clock=ExecutionBudget(config['task_budget_seconds'],start=start)
                if config.get('exclude_controller_wait_from_budget',False):bridge.task_budget_clock=task_clock
                status=dict(task=task,started_at=now(),status='initializing',episodes=[],
                    budget_seconds=config['task_budget_seconds'],worker_pid=os.getpid(),
                    gpu=os.environ.get('B1K_GPU'),execution_origin='persistent_same_task_reset')
                write_json(out/'status.json',status)
            index=0 if scene_runtime.enabled else iteration
            deadline=task_clock.deadline
            if time.monotonic() >= deadline:
                break
            directory = out / f'episode_{index + 1:03d}'
            episode = {'task': task, 'episode': index + 1, 'status': 'initializing',
                       'success': False, 'started_at': now()}
            episode_deadline=(min(deadline,time.monotonic()+config['episode_budget_seconds'])
                if config.get('subagent_rollout') and config.get('episode_budget_seconds') else deadline)
            bridge.deadline=episode_deadline
            if config.get('exclude_controller_wait_from_budget',False):
                bridge.episode_budget_clock=ExecutionBudget(min(config.get('episode_budget_seconds') or config['task_budget_seconds'],
                    max(.001,deadline-time.monotonic())))
            with episode_lifecycle(directory, episode, bridge, evaluator._batch_obs, out, status):
                signal.setitimer(signal.ITIMER_REAL, max(.001, episode_deadline-time.monotonic()))
                directory.mkdir(exist_ok=False)
                source = freeze(directory / 'source')
                write_json(directory / 'source_manifest.json', source)
                seed = config.get('evaluation_seed',202610200 + task['id'] * 1000 + index)
                instance_cycle = config.get('instance_indices', [0, 1, 2])
                instance_index = instance_cycle[index % len(instance_cycle)]
                instance = resolve_instance_ids(task['name'], [instance_index], 'public_test')[0]
                episode.update(seed=seed, instance_id=instance, status='running', source_digest=source['digest'],
                    native_finalize={'protocol': 'single_env_v391_policy_boundary_v1',
                        'driver_loaded_sha256': hashlib.sha256(DRIVER_SOURCE).hexdigest(),
                        'native_steps_preserved': True, 'success_source': 'official v3.9.1 env.task.success and native metrics'})
                episode_config = {**config, **mask_options, **performance_options, 'episode_seed': seed, 'source_digest': source['digest'],
                                  'registry_path': str(ROOT / 'interfaces')}
                write_json(directory / 'run_config.json', episode_config)
                write_json(directory / 'result.json', episode)
                status.update(status='running', current_episode=index+1, elapsed_seconds=time.monotonic()-start)
                write_json(out / 'status.json', status)
                seed_everything(seed)
                bridge.begin(directory, task['name'])
                metrics_directory=directory/'metrics' if config.get('record_native_metrics',True) else None
                if metrics_directory is not None:metrics_directory.mkdir()
                with cooperative_deadline() as deadline_state:
                    results = evaluator.run([instance], write_video=False,metrics_dir=str(metrics_directory) if metrics_directory is not None else None,
                                            rollout_id=seed, video_fps=30)
                    # Protect the transition from native return to durable outcome.
                    # Finalization has its own budget-aware IPC and lifecycle cleanup.
                    signal.setitimer(signal.ITIMER_REAL, 0)
                outcome = results[instance]
                episode.update(status='completed', success=bool(outcome['success']), official_result=outcome,
                    native_result=outcome, physical_action_steps=bridge.executed_steps,
                    policy_action_count=bridge.action_count, native_closure=bridge.closure,
                    deadline_requested=deadline_state['deadline_requested'] or time.monotonic() >= effective_deadline(bridge))
                if bridge.official_evaluation_clock is not None:
                    bridge.official_evaluation_clock.finish()
                    episode['official_timing']=bridge.official_evaluation_clock.report()
                if episode['deadline_requested']:
                    signal.setitimer(signal.ITIMER_REAL, 0)
                if not bridge.terminal_recorded:
                    bridge.terminal(evaluator._batch_obs(), verify=not episode['deadline_requested'])
            print('H4_EPISODE_END', task['name'], index+1, episode['status'], episode['success'], flush=True)
            if config.get('subagent_rollout') and (directory/'video_manifest.json').exists():
                completed_video=subprocess.run([sys.executable,'-m',
                    'mobilerua.evaluation.b1k.probes.render_rollout_video','--episode',str(directory)],
                    cwd=directory/'source',env=dict(os.environ,PYTHONPATH=str(directory/'source')),
                    stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
                (directory/'rollout_video_render.log').write_text(completed_video.stdout)
                if completed_video.returncode:
                    episode.setdefault('finalize_errors',[]).append(dict(stage='rollout_mosaic',
                        type='VideoRenderFailure',message=completed_video.stdout[-2000:]))
                    episode['status']='finalize_error'
                    write_json(directory/'result.json',episode)
                    status['episodes'][-1]=dict(episode)
                    write_json(out/'status.json',status)
            if config.get('subagent_rollout'):
                from mobilerua.envs.b1k.recording.preview_retention import remove_finished_episode_images
                try:
                    removed=remove_finished_episode_images(directory/'human')
                    write_json(directory/'preview_cleanup.json',dict(deleted_images=removed,
                        reason='File-only episode closed; videos and input coordinate JSON retained'))
                except OSError as error:
                    write_json(directory/'preview_cleanup.json',dict(error=str(error)))
            if episode.get('deadline_requested') and not config.get('subagent_rollout'):
                break
            if scene_runtime.enabled:
                if episode['status']!='completed':
                    status.update(status='infrastructure_error',error='Persistent episode did not close cleanly')
                    break
                status.update(status='completed',finished_at=now(),elapsed_seconds=time.monotonic()-start)
                write_json(out/'status.json',status)
                continue
            if not episode['success']:
                # A failed operation is revised through the next Astra decision/episode;
                # stop repeated infrastructure errors instead of fabricating task attempts.
                if episode['status'] == 'error' and len(status['episodes']) >= 2 and status['episodes'][-2]['status'] == 'error':
                    status['status'] = 'infrastructure_error'
                    break
        if status['status'] != 'infrastructure_error':
            status['status'] = ('task_budget_exhausted' if time.monotonic() >= task_clock.deadline or any(e.get('deadline_requested') for e in status['episodes']) else
                                'finalize_error' if any(e['status'] == 'finalize_error' for e in status['episodes']) else 'completed')
    except TaskDeadline:
        status.update(status='task_budget_exhausted', reason='Configured cumulative wall-clock limit')
    except Exception as error:
        status.update(status='infrastructure_error', error=f'{type(error).__name__}: {error}', traceback=traceback.format_exc())
        traceback.print_exc()
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        if bridge is not None:
            subscription=getattr(bridge,'velocity_subscription',None)
            if subscription is not None:
                try:subscription.unsubscribe()
                except BaseException as error:
                    status.setdefault('finalize_errors',[]).append({'stage':'velocity_subscription_close',**error_detail(error)})
            try:
                status.setdefault('finalize_errors', []).extend(bridge.close())
            except BaseException as error:
                status.setdefault('finalize_errors', []).append({'stage': 'bridge_close', **error_detail(error)})
        if prewarm_future is not None:
            try:prewarm_future.result(timeout=240).close()
            except BaseException as error:
                status.setdefault('finalize_errors',[]).append({'stage':'curobo_service_close',**error_detail(error)})
        if prewarm_executor is not None:prewarm_executor.shutdown(wait=True)
        if scene_runtime is not None:scene_runtime.publish('closed')
        if status['status'] in ('running', 'initializing'):
            status.update(status='infrastructure_error', error='Task exited without a terminal outcome')
        status.update(finished_at=now(), elapsed_seconds=time.monotonic() - start)
        try:
            write_json(out / 'status.json', status)
        except BaseException as error:
            status.setdefault('finalize_errors', []).append({'stage': 'task_status_save', **error_detail(error)})
            traceback.print_exc()
        if evaluator is not None:
            try:
                evaluator.env.close()
            except BaseException as error:
                status.setdefault('finalize_errors', []).append({'stage': 'environment_close', **error_detail(error)})
        if og is not None:
            try:
                og.shutdown()
            except SystemExit as error:
                if error.code not in (None, 0):
                    status.setdefault('finalize_errors', []).append({'stage': 'simulator_shutdown', **error_detail(error)})
            except BaseException as error:
                status.setdefault('finalize_errors', []).append({'stage': 'simulator_shutdown', **error_detail(error)})
        if status.get('finalize_errors') and status['status'] == 'completed':
            status['status'] = 'finalize_error'
        try:
            write_json(out / 'status.json', status)
        except BaseException:
            traceback.print_exc()


if __name__ == '__main__':
    main()
