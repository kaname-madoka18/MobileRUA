"""Policy receives public RGB-D/proprioception, interval velocities and the step clock."""
import contextlib
import os
import pickle
import struct
import sys
import time

# The simulator can change its environment after shell startup. Set these
# before NumPy initializes its native pools, also when invoked independently.
for _thread_key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_thread_key] = '1'

import numpy as np
import cv2
cv2.setNumThreads(1)


def receive(stream):
    header = stream.read(8)
    if not header:
        return None
    length = struct.unpack('!Q', header)[0]
    chunks = bytearray()
    while len(chunks) < length:
        chunk = stream.read(length - len(chunks))
        if not chunk:
            raise EOFError('Policy packet ended early')
        chunks.extend(chunk)
    return pickle.loads(chunks)


def send(stream, value):
    data = pickle.dumps(value, protocol=5)
    stream.write(struct.pack('!Q', len(data)))
    stream.write(data)
    stream.flush()


def main():
    directory, task = sys.argv[1:3]
    from pathlib import Path
    import json
    thread_record = {'environment': {key: os.environ[key] for key in
        ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS')},
        'opencv_threads': cv2.getNumThreads(), 'scope': 'policy subprocess only; navigation decisions unchanged'}
    try:
        from threadpoolctl import threadpool_info
        thread_record['loaded_numeric_pools'] = threadpool_info()
    except ImportError:
        thread_record['loaded_numeric_pools'] = None
        thread_record['inspection_status'] = 'threadpoolctl unavailable; explicit pre-import environment retained'
    (Path(directory) / 'policy_numeric_threads.json').write_text(json.dumps(thread_record, indent=2)+'\n')
    output = sys.stdout.buffer
    diagnostics = sys.stderr
    # Reserve stdout's binary buffer once. Per-act redirection changes a
    # process-global stream and races with the persistent cell execution thread.
    sys.stdout = diagnostics
    configuration=json.loads((Path(directory)/'run_config.json').read_text())
    if configuration.get('primitive_agent') and configuration.get('ik_python'):
        # Keep SDK packages first; supply missing RGB-D tool dependencies from
        # the versioned private environment without modifying the shared SDK.
        version=f'python{sys.version_info.major}.{sys.version_info.minor}'
        dependency_site=Path(configuration['ik_python']).parent.parent/'lib'/version/'site-packages'
        if dependency_site.is_dir():sys.path.append(str(dependency_site))
    with contextlib.nullcontext():
        if configuration.get('primitive_agent'):
            from mobilerua.envs.b1k.primitives.policy import Policy
        else:
            from mobilerua.envs.b1k.control.policy import Policy
        policy = Policy(directory, task)
    log_writer=None
    if getattr(policy,'config',{}).get('record_logs_async',True):
        from mobilerua.envs.b1k.recording.async_jsonl import AsyncJsonl
        from mobilerua.runtime.b1k.support.common import set_append_writer
        log_writer=AsyncJsonl(directory)
        set_append_writer(log_writer)
    profile=None;profiled_steps=0
    profile_limit=getattr(policy,'config',{}).get('profile_policy_steps',0)
    if profile_limit:
        import cProfile
        profile=cProfile.Profile()
    def close_navigation():
        try:
            close_images=getattr(policy,'close_images',None)
            if callable(close_images):close_images()
        finally:
            close = getattr(getattr(policy, 'nav', None), 'close', None)
            if callable(close):close()
    try:
        while True:
            request = receive(sys.stdin.buffer)
            if request is None:
                break
            with contextlib.nullcontext():
                if request['op'] == 'reset':
                    close_navigation()
                    policy.reset()
                    response = {'ok': True}
                else:
                    obs = request['obs']
                    geometry_source=getattr(policy,'config',{}).get('navigation_geometry_source','vggt')
                    from mobilerua.perception.localization.b1k.gt_depth import isolate_policy_observation
                    isolate_policy_observation(obs,geometry_source)
                    if request.get('joint_observations'):
                        from mobilerua.manipulation.b1k.native_execution import joint_observation_history
                        obs=dict(obs,native_joint_observations=joint_observation_history(
                            request['joint_observations'],request['simulation_step'],
                            request.get('decision_period_steps',1)))
                    if 'simulation_step' in request:
                        policy.set_simulation_context(request['simulation_step'],request['motion_samples'],
                            request.get('decision_period_steps',1))
                    if request['op'] == 'finalize':
                        try:policy.finalize(obs)
                        finally:
                            close_images=getattr(policy,'close_images',None)
                            if callable(close_images):close_images()
                        response = {'ok': True}
                    else:
                        began = time.perf_counter()
                        from mobilerua.planning.navigation.navigation_maintenance import poll as maintenance_poll
                        maintenance_poll(policy,obs)
                        phase_before = getattr(policy, 'phase', None)
                        capture=profile is not None and profiled_steps<profile_limit and policy.t>=300
                        if capture:profile.enable()
                        try:action = np.asarray(policy.act(obs), np.float32)
                        finally:
                            if capture:
                                profile.disable();profiled_steps+=1
                                if profiled_steps==profile_limit:profile.dump_stats(str(Path(directory)/'policy_profile.pstats'))
                        elapsed = time.perf_counter() - began
                        from mobilerua.robots.r1_pro.contract import validate_native_action
                        validate_native_action(action)
                        if getattr(policy, 'config', {}).get('record_control_timing', False):
                            from mobilerua.runtime.b1k.support.common import append, now
                            nav = policy.nav
                            worker = getattr(nav, '_async_mapping', None)
                            append(Path(directory) / 'policy_step_timing.jsonl', {
                                'at': now(), 'step': policy.t, 'elapsed_seconds': elapsed,
                                'phase_before': phase_before, 'phase_after': policy.phase,
                                'base_action': action[:3].tolist(),
                                'async_model_pending': bool(worker and worker.busy),
                                'geometry_reference_step': nav.reference_step,
                                'bev_render_seconds':getattr(policy,'_last_bev_render_seconds',0.) if getattr(policy,'_last_bev_render_step',None)==policy.t else 0.,
                                'input_image_write_seconds':getattr(policy,'_last_input_image_seconds',0.) if getattr(policy,'_last_input_image_step',None)==policy.t else 0.,
                                'map_version': nav.map_version,
                                'tracking_status': nav.tracking_status,
                                'scope': 'Whole act wall time, including any high-level Astra request; not pure model compute'})
                        active=getattr(getattr(policy,'primitive_runtime',None),'active',None)
                        upstream=(active is not None and 'roboharness' in active) or bool(
                            getattr(policy,'roboharness',None) is not None and not policy.roboharness.initializer.ready())
                        response = {'action': action, 'done': policy.done,'roboharness_action':upstream,
                            'native_timed_execution':bool(getattr(policy,'native_timed_execution',lambda:False)())}
                        control = getattr(policy, 'roboharness', None)
                        if control is not None:
                            response['wide_grasp_steps'] = tuple(control.wide_grasp_steps[arm]
                                for arm in ('left', 'right'))
                        if response['native_timed_execution']:
                            from mobilerua.manipulation.b1k.native_execution import policy_joint_samples
                            response['native_joint_samples']=policy_joint_samples(policy,action)
                        if 'simulation_step' in request:response['simulation_step']=policy.t
            send(output, response)
    except BaseException:
        # A cell may temporarily capture sys.stderr. Preserve fatal transport
        # diagnostics even while that cell is waiting for a primitive reply.
        import traceback
        traceback.print_exc(file=diagnostics)
        raise
    finally:
        try:close_navigation()
        finally:
            if log_writer is not None:
                from mobilerua.runtime.b1k.support.common import set_append_writer
                set_append_writer(None)
                log_writer.close()


if __name__ == '__main__':
    main()
