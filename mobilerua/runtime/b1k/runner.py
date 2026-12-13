"""Prepare immutable jobs, drive rollout agents, and own finite simulation tasks."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import threading
import time
import traceback
import uuid

from mobilerua.transport.b1k.files import write_json
from mobilerua.config.b1k.paths import ROOT
from mobilerua.runtime.b1k.support.evaluation_clock import DEFAULT_QUERY_LIMIT_SECONDS
import mobilerua.runtime.b1k.deployment as deployment
from mobilerua.policies.b1k.codex import CodexAgent, append
from mobilerua.policies.b1k.external import ExternalAgent
from mobilerua.config.b1k import assets, configured_path, git, remote_path, selections, simulator_manifest, verify_task_definitions
from mobilerua.transport.b1k.events import EventLog, assert_current, read, ready_boundary, snapshot_boundary
from mobilerua.runtime.b1k.command_failures import ConsecutiveCommandFailures, CommandFailureLimit, DEFAULT_COMMAND_FAILURE_LIMIT


class NativeEpisodeFailure(RuntimeError):
    """A terminal infrastructure error is different from native task failure."""


def environment(config):
    env = os.environ.copy()
    env.update(HARNESS_REMOTE_ROOT=remote_path(ROOT, config),
        HARNESS_PATH_MAP=json.dumps([[str(configured_path(config['deployment']['workspace']).resolve()),
            config['deployment']['remote_workspace']]]),
        CUROBO_PYTHON=os.path.abspath(configured_path(config['runtime']['curobo_python'])),
        CUDA_HOME=config['runtime']['cuda_home'],
        B1K_DEPENDENCY_SOURCES=json.dumps({key: str(configured_path(value))
            for key, value in config['runtime'].get('dependency_sources', {}).items()}),
        B1K_SIMULATOR_ROOT=str(configured_path(config['simulator']['path'])))
    return env


def doctor(config):
    report = dict(passed=True, checks={}, errors=[])
    def check(name, function):
        try:
            value = function()
            report['checks'][name] = value if value is not None else True
        except (OSError, ValueError, KeyError, RuntimeError, subprocess.SubprocessError) as error:
            report['passed'] = False
            report['errors'].append(dict(check=name, error=type(error).__name__ + ': ' + str(error)))
    check('simulator', lambda: simulator_manifest(source=config['simulator']['path']))
    check('task_definitions', lambda: verify_task_definitions(simulator_manifest(source=config['simulator']['path'])))
    check('assets', lambda: assets(config))
    def prompt_templates():
        from mobilerua.policies.b1k.prompts import load_prompts
        value=load_prompts(config['agent'].get('request_prompt_file'))
        return {k:v for k,v in value.items() if k!='templates'}
    check('prompt_templates',prompt_templates)
    def runtime():
        for field in ('image', 'adapter_root'):
            path = configured_path(config['runtime'][field])
            if not path.exists():
                raise FileNotFoundError('Missing runtime component: ' + str(path))
        if config['runtime'].get('isaac_texture_seed'):
            seed = configured_path(config['runtime']['isaac_texture_seed'])
            if not seed.is_dir():
                raise FileNotFoundError('Missing Isaac texture cache seed: ' + str(seed))
        return deployment.adapter_manifest(config)
    check('runtime', runtime)
    def executable():
        value = shutil.which(config['agent'].get('executable', 'codex'))
        if not value:
            raise FileNotFoundError('Install/sign in to Codex on the coordinator host')
        return subprocess.check_output([value, '--version'], text=True).strip()
    if config['agent']['backend'] == 'codex_app_server':
        check('codex', executable)
        if config['agent'].get('filesystem_sandbox',False):
            def sandbox():
                from mobilerua.policies.b1k.filesystem_sandbox import FilesystemSandbox
                environment=FilesystemSandbox(shutil.which(config['agent'].get('executable','codex')),
                    compatible_proxy=True,runtime_helpers=('codex-code-mode-host',))
                try:
                    result=subprocess.run(environment.command('--version'),env=environment.environment,
                        capture_output=True,text=True,timeout=15,check=True)
                    return dict(engine='bubblewrap',version=result.stdout.strip(),host_root_mounted=False)
                finally:environment.close()
            check('filesystem_sandbox',sandbox)
    def native_manifests():
        # Run in a child so host-path overrides do not mutate another task's environment.
        program = ('from mobilerua.perception.localization.b1k.orbslam3_deployment import load_deployment as orb; '
            'from mobilerua.planning.b1k.curobo_deployment import load_deployment as cu; '
            'orb(' + repr(str(configured_path(config['runtime']['orbslam3_manifest']))) + '); '
            'cu(' + repr(str(configured_path(config['runtime']['curobo_manifest']))) + ')')
        result = subprocess.run([sys.executable, '-c', program], cwd=ROOT, env=environment(config),
            text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(result.stdout[-3500:])
        return dict(orbslam3=config['runtime']['orbslam3_manifest'], curobo=config['runtime']['curobo_manifest'])
    check('native_manifests', native_manifests)
    report['selection_count'] = len(selections(config))
    report['scope'] = 'Read-only source/assets/runtime/manifest checks; no simulation or model inference'
    return report


def prepare(config, run):
    config=json.loads(json.dumps(config))
    for name in ('prefix','image','adapter_root','curobo_python','ik_python','orbslam3_manifest','curobo_manifest'):
        if config['runtime'].get(name):
            config['runtime'][name]=os.path.abspath(configured_path(config['runtime'][name]))
    config['assets']['source']=str(configured_path(config['assets']['source']).resolve())
    from mobilerua.robots.r1_pro.asset_cache import configured_cache
    config['assets']['robot_source']=str(configured_cache(config).resolve())
    config['deployment']['workspace']=str(configured_path(config['deployment']['workspace']).resolve())
    if config['deployment'].get('ssh_identity'):
        config['deployment']['ssh_identity']=str(configured_path(config['deployment']['ssh_identity']))
    run = configured_path(run).resolve()
    if run.exists():
        raise FileExistsError('Use a new run directory: ' + str(run))
    assets(config, create=True)
    checks = doctor(config)
    if not checks['passed']:
        raise RuntimeError('Preflight failed: ' + json.dumps(checks['errors'], ensure_ascii=False))
    run.mkdir(parents=True)
    from mobilerua.policies.b1k.prompts import load_prompts
    prompt_snapshot=load_prompts(config['agent'].get('request_prompt_file'),freeze_to=run/'request_prompts.yaml')
    write_json(run/'request_prompts.json',{k:v for k,v in prompt_snapshot.items() if k!='templates'})
    config['agent']['request_prompt_file']=str(run/'request_prompts.yaml')
    write_json(run / 'doctor.json', checks)
    write_json(run / 'config.json', config)
    snapshot = config.get('source_snapshot')
    if snapshot:
        from mobilerua.core.provenance import source_manifest
        if source_manifest()['source_sha256'] != snapshot['package_sha256']:
            raise ValueError('Frozen B1K package differs from its reproduction manifest')
        revision = snapshot['commit']
        difference = ''
    else:
        revision = git(ROOT, 'rev-parse', 'HEAD')
        difference = git(ROOT, 'diff', 'HEAD', '--', '.', ':!simulator')
    manifest = dict(schema_version=1, run_id=run.name, created_at=time.time(), state='preparing',
        main_revision=revision, main_diff_sha256=hashlib.sha256(difference.encode()).hexdigest(),
        simulator=simulator_manifest(source=config['simulator']['path']), assets=assets(config), runtime_adapters=deployment.adapter_manifest(config),
        purpose=config['purpose'], agent_backend=config['agent']['backend'],
        full_catalog=len({row['task']['id'] for row in selections(config)}) == 100,
        jobs=[], workers=config['workers'])
    write_json(run / 'manifest.json', manifest)
    try:
        for job in selections(config):
            job = dict(job)
            path = Path('jobs') / job['job_id'] / 'evaluation'
            job['evaluation_path'] = str(path)
            # Resource ceiling is separate from official query/simulator accounting.
            seconds = (job['official_max_steps'] + DEFAULT_QUERY_LIMIT_SECONDS +
                config['startup_timeout_seconds'] + config['finalize_timeout_seconds'])
            if config['purpose'] == 'infrastructure_probe':
                seconds = config['startup_timeout_seconds'] + config['feedback_timeout_seconds'] * 3 + config['finalize_timeout_seconds']
            job['resource_seconds'] = seconds
            command = [sys.executable, '-m', 'mobilerua.config.b1k.prepare', '--primitive-agent',
                '--localization-backend', 'orbslam3_rgbd', '--motion-backend', 'curobo',
                '--voxel-fusion-backend','curobo',
                '--orbslam3-manifest', str(configured_path(config['runtime']['orbslam3_manifest'])),
                '--curobo-manifest', str(configured_path(config['runtime']['curobo_manifest'])),
                '--task-name', job['task']['name'], '--episodes', '1', '--instances', str(job['instance_index']),
                '--controller-hz', '30', '--orbslam3-tracking-hz', '6', '--record-video', '--record-step-logs', '--purpose', config['purpose'],
                '--task-budget-seconds', str(seconds), '--max-steps', str(config.get('probe_max_steps') or job['official_max_steps']),
                '--no-exclude-controller-wait-from-budget', '--run', str(run / path)]
            result = subprocess.run(command, cwd=ROOT, env=environment(config), text=True,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            (run / path.parent).mkdir(parents=True, exist_ok=True)
            (run / path.parent / 'prepare.log').write_text(result.stdout)
            if result.returncode:
                raise RuntimeError('prepare_run failed for ' + job['job_id'] + ': ' + result.stdout[-2500:])
            request = read(run / path / 'request.json')
            request.update(simulator_revision=config['simulator']['revision'], evaluation_job=job,
                evaluation_seed=job['seed'], evaluation_timing_mode='official_accounted_wall',
                official_wall_budget_seconds=job['official_max_steps'], task_budget_seconds=seconds,
                episode_budget_seconds=seconds, exclude_controller_wait_from_budget=False,
                record_native_metrics=True, record_control_timing=True,
                decision_source=config['agent']['backend'],
                controller_identity=('current_operator_session' if config['agent']['backend'] == 'external'
                    else 'per_rollout_codex_process'),
                controller_context_mode=config['agent'].get('context_mode','episode'),
                controller_filesystem_sandbox=config['agent'].get('filesystem_sandbox',False),
                subagents_spawned=False, subagent_model=config['agent'].get('model'),
                subagent_reasoning_effort=config['agent'].get('effort'),
                primitive_agent_idle_timeout_seconds=DEFAULT_QUERY_LIMIT_SECONDS,
                controller_request_timeout_seconds=DEFAULT_QUERY_LIMIT_SECONDS,
                subagent_decision_timeout_seconds=DEFAULT_QUERY_LIMIT_SECONDS,
                curobo_python=remote_path(config['runtime']['curobo_python'],config),
                ik_python=remote_path(config['runtime']['ik_python'],config),
                curobo_cache_dir=remote_path(run/path.parent/'cache/curobo',config),
                max_agent_calls=job['official_max_steps'] + 1, evaluation_run_id=run.name)
            request['request_prompt_file']=remote_path(run/'request_prompts.yaml',config)
            if config.get('primitive_replay_sync'):
                if config['purpose'] != 'infrastructure_probe':
                    raise ValueError('Replay synchronization requires an infrastructure probe')
                request['primitive_replay_sync'] = True
            if config.get('primitive_replay_navigation'):
                if config['purpose'] != 'infrastructure_probe':
                    raise ValueError('Recorded navigation requires an infrastructure probe')
                request['primitive_replay_navigation'] = remote_path(config['primitive_replay_navigation'],config)
                request['primitive_replay_navigation_sha256'] = config['primitive_replay_navigation_sha256']
            write_json(run / path / 'request.json', request)
            manifest['jobs'].append(job)
            write_json(run / 'manifest.json', manifest)
        manifest.update(state='prepared', prepared_at=time.time())
    except BaseException as error:
        manifest.update(state='prepare_error', error=str(error))
        raise
    finally:
        write_json(run / 'manifest.json', manifest)
    return run


def episode_path(run, job):
    task = job['task']
    return Path(run) / job['evaluation_path'] / 'tasks' / f'{task["id"]:02d}_{task["name"]}' / 'episode_001'


def request_finish(episode, reason):
    episode = Path(episode)
    config = read(episode / 'run_config.json')
    if config.get('human_session_id') and read(episode / 'result.json').get('status') in ('initializing', 'running'):
        write_json(episode / 'primitives/finish.json', dict(session_id=config['human_session_id'], reason=reason))


def submit(episode, observation, code, identifier, folder):
    from mobilerua.commands.b1k.protocol import validate_action
    validate_action(code)
    assert_current(episode, observation)
    path = Path(folder) / (identifier + '.py')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(code + '\n')
    result = subprocess.run([sys.executable, '-m', 'mobilerua.evaluation.b1k.probes.primitive_agent', 'submit',
        '--episode', str(episode), '--request-id', identifier, '--code-file', str(path)],
        cwd=ROOT, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError('Primitive submission failed: ' + result.stdout[-2000:])
    return json.loads(result.stdout)


def drive_job(run, job, config, journal, launcher, stop):
    episode = episode_path(run, job)
    agent = None
    began = time.monotonic()
    awaiting_since = began
    last_token = None
    decisions = 0
    context_controls = 0
    last_observation = None
    pending_context_request = None
    handled_reviews = set()
    finish_requested = False
    job_folder = Path(run) / 'jobs' / job['job_id']
    state = dict(job_id=job['job_id'], episode=str(episode), state='starting', started_at=time.time())
    failures = ConsecutiveCommandFailures(config['agent'].get(
        'max_consecutive_command_failures', DEFAULT_COMMAND_FAILURE_LIMIT))
    state.update(consecutive_command_failures=0, command_failure_limit=failures.limit)
    def record_command_failure(change):
        if change is None:return
        packet=dict(at=time.time(), **change)
        append(job_folder/'command_failures.jsonl',packet)
        state.update(consecutive_command_failures=failures.count, command_failure_limit=failures.limit)
        write_json(job_folder/'state.json',state)
        write_json(job_folder/'command_failures.json',packet)
        if failures.exhausted:
            raise CommandFailureLimit(f'{failures.limit} consecutive command/planning failures; '
                +str(change.get('reason')))
    def handle_execution_start():
        nonlocal pending_context_request
        if agent is None or pending_context_request is None or last_observation is None:return
        from mobilerua.transport.b1k.events import execution_boundary
        marker=execution_boundary(episode,pending_context_request,last_observation['session_id'])
        if marker is None:return
        if hasattr(agent,'finish_decision'):agent.finish_decision()
        append(job_folder/'execution_starts.jsonl',marker)
        journal.publish(job['job_id']+':executing:'+pending_context_request,
            'primitive_execution_started',job_id=job['job_id'],
            **{key:value for key,value in marker.items() if key!='at'})
        pending_context_request=None
    def handle_review():
        nonlocal awaiting_since
        preview=read(episode/'primitives/review.json')
        if preview.get('status')!='pending' or preview['review_id'] in handled_reviews:return False
        from mobilerua.policies.b1k.review import snapshot_review, deliver_decision
        if last_observation is None:raise RuntimeError('Review appeared without its decision observation')
        frozen=snapshot_review(episode,job_folder/'review_inputs',preview)
        state.update(state='reviewing',review_id=preview['review_id'])
        write_json(job_folder/'state.json',state)
        journal.publish(job['job_id']+':review:'+preview['review_id'],'review_ready',
            job_id=job['job_id'],request_id=preview['request_id'],review_id=preview['review_id'])
        review_input=last_observation
        attempt=0
        while True:
            try:
                verdict=agent.review(review_input,frozen,timeout=DEFAULT_QUERY_LIMIT_SECONDS)
                break
            except ValueError as error:
                record_command_failure(failures.failure(
                    f'review:{preview["review_id"]}:format:{attempt}',
                    source='review_format',reason=str(error)))
                attempt+=1
                from mobilerua.policies.b1k.prompts import load_prompts, prompt_version, render_prompt
                prompts=last_observation.get('prompt_templates') or load_prompts()
                if prompt_version(prompts)==1:
                    review_input=dict(last_observation,prompt=render_prompt('review_retry',prompts=prompts,
                        observation_prompt=last_observation['prompt'],error=str(error)))
                else:
                    review_input=dict(last_observation,review_feedback=str(error))
        if read(episode/'result.json').get('status') not in ('initializing','running'):return True
        decision=deliver_decision(episode,preview,verdict,thread_id=agent.thread_id)
        append(job_folder/'reviews.jsonl',dict(at=time.time(),**decision))
        journal.publish(job['job_id']+':reviewed:'+preview['review_id'],'review_decided',
            job_id=job['job_id'],**decision)
        handled_reviews.add(preview['review_id'])
        awaiting_since=time.monotonic()
        state.update(state='waiting_feedback')
        write_json(job_folder/'state.json',state)
        return True

    try:
        while True:
            handle_execution_start()
            if stop.is_set() or (Path(run) / 'STOP').exists():
                raise InterruptedError('Evaluation stopped')
            native = read(episode / 'result.json')
            if native and native.get('status') not in ('initializing', 'running'):
                outcome=native.get('official_result') or native.get('native_result') or {}
                if native['status']!='completed':
                    raise NativeEpisodeFailure('Native episode '+native['status']+': '+str(native.get('error',native.get('failure'))))
                if (outcome.get('q_score') or {}).get('final') is None:
                    raise NativeEpisodeFailure('Native evaluator did not produce a final Q-score')
                journal.publish(job['job_id'] + ':finished', 'episode_finished', job_id=job['job_id'],
                    episode_id=str(episode.relative_to(run)), native_status=native['status'])
                state.update(state='completed', native_status=native['status'])
                return state
            if launcher.poll() is not None:
                raise RuntimeError('Simulation exited before a terminal episode record')
            if finish_requested:
                if time.monotonic() - awaiting_since > config.get('finalize_timeout_seconds', 600):
                    raise TimeoutError('Native episode finalization deadline exceeded after finish request')
                stop.wait(.1)
                continue
            if agent is None and (episode / 'run_config.json').exists():
                factory = ExternalAgent if config['agent']['backend'] == 'external' else CodexAgent
                options=dict(config['agent'])
                frozen_prompts=episode/'source/configs/b1k/prompts/primitive_requests.yaml'
                requested=read(episode/'run_config.json').get('request_prompt_file')
                if requested:
                    from mobilerua.config.b1k.paths import local_path
                    options['request_prompt_file']=str(local_path(requested))
                elif frozen_prompts.is_file():
                    options['request_prompt_file']=str(frozen_prompts)
                agent = factory(job_folder / 'agent', options, stop=stop)
                journal.publish(job['job_id'] + ':started', 'episode_started', job_id=job['job_id'],
                    episode_id=str(episode.relative_to(run)), thread_id=agent.thread_id)
                state.update(state='waiting_observation', thread_id=agent.thread_id)
                write_json(job_folder / 'state.json', state)
            if handle_review():continue
            boundary = ready_boundary(episode)
            if not boundary or boundary['token'] == last_token:
                limit = config['startup_timeout_seconds'] if last_token is None else config['feedback_timeout_seconds']
                if time.monotonic() - awaiting_since > limit:
                    raise TimeoutError('Initial observation/primitive feedback deadline exceeded')
                stop.wait(.1)
                continue
            observation = snapshot_boundary(episode, job_folder / 'inputs', boundary)
            record_command_failure(failures.observe(observation.get('previous_action_and_result')))
            handle_execution_start()
            last_observation = observation
            event = journal.publish(job['job_id'] + ':' + boundary['token'], 'observation_ready',
                job_id=job['job_id'], episode_id=str(episode.relative_to(run)),
                session_id=observation['session_id'], request_id=(observation.get('previous_action_and_result') or {}).get('request_id'),
                step=observation['step'], observation_id=boundary['token'],
                observation_path=str(job_folder / 'inputs' / boundary['token'] / 'input.json'))
            if agent is None:
                raise RuntimeError('Ready observation appeared without an initialized rollout agent')
            feedback = None
            attempt=0
            while True:
                # The native clock owns remaining budget and drops expired inputs.
                code = agent.decide(observation, timeout=DEFAULT_QUERY_LIMIT_SECONDS, feedback=feedback)
                if read(episode/'result.json').get('status') not in ('initializing','running'):
                    break
                try:
                    from mobilerua.commands.b1k.protocol import validate_action
                    name=validate_action(code)
                    from mobilerua.policies.b1k.subtasks import CONTEXT_PRIMITIVES
                    if name in CONTEXT_PRIMITIVES:
                        from mobilerua.commands.b1k.protocol import action_arguments
                        action_arguments(code)
                    break
                except ValueError as error:
                    append(job_folder / 'submission_attempts.jsonl', dict(at=time.time(),
                        observation_id=boundary['token'], accepted=False, error=str(error), code=code))
                    feedback = str(error)
                    record_command_failure(failures.failure(
                        f'decision:{boundary["token"]}:{decisions+context_controls}:format:{attempt}',
                        source='command_format',reason=str(error)))
                    attempt+=1
            if read(episode/'result.json').get('status') not in ('initializing','running'):
                continue  # A native end preempts a late model reply without another submission.
            identifier = f'{job["job_id"]}_{event["sequence"]:06d}_{decisions+context_controls:06d}'
            from mobilerua.policies.b1k.subtasks import CONTEXT_PRIMITIVES
            from mobilerua.commands.b1k.protocol import action_arguments
            if validate_action(code) in CONTEXT_PRIMITIVES:
                # Simulator remains paused. Re-read/verify the current boundary,
                # then supply its latest observation again after the control.
                # Never send a context command to the physical primitive CLI.
                assert_current(episode,observation)
                parsed=action_arguments(code)
                if hasattr(agent,'context_action'):
                    result=agent.context_action(parsed['name'],parsed['args'],request_id=identifier)
                else:
                    result=dict(ok=False,reached=False,status='context_unavailable',steps_used=0)
                action_file=job_folder/'actions'/(identifier+'.py')
                action_file.parent.mkdir(parents=True,exist_ok=True)
                action_file.write_text(code+'\n')
                reply=dict(status='completed',request_id=identifier,result=result,context_control=True)
                write_json(job_folder/'context_actions'/(identifier+'.json'),reply)
                append(job_folder/'submission_attempts.jsonl',dict(at=time.time(),accepted=True,
                    observation_id=boundary['token'],request_id=identifier,code=code,reply=reply,context_control=True))
                journal.publish(identifier+':context','subtask_context_control',job_id=job['job_id'],
                    request_id=identifier,primitive=parsed['name'],result=result)
                context_controls+=1
                state.update(state='waiting_observation',context_controls=context_controls)
                write_json(job_folder/'state.json',state)
                awaiting_since=time.monotonic()
                continue
            submitted = submit(episode, observation, code, identifier, job_folder / 'actions')
            pending_context_request=identifier
            append(job_folder / 'submission_attempts.jsonl', dict(at=time.time(), accepted=True,
                observation_id=boundary['token'], request_id=identifier, code=code, reply=submitted))
            journal.acknowledge(job['job_id'], event)
            decisions += 1
            last_token = boundary['token']
            awaiting_since = time.monotonic()
            state.update(state='waiting_feedback', decisions=decisions, last_request_id=identifier)
            write_json(job_folder / 'state.json', state)
            if config['purpose'] == 'infrastructure_probe' and decisions >= config.get('probe_max_decisions', 2):
                # Let the accepted action finish before asking the native evaluator to close.
                deadline = time.monotonic() + config['feedback_timeout_seconds']
                while time.monotonic() < deadline and not stop.is_set():
                    handle_execution_start()
                    if handle_review():continue
                    if read(episode / 'primitives/results' / (identifier + '.json')).get('status') in ('completed', 'error', 'cancelled'):
                        break
                    if read(episode / 'result.json').get('status') not in ('initializing', 'running'):
                        break
                    stop.wait(.1)
                request_finish(episode, 'infrastructure_probe_decision_limit')
                finish_requested = True
                awaiting_since = time.monotonic()
                state.update(state='finishing')
                write_json(job_folder / 'state.json', state)
    except BaseException as error:
        terminal=read(episode/'result.json')
        if (terminal.get('status')=='completed'
                and not isinstance(error,(InterruptedError,KeyboardInterrupt,NativeEpisodeFailure))):
            state.update(state='completed',native_status=terminal['status'],late_decision_discarded=str(error))
            journal.publish(job['job_id']+':finished','episode_finished',job_id=job['job_id'],
                episode_id=str(episode.relative_to(run)),native_status=terminal['status'],late_decision_discarded=True)
            return state
        state.update(state='error', error=type(error).__name__ + ': ' + str(error),
            error_traceback=traceback.format_exc())
        journal.publish(job['job_id'] + ':error', 'worker_error', job_id=job['job_id'], error=state['error'])
        request_finish(episode, state['error'])
        raise
    finally:
        if agent is not None:
            agent.close()
        state['finished_at'] = time.time()
        write_json(job_folder / 'state.json', state)


def execute(run, *, host=None, gpu=None):
    run = configured_path(run).resolve(strict=True)
    config = read(run / 'config.json')
    manifest = read(run / 'manifest.json')
    if manifest.get('state') != 'prepared':
        raise ValueError('Only a prepared, never-started run may execute')
    stop = threading.Event()
    old_signals = {}
    for signum in (signal.SIGINT, signal.SIGTERM):
        old_signals[signum] = signal.signal(signum, lambda *_: stop.set())
    journal = EventLog(run)
    stopper=threading.Thread(target=watch_stop,args=(run,stop),name='evaluation-stop',daemon=True)
    stopper.start()
    manifest.update(state='running', started_at=time.time(), coordinator_pid=os.getpid(),
        coordinator_start_ticks=Path(f'/proc/{os.getpid()}/stat').read_text().split(') ', 1)[1].split()[19])
    write_json(run / 'manifest.json', manifest)
    errors = []
    try:
        # Real host handshake before any GPU allocation; no inference turn is started.
        if config['agent']['backend'] == 'codex_app_server':
            probe = CodexAgent(run / 'bridge_preflight', config['agent'], stop=stop)
            probe.close()
        for start in range(0, len(manifest['jobs']), config['workers']):
            if stop.is_set() or (run / 'STOP').exists():
                raise InterruptedError('Evaluation stopped')
            jobs = manifest['jobs'][start:start + config['workers']]
            allocation = f'allocation_{start:04d}_{uuid.uuid4().hex[:8]}'
            process, log, folder = deployment.start(config, run, jobs, allocation, host=host, gpu=gpu)
            print(json.dumps(dict(event='simulation_started', allocation=allocation, jobs=[job['job_id'] for job in jobs]), ensure_ascii=False), flush=True)
            try:
                with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
                    futures = {pool.submit(drive_job, run, job, config, journal, process, stop): job for job in jobs}
                    for future in as_completed(futures):
                        job = futures[future]
                        try:
                            value = future.result()
                            print(json.dumps(dict(event='episode_finished', **value), ensure_ascii=False), flush=True)
                        except Exception as error:
                            errors.append(dict(job_id=job['job_id'], error=str(error)))
                            print(json.dumps(dict(event='episode_error', **errors[-1]), ensure_ascii=False), flush=True)
                deadline = time.monotonic() + config['finalize_timeout_seconds']
                if stop.is_set():
                    raise InterruptedError('Evaluation stopped')
                while process.poll() is None:
                    if stop.is_set():
                        raise InterruptedError('Evaluation stopped')
                    if time.monotonic() > deadline:
                        raise TimeoutError('Simulation finalization deadline exceeded')
                    stop.wait(.2)
                if process.returncode:
                    errors.append(dict(allocation=allocation, error='GPU launcher returned ' + str(process.returncode)))
                for job in jobs:
                    final=read(episode_path(run,job)/'result.json')
                    if final.get('status')!='completed' or not (episode_path(run,job)/'video_manifest.json').is_file():
                        errors.append(dict(job_id=job['job_id'],error='Episode/video finalization incomplete: '+str(final.get('status'))))
            finally:
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=60)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait(timeout=10)
                release = deployment.cleanup(folder, config)
                log.close()
                if release['status'] not in ('released', 'not_started'):
                    errors.append(dict(allocation=allocation, error='cleanup_pending'))
                    raise RuntimeError('Resource release could not be verified')
            from mobilerua.evaluation.b1k.metrics import collect
            collect(run)
        manifest['state'] = 'completed_with_errors' if errors else 'completed'
    except BaseException as error:
        manifest.update(state='stopped' if isinstance(error, InterruptedError) else 'error', error=str(error))
        raise
    finally:
        stop.set()
        stopper.join(timeout=1)
        manifest.update(finished_at=time.time(), errors=errors)
        write_json(run / 'manifest.json', manifest)
        from mobilerua.evaluation.b1k.metrics import collect
        collect(run)
        for signum, previous in old_signals.items():
            signal.signal(signum, previous)
    return manifest


def watch_stop(run,stop):
    """Wake a pending Codex turn when stop is requested from any NAS client."""
    while not stop.wait(.2):
        if (Path(run)/'STOP').exists():
            stop.set()


def stop_run(run):
    run = configured_path(run).resolve(strict=True)
    (run / 'STOP').touch()
    config = read(run / 'config.json')
    results = []
    for path in (run / 'simulation').glob('*/task.json'):
        results.append(deployment.cleanup(path.parent, config))
    return dict(stop_requested=True, allocations=[dict(status=row['status'], unit=row.get('unit')) for row in results])
