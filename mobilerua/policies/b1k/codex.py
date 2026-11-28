"""A bounded Codex App Server process per rollout with explicit context lifetimes.

The coordinator owns waiting: no inference turn runs between observations.
Only frozen public JSON state and same-observation RGB-D projection are tools.
"""
from __future__ import annotations

import json
import hashlib
import os
from pathlib import Path
import queue
import shutil
import subprocess
import threading
import time

from mobilerua.transport.b1k.files import write_json
from mobilerua.runtime.b1k.support.evaluation_clock import DEFAULT_QUERY_LIMIT_SECONDS
from mobilerua.policies.b1k.prompts import load_prompts, prompt_version, read_episode_context, render_prompt
from mobilerua.policies.b1k.state_file import read_state_file
from mobilerua.policies.b1k.subtasks import SubtaskContext


PROJECT_TOOL = dict(namespace='b1k_public', name='back_project',
    description='Read-only projection from the current paired head RGB-D. Row/column are original pixels local to the top-left head panel, not full-grid pixels; returns public FK/localization coordinates and observation ID.',
    inputSchema=dict(type='object', properties=dict(
        observation_id=dict(type='string'), row=dict(type='integer'), col=dict(type='integer'),
        frame=dict(type='string', enum=['map', 'base'])),
        required=['observation_id', 'row', 'col', 'frame'], additionalProperties=False))

STATE_TOOL = dict(namespace='b1k_public', name='read_state',
    description='Read the current frozen public-state JSON file. Optionally select top-level state fields. Supply review_id during a review. This tool cannot read arbitrary files or simulator truth.',
    inputSchema=dict(type='object', properties=dict(observation_id=dict(type='string'),
        review_id=dict(type='string'), fields=dict(type='array', items=dict(type='string'), uniqueItems=True)),
        required=['observation_id'], additionalProperties=False))


def read_state(observation, arguments):
    if set(arguments) - {'observation_id', 'review_id', 'fields'}:
        raise ValueError('Only current public state identity and field names are accepted')
    if (arguments['observation_id'] != observation['observation_id']
            or arguments.get('review_id') != observation.get('review_id')):
        raise ValueError('State requested for an expired observation or another review')
    document = read_state_file(observation)
    fields = arguments.get('fields')
    if fields is not None:
        if not isinstance(fields, list) or any(not isinstance(name, str) for name in fields):
            raise ValueError('fields must be an array of top-level public state names')
        document['state'] = {name: document['state'][name] for name in fields}
    return dict(document, file_sha256=observation['public_state_file']['sha256'])


def append(path, row):
    with Path(path).open('a') as stream:
        stream.write(json.dumps(row, ensure_ascii=False) + '\n')


def back_project(observation, arguments):
    import numpy as np
    from mobilerua.commands.b1k.cell_protocol import project_observed
    if observation.get('input_kind')=='review':
        raise ValueError('Review uses its frozen overlays; coordinate projection belongs to the next decision observation')
    if arguments['observation_id'] != observation['observation_id']:
        raise ValueError('Projection requested for an expired observation')
    frame = arguments['frame']
    if frame not in ('map', 'base'):
        raise ValueError('Projection frame must be map or base')
    for name in ('row', 'col'):
        if type(arguments[name]) is not int:
            raise ValueError('Pixel coordinates must be integers')
    with np.load(observation['paired_depth_path'], allow_pickle=False) as sensor:
        step = int(sensor['step'])
        if step != observation['step']:
            raise ValueError('Paired depth differs from the policy observation')
        transform = sensor['base_from_camera']
        if frame == 'map':
            transform = sensor['map_from_base'] @ transform
        result = project_observed(sensor['depth'], sensor['intrinsic'], transform,
            arguments['row'], arguments['col'], frame=frame, step=step)
    return dict(result, observation_id=observation['observation_id'])


class OpaqueProviderFailure(RuntimeError):
    """An unclassified upstream rejection, before any action is submitted."""


def opaque_provider_failure(error):
    if (not isinstance(error, dict) or error.get('codexErrorInfo') != 'other'
            or error.get('additionalDetails') is not None or error.get('misalignment') is not None):
        return False
    message = error.get('message', '')
    prefix = 'Error running remote compact task: '
    if isinstance(message, str) and message.startswith(prefix):
        message = message[len(prefix):]
    try:
        return json.loads(message) == {'detail': 'Bad Request'}
    except (ValueError, TypeError):
        return False


from mobilerua.policies.base import BaseAgent


class CodexAgent(BaseAgent):
    def __init__(self, folder, options, *, stop=None):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.prompts=load_prompts(options.get('request_prompt_file'),
            freeze_to=self.folder/'request_prompts.yaml')
        self.stop = stop or threading.Event()
        binary = shutil.which(options.get('executable', 'codex'))
        if not binary:
            raise FileNotFoundError('Codex executable is unavailable')
        self.options = options
        self.context_mode = options.get('context_mode', 'episode')
        self.subtasks = SubtaskContext(self.folder, enabled=options.get('subtask_context', False))
        if self.subtasks.enabled and (self.context_mode != 'episode' or not options.get('filesystem_sandbox')):
            raise ValueError('Subtask rollback requires episode context and a private filesystem sandbox')
        self.sandbox = None
        if options.get('filesystem_sandbox', False):
            from mobilerua.policies.b1k.filesystem_sandbox import FilesystemSandbox
            self.sandbox = FilesystemSandbox(binary,compatible_proxy=True,
                runtime_helpers=('codex-code-mode-host',))
            self.workspace = self.sandbox.workspace
        else:
            self.workspace = self.folder / 'workspace'
            self.workspace.mkdir(exist_ok=True)
        self.model_workspace = '/workspace' if self.sandbox else str(self.workspace.resolve())
        self.thread_id = self.turn_id = None
        self.sequence = 0
        self.request_sequence = 0
        self.thread_sequence = 0
        self.context_sent = None
        self.skills_sent = None
        self.messages = queue.Queue()
        self.notifications = []
        self.observation = None
        self.closed = False
        self.metadata = dict(backend='codex_app_server', created_at=time.time(),
            state='starting', pid=None, model=options['model'], ephemeral=not self.subtasks.enabled,
            subtask_context=self.subtasks.enabled,
            context_mode=self.context_mode,filesystem_sandbox=bool(self.sandbox),
            sandbox_root=None if self.sandbox is None else str(self.sandbox.root),
            sandbox_http_connect_proxy=bool(self.sandbox and self.sandbox.http_connect_proxy))
        self.stderr = (self.folder / 'stderr.log').open('w')
        environment = self.sandbox.environment.copy() if self.sandbox else os.environ.copy()
        for name in ('CODEX_THREAD_ID', 'CODEX_SESSION_ID'):
            environment.pop(name, None)
        arguments=['app-server', '--listen', 'stdio://', '-c', 'mcp_servers={}']
        if self.context_mode=='decision':
            arguments+=['-c','thread_unload_delay_secs=0']
        command=self.sandbox.command(*arguments) if self.sandbox else [binary,*arguments]
        self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=self.stderr, text=True, bufsize=1, cwd=self.workspace, env=environment)
        self.metadata['pid'] = self.process.pid
        self.reader = threading.Thread(target=self._reader, name='codex-events', daemon=True)
        self.reader.start()
        try:
            self.rpc('initialize', dict(clientInfo=dict(name='b1k_eval', title='B1K evaluation', version='1'),
                capabilities=dict(experimentalApi=True)), timeout=30)
            self.send(dict(method='initialized', params={}))
            self._start_thread()
        except BaseException:
            self.close()
            raise

    def act(self, observation):
        return self.decide(observation)

    def reset(self):
        """在回合边界建立新对话；普通原语完成仍沿用既有上下文。"""
        if self.closed:
            raise RuntimeError('Cannot reset a released B1K agent')
        if self.turn_id:
            raise RuntimeError('Cannot reset during an active model turn')
        if self.thread_id:
            self.rpc('thread/unsubscribe',dict(threadId=self.thread_id),timeout=5)
        self.observation=None
        self.subtasks=SubtaskContext(self.folder,enabled=self.options.get('subtask_context',False))
        if self.sandbox:self.sandbox.clear_inputs()
        self._start_thread()

    def _start_thread(self):
        policy=render_prompt('policy',prompts=self.prompts,context_mode=self.context_mode)
        if self.subtasks.enabled:
            policy+='\n子任务上下文回退已启用：按原语 skill 使用 begin_subtask/end_subtask。回退只影响对话历史，后续使用当前真实观测。'
        elif 'subtask_context' in self.options:
            policy+='\n本回合子任务上下文回退关闭，不使用 begin_subtask/end_subtask，直接选择物理原语。'
        history=dict(ephemeral=False,historyMode='paginated') if self.subtasks.enabled else dict(ephemeral=True)
        response=self.rpc('thread/start',dict(model=self.options['model'],cwd=self.model_workspace,
            **history,approvalPolicy='never',sandbox='read-only',environments=[],
            baseInstructions=policy,dynamicTools=[PROJECT_TOOL,STATE_TOOL],
            config=dict(features=dict(shell_tool=False,multi_agent=False,plugins=False,apps=False,
                view_image=False,code_mode_host=True,browser_use=False,computer_use=False,sleep_tool=False),
                web_search='disabled',project_doc_max_bytes=0,
                model_reasoning_effort=self.options.get('effort','medium'))),timeout=45)
        self.thread_id=response['thread']['id']
        if response['model']!=self.options['model']:
            raise RuntimeError('Codex changed the requested policy model')
        self.thread_sequence+=1
        self.context_sent=self.skills_sent=None
        self.metadata.update(thread_id=self.thread_id,actual_model=response['model'],
            model_provider=response['modelProvider'],state='waiting_observation',
            thread_count=self.thread_sequence,base_instructions_sha256=hashlib.sha256(policy.encode()).hexdigest())
        (self.folder/'policy_prompt.txt').write_text(policy+'\n')
        append(self.folder/'threads.jsonl',dict(at=time.time(),event='started',thread_id=self.thread_id,
            context_mode=self.context_mode))
        self.persist()

    def finish_decision(self, *, keep_review=False):
        """Release context after native execution begins; queued/rejected calls retain it."""
        if self.context_mode!='decision' or keep_review or self.thread_id is None:
            return
        identifier=self.thread_id
        result=self.rpc('thread/unsubscribe',dict(threadId=identifier),timeout=5)
        append(self.folder/'threads.jsonl',dict(at=time.time(),event='unsubscribed',
            thread_id=identifier,result=result))
        self.thread_id=None
        self.context_sent=self.skills_sent=None
        self.observation=None
        if self.sandbox:self.sandbox.clear_inputs()
        self.metadata.update(thread_id=None,last_thread_id=identifier,state='waiting_observation')
        self.persist()

    def persist(self):
        write_json(self.folder / 'agent.json', self.metadata)

    def context_action(self, name, args, *, request_id):
        if self.turn_id is not None:
            raise RuntimeError('A context control requires an idle Codex thread')
        return self.subtasks.handle(name,args,thread_id=self.thread_id,rpc=self.rpc,request_id=request_id)

    def _reader(self):
        try:
            for line in self.process.stdout:
                self.messages.put(json.loads(line))
        except (ValueError, OSError) as error:
            self.messages.put(dict(reader_error=str(error)))
        finally:
            self.messages.put(None)

    def send(self, value):
        self.process.stdin.write(json.dumps(value, ensure_ascii=False) + '\n')
        self.process.stdin.flush()

    def receive(self, deadline, *, cancellable=True):
        while True:
            if cancellable and self.stop.is_set():
                raise InterruptedError('Evaluation stopped')
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError('Codex event deadline exceeded')
            try:
                message = self.messages.get(timeout=min(.25, remaining))
                break
            except queue.Empty:
                continue
        if message is None:
            raise RuntimeError('Codex App Server exited before replying')
        if message.get('reader_error'):
            raise RuntimeError(message['reader_error'])
        # Server notifications contain usage and results, never auth-file contents.
        append(self.folder / 'rpc_events.jsonl', message)
        if 'method' in message and 'id' in message:
            self._tool_request(message)
        elif 'method' in message:
            self.notifications.append(message)
        return message

    def _tool_request(self, message):
        params = message.get('params', {})
        if (message['method'] != 'item/tool/call' or params.get('threadId') != self.thread_id
                or params.get('namespace') != 'b1k_public' or params.get('tool') not in ('back_project', 'read_state')
                or self.observation is None):
            self.send(dict(id=message['id'], error=dict(code=-32601, message='Only current public state and RGB-D projection are supported')))
            return
        try:
            handler = read_state if params['tool']=='read_state' else back_project
            result = handler(self.observation, params['arguments'])
            success = True
        except (ValueError, KeyError, OSError) as error:
            result, success = dict(error=str(error)), False
        append(self.folder / 'public_tools.jsonl', dict(at=time.time(), call_id=params['callId'],
            tool=params['tool'], observation_id=self.observation['observation_id'], arguments=params['arguments'], result=result))
        self.send(dict(id=message['id'], result=dict(success=success,
            contentItems=[dict(type='inputText', text=json.dumps(result, ensure_ascii=False))])))

    def rpc(self, method, params, *, timeout=30, cancellable=True):
        self.sequence += 1
        identifier = self.sequence
        self.send(dict(id=identifier, method=method, params=params))
        deadline = time.monotonic() + timeout
        while True:
            message = self.receive(deadline, cancellable=cancellable)
            if message.get('id') == identifier and 'method' not in message:
                if 'error' in message:
                    raise RuntimeError(f'{method}: {message["error"]}')
                return message['result']

    # Keep recovering until the existing query deadline or an explicit stop.
    # Repeating the last delay bounds request traffic without limiting attempts.
    PROVIDER_RETRY_DELAYS = (1., 3., 10., 30.)

    def request_inputs(self, observation, feedback=None):
        prompts=observation.get('prompt_templates') or self.prompts
        if observation.get('public_state_file'):
            read_state_file(observation)
        images=observation['images'];context=None;included=False
        if prompt_version(prompts)==1:
            correction=render_prompt('validation_feedback',prompts=prompts,feedback=feedback) if feedback else ''
            text=render_prompt('request',prompts=prompts,observation_prompt=observation['prompt'],
                observation_id=observation['observation_id'],validation_feedback=correction)
        elif feedback:
            text=render_prompt('feedback',prompts=prompts,kind='decision',
                identifier=observation['observation_id'],error=feedback)
            images={}
        else:
            text=observation['prompt']
            context=read_episode_context(observation)
            if context is not None and self.context_sent!=context['sha256']:
                text=context['prompt']+'\n\n'+text
                included=True
        notice = self.subtasks.notice if not feedback and observation.get('input_kind') != 'review' else None
        if notice is not None:
            text+='\n子任务上下文状态：'+json.dumps(notice,ensure_ascii=False,separators=(',',':'))
            text+='\n以上状态仅说明子任务控制命令；以下决策以本次当前观测为准，勿重做已经结束的子任务。'
        publication=None
        if self.sandbox:
            from mobilerua.policies.b1k.sandbox import publish_observation, remap_prompt
            publication=publish_observation(self.sandbox,observation,images)
            text=remap_prompt(text,publication['paths'])
        inputs=[dict(type='text',text=text)]
        skill_items=[]
        if included and context.get('rua_skills') and getattr(self,'skills_sent',None)!=context['sha256']:
            from mobilerua.config.b1k.paths import local_path
            from mobilerua.transport.b1k.file_io import _refresh_parent
            for skill in context['rua_skills']:
                source=Path(local_path(skill['path']))
                _refresh_parent(source)
                raw=source.read_bytes()
                if hashlib.sha256(raw).hexdigest()!=skill['sha256']:
                    raise ValueError('RUA skill differs from the frozen episode: '+skill['name'])
                destination=self.workspace/'.agents/skills'/skill['name']/'SKILL.md'
                destination.parent.mkdir(parents=True,exist_ok=True)
                destination.write_bytes(raw)
                skill_items.append(dict(type='skill',name=skill['name'],
                    path=self.sandbox.model_path(destination) if self.sandbox else str(destination.resolve())))
            # Explicit native skill inputs load instructions without exposing a
            # shell or concatenating skill bodies into the controller prompt.
            inputs.extend(skill_items)
            roots=self.workspace/'.agents/skills'
            self.rpc('skills/extraRoots/set',dict(extraRoots=[self.sandbox.model_path(roots) if self.sandbox
                else str(roots.resolve())]),timeout=45)
            catalogue=self.rpc('skills/list',dict(cwds=[self.model_workspace],forceReload=True),timeout=45)
            available={(skill['name'],skill['path'] if self.sandbox else str(Path(skill['path']).resolve()))
                for group in catalogue.get('data',[])
                for skill in group.get('skills',[]) if skill.get('enabled',True)}
            if any((item['name'],item['path']) not in available for item in skill_items):
                raise RuntimeError('Codex did not register the frozen RUA skills')
            self.metadata['rua_skills']=skill_items
            self.persist()
        for role,path in images.items():
            if prompt_version(prompts)==1:
                inputs.append(dict(type='text',text=render_prompt('image_caption',prompts=prompts,role=role)))
            inputs.append(dict(type='localImage',path=publication['model_images'][role] if publication else path))
        return dict(inputs=inputs,images=images,subtask_notice=notice,
            model_images=publication['model_images'] if publication else images,
            model_public_state_file=publication['model_public_state_file'] if publication else observation.get('public_state_file'),
            tool_observation=publication['tool_observation'] if publication else observation,
            public_state_file=observation.get('public_state_file'),
            image_sha256={k:v for k,v in observation.get('image_sha256',{}).items() if k in images},
            episode_context_sha256=(observation.get('episode_context') or {}).get('sha256'),
            episode_context_included=included,rua_skills=skill_items)

    def decide(self, observation, *, timeout=DEFAULT_QUERY_LIMIT_SECONDS, feedback=None):
        deadline = time.monotonic() + timeout
        if self.thread_id is None:self._start_thread()
        # Provider recovery reuses this exact frozen request. Normal later turns
        # and format corrections do not resend the episode context.
        prepared=self.request_inputs(observation,feedback)
        attempt = 0
        while True:
            if self.stop.is_set():
                raise InterruptedError('Evaluation stopped')
            if time.monotonic() >= deadline:
                raise TimeoutError('Codex decision deadline exceeded')
            try:
                return self._decide_once(observation, deadline=deadline,
                    feedback=feedback, provider_attempt=attempt + 1,prepared=prepared)
            except OpaqueProviderFailure as error:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError('Codex decision deadline exceeded during provider recovery') from error
                delay = min(self.PROVIDER_RETRY_DELAYS[min(attempt, len(self.PROVIDER_RETRY_DELAYS) - 1)], remaining)
                append(self.folder / 'provider_retries.jsonl', dict(at=time.time(),
                    observation_id=observation['observation_id'],
                    review_id=observation.get('review_id'), thread_id=self.thread_id,
                    failed_attempt=attempt + 1, delay_seconds=delay,
                    remaining_seconds=remaining, error=str(error)))
                self.metadata.update(state='retrying_provider', provider_attempt=attempt + 2)
                self.persist()
                if self.stop.wait(min(delay, max(0., deadline - time.monotonic()))):
                    raise InterruptedError('Evaluation stopped during provider retry')
                if time.monotonic() >= deadline:
                    raise TimeoutError('Codex decision deadline exceeded during provider recovery') from error
                if attempt == 1:
                    try:
                        self._decide_once(observation, deadline=deadline,
                            provider_attempt=0, compact=True)
                    except OpaqueProviderFailure as compact_error:
                        # The compaction attempt is fully recorded as its own
                        # model turn. Further normal attempts remain explicit.
                        self.metadata['last_compaction_error'] = str(compact_error)
                        self.persist()
                attempt += 1

    def _decide_once(self, observation, *, deadline, feedback=None, provider_attempt=1, compact=False,prepared=None):
        self.observation = observation
        prompts=observation.get('prompt_templates') or getattr(self,'prompts',None) or load_prompts()
        if not compact:
            prepared=self.request_inputs(observation,feedback) if prepared is None else prepared
            inputs=prepared['inputs']
            self.observation=prepared.get('tool_observation',observation)
        else:inputs=[]
        call = dict(started_at=time.time(), started_monotonic=time.monotonic(),
            observation_id=observation['observation_id'], thread_id=self.thread_id, model=self.options['model'],
            kind='recovery_compaction' if compact else observation.get('input_kind','decision'),
            review_id=observation.get('review_id'),
            input_sha256=None if compact else observation.get('input_sha256'),
            prompt_templates_sha256=prompts['sha256'],
            request_text_sha256=None if compact else hashlib.sha256(inputs[0]['text'].encode()).hexdigest(),
            image_sha256={} if compact else prepared['image_sha256'],
            provider_attempt=provider_attempt)
        if not compact:
            self.request_sequence+=1
            path=self.folder/'requests'/f'{self.request_sequence:06d}.json'
            write_json(path,dict(prompt=inputs[0]['text'],images=prepared['images'],
                model_images=prepared.get('model_images',prepared['images']),
                model_public_state_file=prepared.get('model_public_state_file'),
                filesystem_sandbox=bool(self.sandbox),context_mode=self.context_mode,
                subtask_context=self.subtasks.enabled,subtask_notice=prepared.get('subtask_notice'),
                rua_skills=prepared.get('rua_skills',[]),
                public_state_file=prepared.get('public_state_file'),
                image_sha256=prepared['image_sha256'],observation_id=observation['observation_id'],
                review_id=observation.get('review_id'),kind=call['kind'],
                episode_context_sha256=prepared['episode_context_sha256'],
                episode_context_included=prepared['episode_context_included']))
            call.update(request_path=str(path.relative_to(self.folder)),
                public_state_file=prepared.get('public_state_file'),
                episode_context_sha256=prepared['episode_context_sha256'],
                episode_context_included=prepared['episode_context_included'],
                format_retry=bool(feedback or observation.get('review_feedback')))
        self.metadata.update(state='compacting_provider' if compact else 'deciding',
            observation_id=observation['observation_id'])
        self.persist()
        self.notifications = []
        accepted = False
        try:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError('Codex decision deadline exceeded')
            method = 'thread/compact/start' if compact else 'turn/start'
            params = (dict(threadId=self.thread_id) if compact else
                dict(threadId=self.thread_id, input=inputs, effort=self.options.get('effort', 'medium')))
            response = self.rpc(method, params, timeout=min(remaining, 45))
            if not compact:
                self.turn_id = response['turn']['id']
                call['turn_id'] = self.turn_id
                self.subtasks.record_turn(self.thread_id,self.turn_id)
                if prepared.get('subtask_notice') is not None:
                    self.subtasks.notice=None
                if prepared['episode_context_included']:
                    self.context_sent=prepared['episode_context_sha256']
                    self.skills_sent=prepared['episode_context_sha256']
            accepted = True
            while True:
                if compact and self.turn_id is None:
                    started = next((message for message in self.notifications if
                        message['method'] == 'turn/started'
                        and message['params'].get('threadId') == self.thread_id), None)
                    if started:
                        self.turn_id = started['params']['turn']['id']
                        call['turn_id'] = self.turn_id
                completed = next((message for message in self.notifications if
                    message['method'] == 'turn/completed' and message['params']['turn']['id'] == self.turn_id), None)
                if completed:
                    turn = completed['params']['turn']
                    call['status'] = turn['status']
                    if turn['status'] != 'completed':
                        error = turn.get('error')
                        failure = OpaqueProviderFailure if opaque_provider_failure(error) else RuntimeError
                        raise failure('Codex turn failed: ' + json.dumps(error))
                    if compact:
                        call['compaction_completed'] = any(message['method'] == 'item/completed'
                            and message['params'].get('item', {}).get('type') == 'contextCompaction'
                            for message in self.notifications)
                        return None
                    messages = [item['text'] for item in turn['items'] if item['type'] == 'agentMessage'
                        and item.get('phase') in (None, 'final_answer')]
                    if len(messages) != 1:
                        raise ValueError('Expected exactly one final primitive response')
                    call['response'] = messages[0].strip()
                    return call['response']
                self.receive(deadline)
        except BaseException as error:
            call.update(status='error', error=type(error).__name__ + ': ' + str(error))
            if self.turn_id:
                try:
                    self.rpc('turn/interrupt', dict(threadId=self.thread_id, turnId=self.turn_id),
                        timeout=5, cancellable=False)
                except (OSError, RuntimeError, TimeoutError):
                    pass
            raise
        finally:
            samples = {}
            for message in self.notifications:
                if message['method'] == 'thread/tokenUsage/updated' and message['params'].get('turnId') == call.get('turn_id'):
                    usage = message['params']['tokenUsage']
                    samples[usage['total']['totalTokens']] = usage['last']
            call.update(finished_at=time.time(), elapsed_seconds=time.monotonic() - call['started_monotonic'],
                model_response_count=len(samples), model_usage=list(samples.values()),
                codex_call_count=max(1, len(samples)) if accepted else 0,
                call_count_source='app_server_token_usage_events_plus_failed_turn_attempt',
                transport_attempt_count=None)
            append(self.folder / 'calls.jsonl', call)
            self.metadata.update(state='waiting_observation', last_turn_id=self.turn_id)
            self.persist()
            self.turn_id = None

    def review(self, observation, preview, *, timeout=DEFAULT_QUERY_LIMIT_SECONDS):
        from mobilerua.policies.b1k.review import review_observation, parse_review
        payload=review_observation(observation,preview)
        response=self.decide(payload,timeout=timeout)
        return parse_review(response,preview)

    def close(self):
        if self.closed:
            return
        self.closed = True
        if self.thread_id and self.process.poll() is None:
            try:
                if self.turn_id:
                    self.rpc('turn/interrupt', dict(threadId=self.thread_id, turnId=self.turn_id), timeout=5, cancellable=False)
                self.metadata['unsubscribe'] = self.rpc('thread/unsubscribe', dict(threadId=self.thread_id),
                    timeout=5, cancellable=False)
            except (OSError, RuntimeError, TimeoutError) as error:
                self.metadata['close_error'] = str(error)
        try:
            self.process.stdin.close()
            self.process.wait(timeout=10)
        except (OSError, subprocess.TimeoutExpired):
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=5)
        self.reader.join(timeout=2)
        self.process.stdout.close()
        self.stderr.close()
        if self.sandbox:
            self.sandbox.close()
            self.metadata['sandbox_removed']=not self.sandbox.root.exists()
        self.metadata.update(state='released', finished_at=time.time(), returncode=self.process.returncode,
            release_method=('private_thread_unsubscribed_and_sandbox_deleted' if self.subtasks.enabled
                else 'ephemeral_thread_unsubscribed_and_owned_app_server_exited'))
        self.persist()
