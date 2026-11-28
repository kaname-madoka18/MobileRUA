"""A bounded Codex App Server process and one fresh thread per rollout.

The coordinator owns waiting: no inference turn runs between observations.
Benchmark bindings explicitly supply the prompt and current-observation tools.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import queue
import shutil
import subprocess
import threading
import time

from mobilerua.transport.rab.files import write_json

def append(path, row):
    with Path(path).open('a') as stream:
        stream.write(json.dumps(row, ensure_ascii=False) + '\n')



class AppServerAgent:
    def __init__(self, folder, options, *, instructions, tools, tool_handler, stop=None):
        self.instructions, self.tools, self.tool_handler = instructions, tools, tool_handler
        self.allowed_tools = {(tool.get("namespace"), tool["name"]) for tool in tools}
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.workspace = self.folder / 'workspace'
        self.workspace.mkdir(exist_ok=True)
        self.stop = stop or threading.Event()
        binary = shutil.which(options.get('executable', 'codex'))
        if not binary:
            raise FileNotFoundError('Codex executable is unavailable')
        self.options = options
        self.thread_id = self.turn_id = None
        self.sequence = 0
        self.messages = queue.Queue()
        self.notifications = []
        self.observation = None
        self.closed = False
        self.metadata = dict(backend='codex_app_server', created_at=time.time(),
            state='starting', pid=None, model=options['model'], effort=options.get('effort','medium'), ephemeral=True)
        self.stderr = (self.folder / 'stderr.log').open('w')
        environment = os.environ.copy()
        for name in ('CODEX_THREAD_ID', 'CODEX_SESSION_ID'):
            environment.pop(name, None)
        self.process = subprocess.Popen([binary, 'app-server', '--listen', 'stdio://',
            '-c', 'mcp_servers={}'], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=self.stderr, text=True, bufsize=1, cwd=self.workspace, env=environment)
        self.metadata['pid'] = self.process.pid
        self.reader = threading.Thread(target=self._reader, name='codex-events', daemon=True)
        self.reader.start()
        try:
            self.rpc('initialize', dict(clientInfo=dict(name=options.get('client_name','mobilerua_eval'), title=options.get('client_title','MobileRUA evaluation'), version='1'),
                capabilities=dict(experimentalApi=True)), timeout=30)
            self.send(dict(method='initialized', params={}))
            response = self.rpc('thread/start', dict(model=options['model'], cwd=str(self.workspace),
                ephemeral=True, approvalPolicy='never', sandbox='read-only', environments=[],
                baseInstructions=self.instructions, dynamicTools=self.tools,
                config=dict(features=dict(shell_tool=False, multi_agent=False, plugins=False, apps=False,
                    view_image=False, code_mode_host=False, browser_use=False, computer_use=False, sleep_tool=False),
                    web_search='disabled', project_doc_max_bytes=0,
                    memories=dict(use_memories=True, generate_memories=False),
                    model_reasoning_effort=options.get('effort', 'medium'))), timeout=45)
            self.thread_id = response['thread']['id']
            if response['model'] != options['model']:
                raise RuntimeError('Codex changed the requested policy model')
            self.metadata.update(thread_id=self.thread_id, actual_model=response['model'],
                model_provider=response['modelProvider'], state='waiting_observation')
            self.persist()
        except BaseException:
            self.close()
            raise

    def persist(self):
        write_json(self.folder / 'agent.json', self.metadata)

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
                or (params.get('namespace'), params.get('tool')) not in self.allowed_tools
                or self.observation is None):
            self.send(dict(id=message['id'], error=dict(code=-32601, message='Only configured current-observation read-only tools are supported')))
            return
        began = time.monotonic()
        try:
            result = self.tool_handler(self.observation, params.get('namespace'), params.get('tool'), params['arguments'])
            success = True
        except (ValueError, KeyError, OSError, RuntimeError, TimeoutError) as error:
            result, success = dict(error=str(error)), False
        append(self.folder / 'public_tools.jsonl', dict(at=time.time(), call_id=params['callId'],
            tool=params.get('tool'), elapsed_s=time.monotonic()-began, success=success,
            observation_id=self.observation['observation_id'], arguments=params['arguments'], result=result))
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

    def decide(self, observation, *, timeout=600, feedback=None):
        self.observation = observation
        inputs = [dict(type='text', text=observation['prompt'] +
            '\n当前 observation_id：' + observation['observation_id'] +
            ('\n上一次返回未通过原语校验：' + feedback if feedback else ''))]
        for role, path in observation['images'].items():
            inputs.extend([dict(type='text', text='当前图像：' + role), dict(type='localImage', path=path)])
        call = dict(started_at=time.time(), started_monotonic=time.monotonic(),
            observation_id=observation['observation_id'], thread_id=self.thread_id, model=self.options['model'],
            input_sha256=observation.get('input_sha256'), image_sha256=observation.get('image_sha256'))
        self.metadata.update(state='deciding', observation_id=observation['observation_id'])
        self.persist()
        self.notifications = []
        accepted = False
        try:
            response = self.rpc('turn/start', dict(threadId=self.thread_id, input=inputs,
                effort=self.options.get('effort', 'medium')), timeout=min(timeout, 45))
            self.turn_id = response['turn']['id']
            call['turn_id'] = self.turn_id
            accepted = True
            deadline = call['started_monotonic'] + timeout
            while True:
                completed = next((message for message in self.notifications if
                    message['method'] == 'turn/completed' and message['params']['turn']['id'] == self.turn_id), None)
                if completed:
                    turn = completed['params']['turn']
                    call['status'] = turn['status']
                    if turn['status'] != 'completed':
                        raise RuntimeError('Codex turn failed: ' + json.dumps(turn.get('error')))
                    messages = [item['text'] for item in turn['items'] if item['type'] == 'agentMessage'
                        and item.get('phase') in (None, 'final_answer')]
                    if len(messages) != 1:
                        raise ValueError('Expected exactly one final primitive response')
                    call['response'] = messages[0].strip()
                    return call['response']
                # A model can stall after accepting a completed tool result.
                # Synchronous tool work has its own bound; start a fresh idle
                # interval after it returns, retaining the total turn deadline.
                idle=float(self.options.get('event_idle_timeout_s',timeout))
                if idle<=0:raise ValueError('Model event idle timeout must be positive')
                self.receive(min(deadline,time.monotonic()+idle))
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
        self.metadata.update(state='released', finished_at=time.time(), returncode=self.process.returncode,
            release_method='ephemeral_thread_unsubscribed_and_owned_app_server_exited')
        self.persist()
