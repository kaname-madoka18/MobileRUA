#!/usr/bin/env python3
"""向离线 RPC 记录端重放真实请求；不启动 Codex、模型或仿真器。"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import importlib
import json
import os
from pathlib import Path
import queue
import shutil
import sys
import threading


MODULES = {
    'harness': {
        'agent': 'mobilerua.policies.b1k.codex',
        'sandbox': 'mobilerua.policies.b1k.filesystem_sandbox',
        'protocol': 'mobilerua.commands.b1k.protocol',
        'instructions': 'mobilerua.envs.b1k.tasks.instructions',
        'state': 'mobilerua.policies.b1k.state_file',
    },
    'omni': {
        'agent': 'src.benchmarks.b1k.evaluation.agent',
        'sandbox': 'src.agent.filesystem_sandbox',
        'protocol': 'src.benchmarks.b1k.agent.primitive_protocol',
        'instructions': 'src.benchmarks.b1k.tasks.instructions',
        'state': 'src.benchmarks.b1k.agent.state_file',
    },
}


def read(path):
    return json.loads(Path(path).read_text())


def lines(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def append(path, value):
    with Path(path).open('a') as stream:
        stream.write(json.dumps(value, ensure_ascii=False) + '\n')


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def feedback_value(call, archived_prompt, render_feedback):
    """以归档错误原文重建纠错请求；模板或身份不同就拒绝。"""
    if not call.get('format_retry'):
        return None
    marker = '__PROMPT_PARITY_ERROR_VALUE__'
    template = render_feedback(marker)
    if template.count(marker) != 1:
        raise ValueError('Feedback template needs exactly one error field')
    prefix, suffix = template.split(marker)
    if not archived_prompt.startswith(prefix) or (suffix and not archived_prompt.endswith(suffix)):
        raise ValueError('Archived feedback differs from the current template or observation identity')
    error = archived_prompt[len(prefix):len(archived_prompt) - len(suffix) if suffix else None]
    if not error:
        raise ValueError('An archived format retry must contain nonempty feedback')
    return error


def compare(left, right):
    """比较未归一化的实际出站 JSON 字节和模型可读资产摘要。"""
    left, right = Path(left), Path(right)
    a, b = read(left / 'manifest.json'), read(right / 'manifest.json')
    if not a['complete'] or not b['complete'] or a['cases'] != b['cases']:
        raise ValueError('Incomplete capture or different reference calls')
    if not a['cases']:
        raise ValueError('Empty request replay')
    for folder, manifest in ((left, a), (right, b)):
        for filename, key in (('rpc.jsonl', 'rpc_sha256'), ('assets.jsonl', 'assets_sha256')):
            if sha(folder / filename) != manifest[key]:
                raise ValueError('Capture hash changed: ' + filename)
        packets, assets = lines(folder / 'rpc.jsonl'), lines(folder / 'assets.jsonl')
        for index, case in enumerate(manifest['cases']):
            messages = [packet['message'] for packet in packets if packet['case'] == index]
            counts = {method: sum(message.get('method') == method for message in messages)
                for method in ('thread/start', 'turn/start', 'thread/unsubscribe', None)}
            if (counts['thread/start'] != 1 or counts['thread/unsubscribe'] != 1
                    or counts['turn/start'] != case['calls']
                    or counts[None] != case['public_tool_calls']
                    or sum(asset['case'] == index for asset in assets) != case['calls']):
                raise ValueError('Incomplete request or public-tool count')
    for name in ('rpc.jsonl', 'assets.jsonl'):
        if (left / name).read_bytes() != (right / name).read_bytes():
            raise ValueError('Model input differs: ' + name)
    return dict(passed=True, calls=sum(case['calls'] for case in a['cases']),
        public_tool_calls=sum(case['public_tool_calls'] for case in a['cases']),
        rpc_sha256=sha(left / 'rpc.jsonl'), assets_sha256=sha(left / 'assets.jsonl'),
        new_model_calls=0, normalization='none', cases=a['cases'])


def replay(repository, root, jobs, output, *, path_map='[]'):
    root, output = Path(root).resolve(strict=True), Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, str(root))
    mapping = json.dumps(json.loads(path_map))
    os.environ['HARNESS_PATH_MAP'] = mapping
    os.environ['MOBILERUA_PATH_MAP'] = mapping
    modules = {key: importlib.import_module(name) for key, name in MODULES[repository].items()}
    assert all(Path(module.__file__).resolve().is_relative_to(root) for module in modules.values())
    api, protocol, instructions, state = (modules[name] for name in
        ('agent', 'protocol', 'instructions', 'state'))
    cases = []
    empty_home = output / 'empty-codex-home'
    empty_home.mkdir()
    manifest = dict(complete=False, repository=repository, source_root=str(root),
        module_files={key: dict(path=str(Path(module.__file__).relative_to(root)),
            sha256=sha(module.__file__)) for key, module in modules.items()},
        cases=cases, new_model_calls=0, process_startup_bypassed=True)
    write(output / 'manifest.json', manifest)

    class Recorder(api.CodexAgent):
        # Only process startup is bypassed. rpc/receive, thread configuration,
        # request_inputs, decide and public-tool handling are the real methods.
        def send(self, value):
            append(output / 'rpc.jsonl', dict(case=self.case, message=value))
            method = value.get('method')
            if method is None:
                return
            if method == 'thread/start':
                result = dict(thread=dict(id='prompt-parity-thread'),
                    model=self.options['model'], modelProvider='offline-recorder')
            elif method == 'skills/extraRoots/set':
                result = {}
            elif method == 'skills/list':
                result = dict(data=[dict(skills=[dict(name=p.parent.name,
                    path=self.sandbox.model_path(p), enabled=True)
                    for p in sorted((self.workspace / '.agents/skills').glob('*/SKILL.md'))])])
            elif method == 'thread/unsubscribe':
                result = {}
            elif method == 'turn/start':
                result = dict(turn=dict(id='turn-' + str(self.request_sequence)))
            else:
                raise ValueError('Unexpected outbound RPC: ' + method)
            self.messages.put(dict(id=value['id'], result=result))
            if method == 'turn/start':
                for index, tool in enumerate(self.replayed_tools):
                    self.messages.put(dict(id=f'public-{self.request_sequence}-{index}',
                        method='item/tool/call', params=dict(threadId=self.thread_id,
                            namespace='b1k_public', tool=tool['tool'], callId=tool['call_id'],
                            arguments=tool['arguments'])))
                self.messages.put(dict(method='turn/completed', params=dict(turn=dict(
                    id=result['turn']['id'], status='completed',
                    items=[dict(type='agentMessage', phase='final_answer', text=self.saved_response)]))))

    for case_index, job in enumerate(jobs):
        job = Path(job).resolve(strict=True)
        source_calls = lines(job / 'agent/calls.jsonl')
        tool_path = job / 'agent/public_tools.jsonl'
        source_tools = lines(tool_path) if tool_path.exists() else []
        by_observation = defaultdict(list)
        for index, tool in enumerate(source_tools):
            by_observation[tool['observation_id']].append((index, tool))
        native = read(Path(read(job / 'state.json')['episode']) / 'result.json')
        task = (native.get('native_result') or native['official_result'])['task']
        folder = output / f'case{case_index}'
        folder.mkdir()
        sandbox = modules['sandbox'].FilesystemSandbox(shutil.which('dash'), codex_home=empty_home)
        agent = object.__new__(Recorder)
        agent.case, agent.folder, agent.sandbox = case_index, folder, sandbox
        agent.options = dict(model='gpt-6.2-sol', effort='medium', context_mode='episode',
            subtask_context=False, filesystem_sandbox=True)
        agent.context_mode, agent.workspace, agent.model_workspace = 'episode', sandbox.workspace, '/workspace'
        agent.prompts = api.load_prompts()
        agent.subtasks = api.SubtaskContext(folder, enabled=False)
        agent.stop, agent.messages = threading.Event(), queue.Queue()
        agent.thread_id = agent.turn_id = agent.context_sent = agent.skills_sent = None
        agent.sequence = agent.request_sequence = agent.thread_sequence = 0
        agent.notifications, agent.metadata = [], {}
        agent.observation, agent.closed = None, False
        used_tools = set()
        try:
            agent._start_thread()
            task_text = instructions.task_instructions(task)
            instructions.freeze_skills(task_text, folder / 'skills')
            context_path = folder / 'episode_context.json'
            for ordinal, call in enumerate(source_calls):
                if call['kind'] != 'decision' or call.get('status') != 'completed' or 'response' not in call:
                    raise ValueError('Capture requires completed decision turns, including format corrections')
                original = read(job / 'inputs' / call['observation_id'] / 'input.json')
                observation = dict(original)
                observation['prompt_templates'] = agent.prompts
                observation['public_state_file'] = state.write_state_file(folder / 'public_state.json',
                    observation['state'], session_id=observation['session_id'],
                    observation_id=observation['observation_id'])
                assert observation['public_state_file']['sha256'] == original['public_state_file']['sha256']
                observation['prompt'] = protocol.rollout_prompt(state=observation['state'],
                    session=observation['session_id'], images=observation['images'],
                    previous=observation.get('previous_action_and_result'), instructions=task_text,
                    prompts=agent.prompts, viewport=observation.get('viewport'),
                    state_file=observation['public_state_file'])
                context = protocol.episode_context(state=observation['state'],
                    session=observation['session_id'], instructions=task_text,
                    prompts=agent.prompts, skill_root=folder / 'skills')
                write(context_path, context)
                assert context['sha256'] == original['episode_context']['sha256']
                observation['episode_context'] = dict(path=str(context_path),
                    sha256=context['sha256'], session_id=context['session_id'])
                selected = [(i, t) for i, t in by_observation[call['observation_id']]
                    if call['started_at'] <= t['at'] <= call['finished_at']]
                used_tools.update(i for i, _ in selected)
                agent.replayed_tools = [t for _, t in selected]
                agent.saved_response = call['response']
                archived = read(job / 'agent' / call['request_path'])
                feedback = feedback_value(call, archived['prompt'], lambda error:
                    api.render_prompt('feedback', prompts=agent.prompts, kind='decision',
                        identifier=observation['observation_id'], error=error))
                response = agent.decide(observation, feedback=feedback)
                assert response == call['response'].strip()
                actual = read(folder / 'requests' / f'{agent.request_sequence:06d}.json')
                assert actual['prompt'] == archived['prompt'], ('archived prompt mismatch', task, ordinal)
                assert actual['episode_context_included'] == archived['episode_context_included']
                assets = {sandbox.model_path(p): sha(p)
                    for p in sorted((sandbox.workspace / 'input').iterdir())}
                skills = {sandbox.model_path(p): sha(p)
                    for p in sorted((sandbox.workspace / '.agents/skills').glob('*/SKILL.md'))}
                append(output / 'assets.jsonl', dict(case=case_index, ordinal=ordinal,
                    observation_id=observation['observation_id'], assets=assets, skills=skills))
            assert len(used_tools) == len(source_tools), 'Unassigned archived public tools'
            actual_tools = lines(folder / 'public_tools.jsonl') if source_tools else []
            assert len(actual_tools) == len(source_tools)
            for actual, expected in zip(actual_tools, source_tools):
                assert {k: v for k, v in actual.items() if k != 'at'} == {
                    k: v for k, v in expected.items() if k != 'at'}, 'Archived public-tool result differs'
            agent.rpc('thread/unsubscribe', dict(threadId=agent.thread_id))
            cases.append(dict(task=task, calls=len(source_calls), public_tool_calls=len(source_tools),
                source_calls_sha256=sha(job / 'agent/calls.jsonl')))
            print(repository, task, len(source_calls), 'requests verified', flush=True)
        finally:
            sandbox.close()
            assert not sandbox.root.exists()
    manifest['complete'] = True
    manifest.update(rpc_sha256=sha(output / 'rpc.jsonl'), assets_sha256=sha(output / 'assets.jsonl'))
    write(output / 'manifest.json', manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    capture = sub.add_parser('capture')
    capture.add_argument('--repository', choices=MODULES, required=True)
    capture.add_argument('--root', required=True, type=Path)
    capture.add_argument('--job', action='append', required=True, type=Path)
    capture.add_argument('--output', required=True, type=Path)
    capture.add_argument('--path-map', default=os.environ.get('HARNESS_PATH_MAP', '[]'),
        help='Deployment local/remote path pairs as JSON; no path rewriting of captured requests')
    pair = sub.add_parser('compare')
    pair.add_argument('--left', required=True, type=Path)
    pair.add_argument('--right', required=True, type=Path)
    pair.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    if args.command == 'capture':
        replay(args.repository, args.root, args.job, args.output, path_map=args.path_map)
    else:
        result = compare(args.left, args.right)
        if args.output.exists():
            raise FileExistsError(args.output)
        write(args.output, result)
        print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
