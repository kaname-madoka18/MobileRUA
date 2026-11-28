"""请求一致性门槛必须拒绝缺请求、文本和只读资产差异。"""
import importlib.util
import json
from pathlib import Path

import pytest


@pytest.fixture
def probe():
    path = Path(__file__).parents[2] / 'scripts/evaluation/b1k/prompt_replay.py'
    spec = importlib.util.spec_from_file_location('b1k_prompt_replay_probe', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def capture(probe, folder):
    folder.mkdir()
    probe.append(folder / 'rpc.jsonl', dict(case=0, message=dict(id=1, method='thread/start',
        params=dict(model='gpt-6.2-sol', baseInstructions='policy'))))
    probe.append(folder / 'rpc.jsonl', dict(case=0, message=dict(id=2, method='turn/start',
        params=dict(threadId='same-thread', input=[dict(type='text', text='真实观测 prompt')]))))
    probe.append(folder / 'rpc.jsonl', dict(case=0, message=dict(id=3, method='thread/unsubscribe',
        params=dict(threadId='same-thread'))))
    probe.append(folder / 'assets.jsonl', dict(case=0, ordinal=0,
        assets={'/workspace/input/public_state.json': 'a' * 64}, skills={}))
    probe.write(folder / 'manifest.json', dict(complete=True,
        cases=[dict(task='task001', calls=1, public_tool_calls=0)],
        rpc_sha256=probe.sha(folder / 'rpc.jsonl'),
        assets_sha256=probe.sha(folder / 'assets.jsonl')))
    return folder


def refresh(probe, folder, filename):
    manifest = probe.read(folder / 'manifest.json')
    manifest['rpc_sha256' if filename == 'rpc.jsonl' else 'assets_sha256'] = probe.sha(folder / filename)
    probe.write(folder / 'manifest.json', manifest)


def test_identical_actual_wire_bytes_and_public_files_pass(probe, tmp_path):
    a, b = capture(probe, tmp_path / 'a'), capture(probe, tmp_path / 'b')
    result = probe.compare(a, b)
    assert result['passed'] and result['calls'] == 1 and result['new_model_calls'] == 0
    assert result['normalization'] == 'none'


@pytest.mark.parametrize('filename', ['rpc.jsonl', 'assets.jsonl'])
def test_post_capture_change_breaks_recorded_hash(probe, tmp_path, filename):
    a, b = capture(probe, tmp_path / 'a'), capture(probe, tmp_path / 'b')
    with (b / filename).open('a') as stream:
        stream.write(' ')
    with pytest.raises(ValueError, match='hash'):
        probe.compare(a, b)


def test_one_character_prompt_change_is_not_normalized(probe, tmp_path):
    a, b = capture(probe, tmp_path / 'a'), capture(probe, tmp_path / 'b')
    rows = probe.lines(b / 'rpc.jsonl')
    rows[1]['message']['params']['input'][0]['text'] += ' '
    (b / 'rpc.jsonl').write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows))
    refresh(probe, b, 'rpc.jsonl')
    with pytest.raises(ValueError, match='rpc.jsonl'):
        probe.compare(a, b)


def test_same_model_path_with_different_state_bytes_is_rejected(probe, tmp_path):
    a, b = capture(probe, tmp_path / 'a'), capture(probe, tmp_path / 'b')
    row = probe.lines(b / 'assets.jsonl')[0]
    row['assets']['/workspace/input/public_state.json'] = 'b' * 64
    (b / 'assets.jsonl').write_text(json.dumps(row, ensure_ascii=False) + '\n')
    refresh(probe, b, 'assets.jsonl')
    with pytest.raises(ValueError, match='assets.jsonl'):
        probe.compare(a, b)


def test_identically_truncated_captures_cannot_pass(probe, tmp_path):
    a, b = capture(probe, tmp_path / 'a'), capture(probe, tmp_path / 'b')
    for folder in (a, b):
        manifest = probe.read(folder / 'manifest.json')
        manifest['cases'][0]['calls'] = 2
        probe.write(folder / 'manifest.json', manifest)
    with pytest.raises(ValueError, match='count'):
        probe.compare(a, b)


def test_incomplete_replay_cannot_start_online_gate(probe, tmp_path):
    a, b = capture(probe, tmp_path / 'a'), capture(probe, tmp_path / 'b')
    manifest = probe.read(a / 'manifest.json')
    manifest['complete'] = False
    probe.write(a / 'manifest.json', manifest)
    with pytest.raises(ValueError, match='Incomplete'):
        probe.compare(a, b)


def test_feedback_keeps_unicode_newlines_and_whitespace(probe):
    render = lambda error: '观测 obs-1 的错误：' + error + '\n结束'
    error = '  参数错误：左臂\n保留末尾空格  '
    assert probe.feedback_value({'format_retry': True}, render(error), render) == error


@pytest.mark.parametrize('text', ['另一观测的错误：reason\n结束', '观测 obs-1 的错误：\n结束'])
def test_changed_or_empty_feedback_cannot_pass(probe, text):
    render = lambda error: '观测 obs-1 的错误：' + error + '\n结束'
    with pytest.raises(ValueError):
        probe.feedback_value({'format_retry': True}, text, render)


def test_ordinary_request_does_not_invent_feedback(probe):
    def unexpected(error):
        raise AssertionError('Ordinary request must not render a correction')
    assert probe.feedback_value({'format_retry': False}, 'normal observation', unexpected) is None
