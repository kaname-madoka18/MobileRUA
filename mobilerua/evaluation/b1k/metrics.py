"""Collect native scores and independently audited model/primitive/time counts."""
from __future__ import annotations

import csv
from datetime import datetime
import json
from pathlib import Path
import time

from mobilerua.transport.b1k.files import write_json
from mobilerua.transport.b1k.events import read


def jsonl(path):
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def union_seconds(intervals):
    total = 0.
    end = None
    for start, finish in sorted(intervals):
        if finish < start:
            raise ValueError('Negative timing interval')
        total += max(0., finish - max(start, end if end is not None else start))
        end = max(finish, end if end is not None else finish)
    return total


def controller_wait(path, finished_at=None):
    rows = jsonl(path)
    intervals, opened = [], None
    for row in rows:
        if row['waiting_agent'] and opened is None:
            opened = row['at']
        elif not row['waiting_agent'] and opened is not None:
            intervals.append((opened, max(opened, row['at'])))
            opened = None
    if opened is not None and finished_at is not None:
        intervals.append((opened, max(opened, finished_at)))
    return union_seconds(intervals), opened is None or finished_at is not None


def collect(run):
    from mobilerua.runtime.b1k.runner import episode_path
    run = Path(run)
    manifest = read(run / 'manifest.json')
    rows = []
    all_calls = []
    for job in manifest.get('jobs', []):
        folder = run / 'jobs' / job['job_id']
        episode = episode_path(run, job)
        result = read(episode / 'result.json')
        native = result.get('official_result') or result.get('native_result') or {}
        state = read(folder / 'state.json')
        calls = jsonl(folder / 'agent/calls.jsonl')
        reviews = jsonl(folder / 'reviews.jsonl')
        all_calls.extend(calls)
        attempts = jsonl(folder / 'submission_attempts.jsonl')
        context_controls = [attempt for attempt in attempts if attempt.get('context_control')]
        context_events = jsonl(folder / 'agent/context_events.jsonl')
        requests = {p.stem for p in (episode / 'primitives/requests').glob('*.json')}
        primitive_results = jsonl(episode / 'primitives/primitive_results.jsonl')
        failures = [row for row in primitive_results if not row.get('result', {}).get('reached', False)]
        timing = result.get('official_timing') or read(episode / 'official_timing.json')
        finished = result.get('finished_at')
        finish_epoch = datetime.fromisoformat(finished).timestamp() if finished else None
        waiting, complete = controller_wait(episode / 'primitives/control_wait.jsonl', finish_epoch)
        intervals = [(call['started_at'], call['finished_at']) for call in calls]
        failure = result.get('failure') or {}
        closure = result.get('native_closure') or {}
        reason = (state.get('error') or timing.get('failure_reason') or failure.get('reason') or
            closure.get('reason') or result.get('error') or result.get('status') or state.get('state') or 'not_started')
        row = dict(job_id=job['job_id'], task=job['task']['name'], official_id=job['task']['official_id'],
            instance_index=job['instance_index'], rollout_index=job['rollout_index'], seed=job['seed'],
            purpose=manifest['purpose'], status=result.get('status', state.get('state', 'not_started')),
            native_success=native.get('success'), native_q_score=(native.get('q_score') or {}).get('final'),
            budget_valid=not bool(timing.get('expired') or timing.get('failure_reason')) if timing else None,
            simulation_steps=native.get('steps'), simulation_time_s=(native.get('time') or {}).get('simulator_time'),
            episode_wall_time_s=result.get('elapsed_seconds'),
            codex_wait_s=union_seconds(intervals), codex_call_count=sum(call['codex_call_count'] for call in calls),
            codex_turn_count=len(calls), model_response_count=sum(call['model_response_count'] for call in calls),
            review_count=len(reviews),review_approved_count=sum(row.get('approve') is True for row in reviews),
            review_rejected_count=sum(row.get('approve') is False for row in reviews),
            codex_transport_attempt_count=None, controller_wait_s=waiting, controller_wait_complete=complete,
            primitive_submission_count=len(requests), primitive_attempt_count=len(attempts)-len(context_controls),
            context_control_count=len(context_controls),
            context_revert_count=sum(item.get('primitive')=='end_subtask' and item.get('result',{}).get('ok') is True for item in context_events),
            context_control_time_s=sum(item.get('elapsed_seconds',0.) for item in context_events),
            validation_rejected_count=sum(not attempt['accepted'] for attempt in attempts),
            primitive_failed_count=len(failures), control_request_count=result.get('policy_action_count'),
            physical_action_steps=result.get('physical_action_steps'), termination_reason=reason,
            simulator_revision=manifest['simulator']['revision'], main_revision=manifest['main_revision'],
            agent_state=read(folder / 'agent/agent.json').get('state'),
            episode=str(episode), video_manifest=str(episode / 'video_manifest.json') if (episode / 'video_manifest.json').exists() else None)
        row['controller_backend'] = manifest.get('agent_backend', 'codex_app_server')
        if row['controller_backend'] == 'external':
            for field in ('codex_wait_s', 'codex_call_count', 'codex_turn_count', 'model_response_count'):
                row[field] = None  # The current session's model usage is not exposed by this runner.
        rows.append(row)
    report = dict(run_id=run.name, state=manifest.get('state'), purpose=manifest.get('purpose'),
        planned_rollouts=len(rows), terminal_rollouts=sum(row['status'] not in ('not_started', 'starting', 'running', 'initializing') for row in rows),
        full_catalog=manifest.get('full_catalog'),
        run_wall_time_s=max(0., manifest.get('finished_at', time.time()) - manifest.get('started_at', time.time())),
        codex_wait_union_s=(None if manifest.get('agent_backend') == 'external' else
            union_seconds([(call['started_at'], call['finished_at']) for call in all_calls])),
        call_count_source=('External session usage is unavailable' if manifest.get('agent_backend') == 'external'
            else 'Distinct App Server model usage events; accepted failed turns retain one attempt; internal HTTP retries are not exposed'),
        rows=rows)
    write_json(run / 'summary.json', report)
    if rows:
        with (run / 'summary.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    headings = [('任务', 'task'), ('实例', 'instance_index'), ('原生成功', 'native_success'), ('原生Q-score', 'native_q_score'),
        ('预算有效', 'budget_valid'), ('仿真步数', 'simulation_steps'), ('仿真时间(s)', 'simulation_time_s'),
        ('回合墙钟(s)', 'episode_wall_time_s'), ('等待Codex(s)', 'codex_wait_s'), ('Codex调用', 'codex_call_count'),
        ('原语提交', 'primitive_submission_count'), ('原语失败', 'primitive_failed_count'), ('终止原因', 'termination_reason')]
    def display(value):
        if value is None:
            return '—'
        if isinstance(value, float):
            return f'{value:.3f}'
        return str(value).replace('|', '\\|').replace('\n', ' ')
    lines = ['# B1K 评测结果', '',
        f'范围：{len(rows)} 个计划回合；用途：{manifest.get("purpose")}；全 100 项覆盖：{manifest.get("full_catalog")}。', '',
        '| ' + ' | '.join(name for name, _ in headings) + ' |',
        '| ' + ' | '.join('---' for _ in headings) + ' |']
    lines += ['| ' + ' | '.join(display(row[field]) for _, field in headings) + ' |' for row in rows]
    lines += ['', 'Q-score 和成功仅来自原生结果；缺失显示为 —。Codex 调用按模型用量事件计数，内部传输重试不可见，单列为空；external 当前会话用量不可见，显示为空。',
        '等待 Codex 为宿主请求到返回的墙钟区间；controller_wait 另列于 CSV/JSON。短测结果不能作为完整预算成绩。', '']
    (run / 'summary.md').write_text('\n'.join(lines))
    return report
