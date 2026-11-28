"""Regression tests for B1K runner shutdown after infrastructure probe decision limit."""
from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import mobilerua.runtime.b1k.runner as runner_mod
from mobilerua.transport.b1k.events import EventLog
from mobilerua.transport.b1k.files import write_json


def test_drive_job_waits_for_finalization_without_reentering_snapshot(tmp_path, monkeypatch):
    run = tmp_path / 'run'
    job = {
        'job_id': 'job_0000',
        'task': {'id': 2, 'name': 'putting_away_Halloween_decorations'},
        'evaluation_path': 'jobs/job_0000/evaluation',
    }
    episode = runner_mod.episode_path(run, job)
    (episode / 'primitives/results').mkdir(parents=True, exist_ok=True)
    write_json(episode / 'run_config.json', {'human_session_id': 'sess-1'})
    write_json(episode / 'result.json', {'status': 'running'})
    write_json(episode / 'primitives/observation.json', {'ready': True, 'session_id': 'sess-1', 'step': 10})
    write_json(episode / 'primitives/control_wait.json', {'waiting_agent': True})

    snapshots = []
    finishes = []

    class FakeAgent:
        thread_id = None

        def decide(self, observation, *, timeout=None, feedback=None):
            return 'robo.wait(1)'

        def close(self):
            pass

    def fake_ready_boundary(ep):
        if not finishes:
            return {'token': 'tok-1', 'observation': {'step': 10, 'session_id': 'sess-1'}, 'previous': None}
        # Simulate the transient boundary at N+1 before worker finishes finalizing result.json.
        return {'token': 'tok-2', 'observation': {'step': 11, 'session_id': 'sess-1'}, 'previous': None}

    def fake_snapshot_boundary(ep, dest, boundary):
        snapshots.append(boundary['token'])
        if len(snapshots) > 1:
            raise RuntimeError('Observation changed while freezing policy input')
        return {
            'observation_id': boundary['token'],
            'session_id': 'sess-1',
            'step': boundary['observation']['step'],
        }

    def fake_submit(ep, observation, code, identifier, folder):
        write_json(ep / 'primitives/results' / (identifier + '.json'), {'status': 'completed'})
        return {'status': 'queued', 'request_id': identifier}

    def fake_request_finish(ep, reason):
        finishes.append(reason)

        def finish_later():
            time.sleep(0.15)
            write_json(
                ep / 'result.json',
                {'status': 'completed', 'official_result': {'success': False, 'q_score': {'final': 0.14}}},
            )

        threading.Thread(target=finish_later, daemon=True).start()

    monkeypatch.setattr(runner_mod, 'ExternalAgent', lambda folder, options, stop=None: FakeAgent())
    monkeypatch.setattr(runner_mod, 'ready_boundary', fake_ready_boundary)
    monkeypatch.setattr(runner_mod, 'snapshot_boundary', fake_snapshot_boundary)
    monkeypatch.setattr(runner_mod, 'submit', fake_submit)
    monkeypatch.setattr(runner_mod, 'request_finish', fake_request_finish)

    config = {
        'purpose': 'infrastructure_probe',
        'probe_max_decisions': 1,
        'startup_timeout_seconds': 5,
        'feedback_timeout_seconds': 5,
        'finalize_timeout_seconds': 5,
        'agent': {'backend': 'external'},
    }
    state = runner_mod.drive_job(
        run,
        job,
        config,
        EventLog(run),
        SimpleNamespace(poll=lambda: None),
        threading.Event(),
    )

    assert state['state'] == 'completed'
    assert state['native_status'] == 'completed'
    assert snapshots == ['tok-1']
    assert finishes == ['infrastructure_probe_decision_limit']
