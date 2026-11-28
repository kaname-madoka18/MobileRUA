"""Replay an observed wall-time deadline without replacing live motor actions."""
import hashlib
import json
import math
from pathlib import Path


class RecordedDeadline:
    def __init__(self, controller, event):
        self.controller, self.event = controller, event
        self.start_sequence = controller._official_adapter.current.sequence
        self.initialized = False
        self.triggered_at = None

    def __call__(self):
        # The first read establishes the same declared timeout interval. Only
        # this primitive's deadline checks use the replay clock; RPC, solver
        # watchdogs and the episode's real wall clock retain their own clocks.
        if not self.initialized:
            self.initialized = True
            return 0.
        applied = self.controller._official_adapter.current.sequence - self.start_sequence
        if applied < 0:
            raise ValueError('Recorded deadline observation clock moved backwards')
        if applied >= self.event['action_steps']:
            self.triggered_at = applied
            return self.event['timeout_s']
        return 0.

    def report(self):
        return dict(mode='recorded_wall_deadline_live_actions',
            source_receipt_sha256=self.event['source_receipt_sha256'],
            expected_action_steps=self.event['action_steps'],
            timeout_s=self.event['timeout_s'], triggered_at_action=self.triggered_at)


def for_job(policy, job):
    path = policy.config.get('primitive_replay_navigation')
    if not path or job['name'] != 'reset_body':
        return None
    if policy.config.get('purpose') != 'infrastructure_probe':
        raise ValueError('Recorded deadlines are restricted to infrastructure probes')
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != policy.config['primitive_replay_navigation_sha256']:
        raise ValueError('Recorded deadline manifest changed')
    index = int(job['request_id'].rsplit('_', 1)[-1])
    entry = json.loads(raw)['commands'][index]
    event = entry.get('wall_deadline')
    if event is None:
        return None
    if entry['name'] != job['name'] or entry['args'] != job['args']:
        raise ValueError('Recorded deadline belongs to another primitive')
    steps, timeout = event['action_steps'], event['timeout_s']
    if (type(steps) is not int or not 0 < steps <= 3600 or
            not isinstance(timeout, (int, float)) or isinstance(timeout, bool) or
            not math.isfinite(timeout) or timeout <= 0 or
            timeout != job['args'].get('timeout_s', 45.)):
        raise ValueError('Invalid recorded reset_body deadline')
    return RecordedDeadline(policy.roboharness, event)
