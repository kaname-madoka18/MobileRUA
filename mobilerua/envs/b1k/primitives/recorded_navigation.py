"""Probe-only playback of frozen navigation actions at the native robot boundary."""
import hashlib
import json
from pathlib import Path
import numpy as np
from mobilerua.commands.b1k.r1_pro_tools import NAVIGATION_NAMES

NAMES = frozenset(NAVIGATION_NAMES)


class RecordedNavigation:
    def __init__(self, policy, job, manifest):
        self.policy, self.job = policy, job
        path = Path(manifest)
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != policy.config['primitive_replay_navigation_sha256']:
            raise ValueError('Recorded navigation manifest changed')
        value = json.loads(raw)
        file = path.parent/value['actions']
        if file.resolve().parent != path.parent.resolve():
            raise ValueError('Navigation action path escapes its fixture')
        if hashlib.sha256(file.read_bytes()).hexdigest() != value['actions_sha256']:
            raise ValueError('Recorded navigation action file changed')
        index = int(job['request_id'].rsplit('_', 1)[-1])
        entry = value['commands'][index]
        if entry.get('name') != job['name'] or entry['args'] != job['args']:
            raise ValueError('Recorded navigation belongs to another primitive')
        actions = np.load(file, allow_pickle=False)
        self.actions = actions[entry['first']:entry['last']]
        if hashlib.sha256(self.actions.tobytes()).hexdigest() != entry['sha256']:
            raise ValueError('Recorded navigation slice changed')
        self.entry, self.steps, self.done, self.action = entry, 0, False, None

    def advance(self):
        if self.steps < len(self.actions):
            self.action = self.actions[self.steps].copy()
            # Native navigation does not submit its command through the
            # RoboHarness controller. Its normal hold/proprio update already
            # owns this odometry. Committing the post-servo motor command here
            # would change the planner's frame while physics stays identical.
            self.steps += 1
            return None
        self.done = True
        self.policy.roboharness.adopt_targets()
        return self.outcome()

    def outcome(self):
        complete = self.steps == len(self.actions)
        return dict(ok=complete, reached=False,
            status='recorded_navigation_replayed' if complete else 'recorded_navigation_cancelled', steps_used=self.steps,
            navigation_goal_verified=False, reference_navigation_status=self.entry['reference_status'],
            recorded_action_range=[self.entry['first'], self.entry['last']],
            recorded_action_sha256=self.entry['sha256'])

    def cancel(self, reason):
        self.done = True


def begin(policy, job):
    path = policy.config.get('primitive_replay_navigation')
    if not path or job['name'] not in NAMES:
        return False
    if policy.config.get('purpose') != 'infrastructure_probe':
        raise ValueError('Recorded navigation is restricted to infrastructure probes')
    job.update(replay_navigation=True, roboharness=RecordedNavigation(policy, job, path))
    return True
