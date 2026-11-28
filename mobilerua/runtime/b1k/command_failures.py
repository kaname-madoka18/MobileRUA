"""Episode-local command/planning failure budget, independent of model transport."""
import ast

from mobilerua.policies.b1k.subtasks import CONTEXT_PRIMITIVES


DEFAULT_COMMAND_FAILURE_LIMIT = 10
COMMAND_FAILURE_STATUSES = frozenset(('rejected', 'command_rejected', 'invalid_action',
    'planning_failed', 'unreachable'))


class CommandFailureLimit(RuntimeError):
    """The agent exhausted its consecutive command/planning failure budget."""


def planning_failed(result):
    """Recognize existing planner feedback without treating tracking as planning."""
    if result.get('status') in COMMAND_FAILURE_STATUSES:
        return True
    if result.get('planning_failed') is True or result.get('failure_stage'):
        return True
    chunk = result.get('chunk_feedback') or {}
    if isinstance(chunk, dict) and (chunk.get('status') in ('blocked', 'planning_failed', 'unreachable')
            or chunk.get('failure_stage')):
        return True
    reason = result.get('reason')
    if isinstance(reason, dict):
        return planning_failed(reason)
    if not isinstance(reason, str):
        return False
    if any(marker in reason.lower() for marker in ('planning failed', 'mpc failed', 'mpc did not converge',
            'ik failed', 'trajectory optimization failed')):
        return True
    # Older controller feedback archived native dictionaries as their repr.
    if reason.startswith('{') and 'failure_stage' in reason:
        try:
            native = ast.literal_eval(reason)
        except (ValueError, SyntaxError):
            return False
        return isinstance(native, dict) and planning_failed(native)
    return False


class ConsecutiveCommandFailures:
    def __init__(self, limit=DEFAULT_COMMAND_FAILURE_LIMIT):
        if type(limit) is not int or limit < 1:
            raise ValueError('agent.max_consecutive_command_failures must be a positive integer')
        self.limit = limit
        self.count = 0
        self.seen = set()

    @property
    def exhausted(self):
        return self.count >= self.limit

    def failure(self, identifier, *, source, reason):
        if identifier in self.seen:
            return None
        self.seen.add(identifier)
        self.count += 1
        return dict(event='command_failure', identifier=identifier, source=source,
            reason=reason, consecutive_failures=self.count, limit=self.limit)

    def observe(self, previous):
        """Each terminal primitive counts once, even across context-only turns."""
        if not previous or not previous.get('request_id'):
            return None
        identifier = 'primitive:' + previous['request_id']
        if identifier in self.seen:
            return None
        result = previous.get('result') or {}
        if (previous.get('name') in CONTEXT_PRIMITIVES or
                result.get('status') in ('review_rejected', 'subtask_started', 'subtask_reverted')):
            self.seen.add(identifier)
            return None
        if result.get('ok', result.get('reached', False)) is True:
            self.seen.add(identifier)
            prior = self.count
            self.count = 0
            if prior == 0:return None
            return dict(event='command_failure_reset', identifier=identifier,
                prior_consecutive_failures=prior, consecutive_failures=0, limit=self.limit)
        if planning_failed(result):
            return self.failure(identifier, source='primitive_feedback', reason=result.get('reason', result.get('status')))
        self.seen.add(identifier)
        return None
