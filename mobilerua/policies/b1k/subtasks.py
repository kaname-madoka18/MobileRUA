"""Rollout-only context controls; never dispatch robot or simulator commands."""
import json
import time
from pathlib import Path

from mobilerua.transport.b1k.files import write_json
from mobilerua.commands.b1k.robot import BehaviorRobot

CONTEXT_PRIMITIVES = frozenset(('begin_subtask', 'end_subtask'))


class RolloutRobot(BehaviorRobot):
    """Signatures for literal controller responses, including context controls."""

    def begin_subtask(self, name):
        if not isinstance(name, str) or not name.strip():
            raise ValueError('Subtask name must be a nonempty string')
        return self._motion('begin_subtask', label=name.strip())

    def end_subtask(self, summary=''):
        if not isinstance(summary, str):
            raise ValueError('Subtask summary must be a string')
        return self._motion('end_subtask', summary=summary.strip())


class SubtaskContext:
    """One checkpoint on a private persistent paginated Codex thread."""

    def __init__(self, folder, *, enabled=False):
        self.folder = Path(folder)
        self.enabled = enabled
        self.checkpoint = None
        self.last_turn_id = None
        self.notice = None

    def record_turn(self, thread_id, turn_id):
        self.last_turn_id = turn_id
        if self.checkpoint is not None:
            if self.checkpoint['thread_id'] != thread_id:
                raise RuntimeError('Subtask checkpoint belongs to another thread')
            self.checkpoint.setdefault('before_turn_id', turn_id)

    def handle(self, name, args, *, thread_id, rpc, request_id):
        if name not in CONTEXT_PRIMITIVES:
            raise ValueError('Not a subtask context control')
        began = time.monotonic()
        record = dict(at=time.time(), request_id=request_id, primitive=name,
            thread_id=thread_id, args=args, steps_used=0)
        result = dict(ok=False, reached=False, status='context_unavailable', steps_used=0)
        try:
            if not self.enabled:
                result['reason'] = 'Subtask context rollback is disabled for this rollout'
            elif name == 'begin_subtask':
                if self.checkpoint is not None:
                    result.update(status='subtask_active', reason='Finish the current subtask before starting another')
                elif not self.last_turn_id:
                    result['reason'] = 'A completed decision turn is required'
                else:
                    self.checkpoint = dict(label=args['label'], thread_id=thread_id,
                        anchor_turn_id=self.last_turn_id, request_id=request_id)
                    result.update(ok=True, reached=True, status='subtask_started', subtask=args['label'])
            elif self.checkpoint is None:
                result.update(status='no_active_subtask', reason='No subtask checkpoint exists')
            else:
                checkpoint = dict(self.checkpoint)
                record['checkpoint'] = checkpoint
                if checkpoint['thread_id'] != thread_id or not checkpoint.get('before_turn_id'):
                    raise ValueError('The subtask checkpoint has no subsequent turn to revert')
                response = rpc('thread/revert', dict(threadId=thread_id,
                    beforeTurnId=checkpoint['before_turn_id']), timeout=45)
                if response['thread']['id'] != thread_id:
                    raise RuntimeError('Codex reverted a different thread')
                record['revert_response'] = response
                self.last_turn_id = checkpoint['anchor_turn_id']
                self.checkpoint = None
                result.update(ok=True, reached=True, status='subtask_reverted',
                    subtask=checkpoint['label'], summary=args['summary'])
        except (OSError, ValueError, KeyError, RuntimeError, TimeoutError) as error:
            result.update(status='context_error', reason=type(error).__name__ + ': ' + str(error))
        record.update(result=result, elapsed_seconds=time.monotonic()-began)
        with (self.folder/'context_events.jsonl').open('a') as stream:
            stream.write(json.dumps(record, ensure_ascii=False)+'\n')
        # Keep just a compact transition outside the reverted segment. A failed
        # context control must not gate subsequent physical or context actions.
        self.notice = {k:result[k] for k in ('status','ok','reached','subtask','summary') if k in result}
        write_json(self.folder/'subtask_context.json', dict(enabled=self.enabled,
            checkpoint=self.checkpoint, last_result=result))
        return result
