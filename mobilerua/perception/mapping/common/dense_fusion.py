"""Latest RGB-D work with sticky, epoch-scoped pose corrections."""
from __future__ import annotations

import threading
import time


class AsyncDenseFusion:
    """One map owner invokes ``apply_fn``; producers never wait for fusion.

    ``completed['correction_batches']`` carries registered historical corrections
    grouped by map_epoch, including old epochs. The callback must route each batch
    to that epoch's retained map, never blindly apply it to the current map.
    Unregistered corrections are excluded. Metadata deltas contain only the
    current registered epoch, for consumers that also use the original field.

    close() discards unstarted work and returns whether the owner has exited.
    Python cannot cancel an arbitrary active callback: its map must belong only
    to this instance/run, and must not be reused until close returns True.
    """

    def __init__(self, apply_fn, *, max_pending_corrections=65536):
        self.apply_fn = apply_fn
        self.max_pending_corrections = int(max_pending_corrections)
        if self.max_pending_corrections < 1:
            raise ValueError('max_pending_corrections must be positive')
        self._condition = threading.Condition()
        self._pending = self._completed = None
        self._corrections = {}
        self._closed = False
        self._minimum_epoch = 0
        self.last_error = None
        self.stats = dict(submitted=0, replaced=0, applied=0, errors=0,
                          busy=False, last_duration=0.)
        self.thread = threading.Thread(target=self._run, name='dense-fusion', daemon=True)
        self.thread.start()

    @staticmethod
    def _batches(completed):
        metadata = completed.get('result', {}).get('metadata', {})
        batches = list(completed.get('correction_batches', []))
        batches.append(dict(map_epoch=metadata.get('map_epoch', 0),
            map_registered=metadata.get('map_registered', False),
            map_id=metadata.get('map_id'),
            anchor_reference_capture_step=metadata.get('anchor_reference_capture_step'),
            capture_pose_updates=metadata.get('capture_pose_updates', [])))
        return batches

    def offer(self, completed):
        """Accept latest RGB-D and retain deltas; False means already closed.

        The finite correction cap fails loudly instead of silently discarding
        acknowledged corrections if a consumer stalls indefinitely.
        """
        additions = {}
        for batch in self._batches(completed):
            if not batch.get('map_registered', False):
                continue
            epoch = batch['map_epoch']
            for update in batch.get('capture_pose_updates', []):
                additions[(epoch, batch.get('map_id'), batch.get('anchor_reference_capture_step'), update['capture_step'])] = dict(update)
        with self._condition:
            if self._closed:
                return False
            epoch = int(completed.get('result', {}).get('metadata', {}).get('map_epoch', 0))
            if epoch < self._minimum_epoch:
                return False
            if len(self._corrections.keys() | additions.keys()) > self.max_pending_corrections:
                error = OverflowError('dense fusion pending correction capacity exceeded')
                self.last_error = str(error)
                self.stats['errors'] += 1
                raise error
            self._corrections.update({key:value for key,value in additions.items()
                                      if int(key[0]) >= self._minimum_epoch})
            self.stats['submitted'] += 1
            self.stats['replaced'] += self._pending is not None
            self._pending = dict(completed)
            self._condition.notify()
        return True

    def advance_epoch(self, epoch):
        """Discard unadopted old-frame work without blocking an active owner."""
        with self._condition:
            epoch = int(epoch)
            if epoch <= self._minimum_epoch:
                return
            self._minimum_epoch = epoch
            self._pending = self._completed = None
            self._corrections.clear()
            self.last_error = None
            self._condition.notify_all()

    def take(self):
        with self._condition:
            result, self._completed = self._completed, None
            return result

    def _run(self):
        while True:
            with self._condition:
                self._condition.wait_for(lambda: self._closed or self._pending is not None)
                if self._closed:
                    return
                completed, self._pending = self._pending, None
                corrections, self._corrections = self._corrections, {}
                self.stats['busy'] = True
            batches = {}
            for (epoch, map_id, anchor, _), update in corrections.items():
                batches.setdefault((epoch,map_id,anchor), []).append(update)
            completed['correction_batches'] = [dict(map_epoch=context[0], map_registered=True,
                **({} if context[1:] == (None,None) else dict(map_id=context[1],
                    anchor_reference_capture_step=context[2])),
                capture_pose_updates=updates) for context, updates in batches.items()]
            completed['result'] = dict(completed.get('result', {}))
            metadata = dict(completed['result'].get('metadata', {}))
            current = {}
            if metadata.get('map_registered', False):
                for (epoch, _, _), updates in batches.items():
                    if epoch == metadata.get('map_epoch', 0):
                        current.update((item['capture_step'], item) for item in updates)
            current = list(current.values())
            metadata.update(capture_pose_updates=current, capture_pose_updates_count=len(current))
            completed['result']['metadata'] = metadata
            started = time.monotonic()
            try:
                result = self.apply_fn(completed)
            except Exception as error:
                with self._condition:
                    if int(metadata.get('map_epoch', 0)) >= self._minimum_epoch:
                        self.last_error = f'{type(error).__name__}: {error}'
                    self.stats['errors'] += 1
                    # A partial callback cannot be retried safely. Keep failure
                    # sticky so navigation stops even if another apply succeeds.
            else:
                with self._condition:
                    self.stats['applied'] += 1
                    if (not self._closed and int(metadata.get('map_epoch', 0)) >= self._minimum_epoch):
                        self._completed = result
            finally:
                with self._condition:
                    self.stats['busy'] = False
                    self.stats['last_duration'] = time.monotonic() - started
                    self._condition.notify_all()

    def close(self, timeout=.2):
        with self._condition:
            self._closed = True
            self._pending = self._completed = None
            self._corrections.clear()
            self._condition.notify_all()
        if threading.current_thread() is not self.thread:
            self.thread.join(timeout=max(0., timeout))
        return not self.thread.is_alive()
