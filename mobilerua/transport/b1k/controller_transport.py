"""One background owner for controller IPC, with a bounded latest request slot.

Reset must finish before constructing this transport. ``submit`` transfers
ownership of its request packet: callers must not mutate it afterwards (the
Bridge already copies sensor arrays). No serialization or pipe I/O runs there.

Before synchronous finalize, call ``close(timeout)`` and require True. False
means an active exchange still owns the pipes; the Bridge must not use them
until that thread exits. This module never kills or closes the supplied process.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import os
import pickle
import select
import struct
import threading
import time
import traceback


@dataclass(frozen=True)
class _Pending:
    sequence: int
    request: object
    simulation_step: object
    submitted_at: float
    submitted_unix: float


def _timeout(value):
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise ValueError('A finite nonnegative timeout is required')
    return value


class AsyncControllerTransport:
    def __init__(self, process=None, request_fn=None, *, exchange=None,
                 request_timeout=660., max_response_bytes=128 * 1024 * 1024):
        if request_fn is not None and exchange is not None:
            raise ValueError('Specify request_fn or exchange, not both')
        function = request_fn if request_fn is not None else exchange
        if function is not None and not callable(function):
            raise TypeError('Controller exchange must be callable')
        if function is None and process is None:
            raise ValueError('A process or exchange function is required')
        self.process = process
        self.request_timeout = _timeout(request_timeout)
        if self.request_timeout == 0:
            raise ValueError('Request timeout must be positive')
        self.max_response_bytes = int(max_response_bytes)
        if self.max_response_bytes <= 0:
            raise ValueError('Maximum response size must be positive')
        self._exchange = function or self._pickle_exchange
        self._condition = threading.Condition()
        self._pending = self._active = self._result = None
        self._accepting = True
        self._closing = False
        self._last_error = None
        self._counts = dict(submitted=0, completed=0, superseded=0,
            results_superseded=0, stale_results=0, taken=0, errors=0,
            rejected=0, pending_cancelled=0)
        self._thread = threading.Thread(target=self._run, name='controller-ipc', daemon=True)
        self._thread.start()

    def submit(self, request, *, simulation_step=None):
        """Replace only the pending request; never wait for an active exchange."""
        if simulation_step is None and isinstance(request, dict):
            simulation_step = request.get('simulation_step', request.get('step'))
        with self._condition:
            if not self._accepting:
                self._counts['rejected'] += 1
                return False
            self._counts['submitted'] += 1
            if self._pending is not None:
                self._counts['superseded'] += 1
            self._pending = _Pending(self._counts['submitted'], request, simulation_step,
                time.monotonic(), time.time())
            self._condition.notify_all()
        return True

    def take(self, *, min_simulation_step=None, max_age_seconds=None):
        """Consume the latest completion once, optionally rejecting stale actions.

        Timestamp fields ending in ``_at`` use monotonic seconds; ``_unix``
        fields use the wall clock. Age is measured from source submission.
        Errors are always delivered, even when the corresponding action is old.
        """
        if max_age_seconds is not None:
            max_age_seconds = _timeout(max_age_seconds)
        with self._condition:
            result, self._result = self._result, None
            if result is None:
                return None
            stale = (min_simulation_step is not None and result['simulation_step'] is not None
                and result['simulation_step'] < min_simulation_step)
            stale = stale or (max_age_seconds is not None
                and time.monotonic() - result['submitted_at'] > max_age_seconds)
            if stale and result['error'] is None:
                self._counts['stale_results'] += 1
                return None
            self._counts['taken'] += 1
            return result

    def poll(self, **kwargs):
        """Alias for the nonblocking, consuming ``take`` operation."""
        return self.take(**kwargs)

    @property
    def last_error(self):
        with self._condition:
            return None if self._last_error is None else dict(self._last_error)

    @property
    def stats(self):
        with self._condition:
            return {**self._counts, 'accepting': self._accepting, 'closing': self._closing,
                'active': self._active is not None, 'pending': self._pending is not None,
                'result_ready': self._result is not None, 'thread_alive': self._thread.is_alive(),
                'active_simulation_step': None if self._active is None else self._active.simulation_step,
                'pending_simulation_step': None if self._pending is None else self._pending.simulation_step,
                'failed': self._last_error is not None}

    def stop_accepting(self, *, drop_pending=True):
        with self._condition:
            self._accepting = False
            if drop_pending and self._pending is not None:
                self._pending = None
                self._counts['pending_cancelled'] += 1
            self._condition.notify_all()

    def flush(self, timeout=5.):
        """Wait boundedly for active and pending work; this does not stop submits."""
        deadline = time.monotonic() + _timeout(timeout)
        with self._condition:
            while self._active is not None or self._pending is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._condition.wait(remaining)
            return True

    def close(self, timeout=5.):
        """Reject new requests, cancel pending work and boundedly join the owner.

        The active request is not interrupted. A blocked injected function may
        outlive this timeout as a daemon; process lifecycle belongs to Bridge.
        A True return guarantees the background owner can no longer use pipes.
        ``last_error`` remains available for checking protocol health separately.
        """
        timeout = _timeout(timeout)
        with self._condition:
            self._accepting = False
            self._closing = True
            if self._pending is not None:
                self._pending = None
                self._counts['pending_cancelled'] += 1
            self._condition.notify_all()
        if threading.current_thread() is self._thread:
            return False
        self._thread.join(timeout)
        return not self._thread.is_alive()

    def _run(self):
        while True:
            with self._condition:
                while self._pending is None and not self._closing:
                    self._condition.wait()
                if self._closing:
                    return
                packet, self._pending = self._pending, None
                self._active = packet
            started_at = time.monotonic()
            response = error = None
            try:
                response = self._exchange(packet.request)
            except BaseException as exc:
                error = {'type': type(exc).__name__, 'message': str(exc),
                    'traceback': ''.join(traceback.format_exception(type(exc), exc, exc.__traceback__))}
            completed_at = time.monotonic()
            result = {'response': response, 'error': error, 'sequence': packet.sequence,
                'simulation_step': packet.simulation_step, 'submitted_at': packet.submitted_at,
                'submitted_unix': packet.submitted_unix, 'started_at': started_at,
                'completed_at': completed_at, 'completed_unix': time.time(),
                'latency_seconds': completed_at - packet.submitted_at,
                'exchange_seconds': completed_at - started_at}
            with self._condition:
                self._active = None
                self._counts['completed'] += 1
                if self._result is not None:
                    self._counts['results_superseded'] += 1
                self._result = result
                if error is not None:
                    self._last_error = {**error, 'simulation_step': packet.simulation_step,
                        'sequence': packet.sequence, 'completed_at': completed_at}
                    self._counts['errors'] += 1
                    self._accepting = False
                    self._closing = True
                    if self._pending is not None:
                        self._pending = None
                        self._counts['pending_cancelled'] += 1
                self._condition.notify_all()

    def _wait_pipe(self, stream, *, reading, deadline):
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError('Controller pickle exchange timed out')
            ready = select.select([stream] if reading else [], [] if reading else [stream], [], min(.1, remaining))
            if ready[0 if reading else 1]:
                return
            if self.process.poll() is not None:
                raise EOFError('Controller process exited during pickle exchange')

    def _pickle_exchange(self, request):
        """The existing network-order uint64 length + pickle(protocol=5) wire."""
        data = pickle.dumps(request, protocol=5)
        payload = memoryview(struct.pack('!Q', len(data)) + data)
        deadline = time.monotonic() + self.request_timeout
        while payload:
            self._wait_pipe(self.process.stdin, reading=False, deadline=deadline)
            # PIPE_BUF-sized writes after select keep pipe backpressure bounded.
            written = os.write(self.process.stdin.fileno(), payload[:4096])
            if not written:
                raise EOFError('Controller command pipe closed')
            payload = payload[written:]
        def read_exact(size):
            chunks = bytearray()
            while len(chunks) < size:
                self._wait_pipe(self.process.stdout, reading=True, deadline=deadline)
                data = os.read(self.process.stdout.fileno(), min(size - len(chunks), 65536))
                if not data:
                    raise EOFError('Controller returned an incomplete pickle packet')
                chunks.extend(data)
            return chunks
        size = struct.unpack('!Q', read_exact(8))[0]
        if size > self.max_response_bytes:
            raise ValueError('Controller pickle response exceeds configured size limit')
        return pickle.loads(read_exact(size))
