"""Bounded, ordered step telemetry with persistent background file handles."""
import json
from pathlib import Path
import queue
import threading
import time


class AsyncJsonl:
    def __init__(self,root,*,capacity=128,flush_seconds=.25):
        self.root=Path(root);self.flush_seconds=float(flush_seconds)
        self.queue=queue.Queue(maxsize=capacity);self.error=None;self.closed=False
        self.thread=threading.Thread(target=self._run,name='native-step-logs',daemon=True)
        self.thread.start()

    def _check(self):
        if self.error is not None:raise RuntimeError('Background step log writer failed') from self.error

    def _put(self,value):
        while True:
            self._check()
            try:self.queue.put(value,timeout=.05);return
            except queue.Full:
                if not self.thread.is_alive():
                    self._check();raise RuntimeError('Step log writer exited')

    def append(self,name,value):
        if self.closed:raise RuntimeError('Step log writer is closed')
        # Serialize before returning: later edits of a shared status dictionary
        # cannot change the record. Queue pressure blocks, never drops a line.
        self._put((name,json.dumps(value,ensure_ascii=False)+'\n'))

    def _run(self):
        files={};flushed=time.monotonic()
        try:
            while True:
                try:item=self.queue.get(timeout=self.flush_seconds)
                except queue.Empty:item=()
                if item is None:break
                if item:
                    name,line=item
                    if name not in files:files[name]=(self.root/name).open('a')
                    files[name].write(line)
                if time.monotonic()-flushed>=self.flush_seconds:
                    for stream in files.values():stream.flush()
                    flushed=time.monotonic()
        except BaseException as error:self.error=error
        finally:
            for stream in files.values():
                try:stream.close()
                except BaseException as error:
                    if self.error is None:self.error=error

    def close(self):
        if not self.closed:
            self.closed=True
            try:self._put(None)
            finally:self.thread.join(timeout=30.)
        self._check()
        if self.thread.is_alive():raise TimeoutError('Step log writer did not drain')
