"""Bounded, lossless background encoding of native simulation frames."""
import queue
import threading

import numpy as np


class AsyncVideo:
    def __init__(self,factory,*args,capacity=8,**kwargs):
        self.queue=queue.Queue(maxsize=capacity)
        self.frames=0;self.error=None;self.closed=False
        self._factory,self._args,self._kwargs=factory,args,kwargs
        self.thread=threading.Thread(target=self._run,name='rollout-video',daemon=True)
        self.thread.start()

    def _check(self):
        if self.error is not None:raise RuntimeError('Background video encoder failed') from self.error

    def _put(self,value):
        while True:
            self._check()
            try:self.queue.put(value,timeout=.05);return
            except queue.Full:
                if not self.thread.is_alive():
                    self._check();raise RuntimeError('Background video encoder exited')

    def write(self,image):
        if self.closed:raise RuntimeError('Video encoder is closed')
        # Native buffers may be reused by the next render. Own this frame until
        # encoding finishes; bounded backpressure never drops/duplicates frames.
        self._put(np.array(image,dtype=np.uint8,order='C',copy=True))
        self.frames+=1

    def write_frozen(self,image):
        """Retain an owned read-only snapshot without another full image copy."""
        if self.closed:raise RuntimeError('Video encoder is closed')
        if image.dtype!=np.uint8 or image.flags.writeable or not image.flags.c_contiguous:
            raise ValueError('Frozen video frames must be contiguous read-only uint8 snapshots')
        self._put(image);self.frames+=1

    def _run(self):
        video=None
        try:
            video=self._factory(*self._args,**self._kwargs)
            while True:
                frame=self.queue.get()
                if frame is None:break
                video.write(frame)
        except BaseException as error:self.error=error
        finally:
            if video is not None:
                try:video.close()
                except BaseException as error:
                    if self.error is None:self.error=error

    def close(self):
        if not self.closed:
            self.closed=True
            try:self._put(None)
            finally:self.thread.join(timeout=30.)
        self._check()
        if self.thread.is_alive():raise TimeoutError('Background video encoder did not drain')
