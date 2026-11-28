"""Periodically remove consumed preview images; keep active browser frames."""
from __future__ import annotations

import json
from pathlib import Path
import threading
import time


class FrameImageRetention:
    def __init__(self,human_root,*,max_age_seconds=3600.,interval=10.,lease_seconds=30.):
        self.root=Path(human_root)
        self.max_age,self.interval,self.lease_seconds=max_age_seconds,interval,lease_seconds
        self.lock=threading.Lock();self.leases={};self.deleted=0;self.error=None
        self.exhausted=set()
        self.stop=threading.Event()
        self.thread=threading.Thread(target=self._run,name='preview-image-cleanup',daemon=True)
        self.thread.start()

    def touch(self,client_id,frame_id):
        if (not isinstance(client_id,str) or not 1<=len(client_id)<=128 or
                not str(frame_id).isdecimal() or len(str(frame_id))>20):
            raise ValueError('Invalid preview lease')
        with self.lock:
            self.leases[client_id]=(str(frame_id),time.time())
            while len(self.leases)>32:self.leases.pop(next(iter(self.leases)))

    def prune(self,*,now=None,all_images=False):
        now=time.time() if now is None else now
        with self.lock:
            self.leases={key:value for key,value in self.leases.items() if now-value[1]<self.lease_seconds}
            protected={value[0] for value in self.leases.values()}
        try:protected.add(str(json.loads((self.root/'latest.json').read_text())['frame_id']))
        except (FileNotFoundError,KeyError,json.JSONDecodeError):pass
        deleted=0
        for folder in (self.root/'frames').glob('*'):
            if folder.name in self.exhausted:continue
            if not folder.name.isdecimal() or folder.is_symlink() or not folder.is_dir():continue
            if not all_images and folder.name in protected:continue
            remaining=False
            for path in folder.iterdir():
                if path.suffix not in ('.jpg','.jpeg','.png'):continue
                try:
                    if all_images or now-path.stat().st_mtime>self.max_age:
                        path.unlink();deleted+=1
                    else:remaining=True
                except FileNotFoundError:pass
            if not remaining and (folder/'input.json').exists():self.exhausted.add(folder.name)
        with self.lock:self.deleted+=deleted
        return deleted

    def stats(self):
        with self.lock:return dict(image_history=False,temporary_buffer_seconds=self.max_age,
            cleanup_interval_seconds=self.interval,deleted_images=self.deleted,
            active_viewers=len(self.leases),error=self.error)

    def _run(self):
        while not self.stop.is_set():
            try:self.prune();self.error=None
            except OSError as error:self.error=str(error)
            self.stop.wait(self.interval)

    def close(self):
        self.stop.set();self.thread.join(timeout=3.)


def remove_finished_episode_images(human_root):
    """A closed file-only episode has no remaining preview consumers."""
    deleted=0
    for folder in (Path(human_root)/'frames').glob('*'):
        if not folder.name.isdecimal() or folder.is_symlink() or not folder.is_dir():continue
        for path in folder.iterdir():
            if path.suffix.lower() not in ('.jpg','.jpeg','.png') or path.is_symlink():continue
            try:path.unlink();deleted+=1
            except FileNotFoundError:pass
    return deleted
