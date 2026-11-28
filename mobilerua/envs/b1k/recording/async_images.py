"""Publish immutable image bundles in a latest-only, bounded background worker."""
from dataclasses import dataclass, field
from collections import OrderedDict
from io import BytesIO
from pathlib import Path
import json
import threading
import time

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class Picture:
    path: Path
    pixels: np.ndarray

    @classmethod
    def freeze(cls, path, pixels):
        pixels = np.asarray(pixels, dtype=np.uint8)
        if pixels.flags.writeable or not pixels.flags.owndata or not pixels.flags.c_contiguous:
            pixels = np.array(pixels, copy=True, order='C')
            pixels.flags.writeable = False
        return cls(Path(path), pixels)


@dataclass(frozen=True)
class ImagePacket:
    step: int
    pictures: tuple
    records: tuple = ()
    commit: tuple | None = None
    created_at: float = field(default_factory=time.monotonic)


def json_record(path, value):
    # Serialize on the producer so later policy mutations cannot change a
    # queued frame's metadata. Disk operations belong to the worker.
    return Path(path), (json.dumps(value, ensure_ascii=False, indent=2)+'\n').encode()


def atomic_write(path, data):
    pending = path.with_suffix(path.suffix+'.pending')
    pending.write_bytes(data)
    pending.replace(path)


class ImageEncodingCache:
    """Share current role encodings; only paused decisions can join this lock."""
    def __init__(self):
        self._lock = threading.Lock()
        self._items = OrderedDict()

    def encode(self, picture):
        key = picture.path.name
        with self._lock:
            cached = self._items.get(key)
            if cached is not None and cached[0] is picture.pixels:
                self._items.move_to_end(key)
                return cached[1]
            kind = picture.path.suffix.lower()
            if kind == '.png':
                from mobilerua.perception.mapping.common.bev_images import encode_png
                data = encode_png(picture.pixels)
            elif kind in ('.jpg', '.jpeg'):
                buffer = BytesIO()
                Image.fromarray(picture.pixels).save(buffer, format='JPEG', quality=95)
                data = buffer.getvalue()
            else:
                raise ValueError('Unsupported preview image suffix: '+kind)
            self._items[key] = (picture.pixels, data)
            self._items.move_to_end(key)
            while len(self._items)>8:
                self._items.popitem(last=False)
            return data


def image_cache(policy):
    cache = getattr(policy, '_image_encoding_cache', None)
    if cache is None:
        policy._image_encoding_cache = cache = ImageEncodingCache()
    return cache


def write_packet(packet, cache):
    parents = {pic.path.parent for pic in packet.pictures}
    parents.update(path.parent for path, _ in packet.records)
    if packet.commit is not None:
        parents.add(packet.commit[0].parent)
    for parent in parents:
        parent.mkdir(parents=True, exist_ok=True)
    for picture in packet.pictures:
        data = cache.encode(picture)
        atomic_write(picture.path, data)
    for path, data in packet.records:
        atomic_write(path, data)
    # Readers only discover this bundle after every referenced image and its
    # archived metadata are complete. Older committed bundles remain valid.
    if packet.commit is not None:
        atomic_write(*packet.commit)


def input_pictures(policy, obs, folder):
    """Freeze the inputs now; no worker reads mutable policy/sensor state."""
    folder = Path(folder)
    references, pictures = [], []
    cameras = ('head',) if policy.config.get('human_in_loop', False) else ('head', 'left_wrist', 'right_wrist')
    for camera in cameras:
        path = folder/(camera+'.jpg')
        pictures.append(Picture.freeze(path, obs[camera+'_rgb']))
        references.append(dict(id='current_'+camera, path=str(path.relative_to(policy.directory))))
    for name, image in zip(('semantic_map', 'navigation_map'), policy._bev_images()):
        if image is None:
            continue
        path = folder/(name+'.png')
        pictures.append(Picture.freeze(path, image))
        references.append(dict(id='current_'+name, path=str(path.relative_to(policy.directory))))
    return references, tuple(pictures)


class LatestImageWriter:
    def __init__(self, *, cache=None):
        self._cv = threading.Condition()
        self._pending = None
        self._busy = False
        self._closed = False
        self._counts = dict(submitted=0, replaced=0, written=0, errors=0)
        self._last_error = None
        self._last_written_step = None
        self._last_write_seconds = self._max_write_seconds = 0.
        self._last_latency_seconds = self._max_latency_seconds = 0.
        self._cache = cache if cache is not None else ImageEncodingCache()
        self._thread = threading.Thread(target=self._run, name='preview-image-writer', daemon=True)
        self._thread.start()

    def offer(self, packet):
        with self._cv:
            if self._closed:
                return False
            self._counts['submitted'] += 1
            if self._pending is not None:
                self._counts['replaced'] += 1
            self._pending = packet
            self._cv.notify_all()
            return True

    @property
    def stats(self):
        with self._cv:
            return dict(self._counts, last_error=self._last_error,
                last_written_step=self._last_written_step, busy=self._busy,
                pending_step=None if self._pending is None else self._pending.step,
                last_write_seconds=self._last_write_seconds,max_write_seconds=self._max_write_seconds,
                last_latency_seconds=self._last_latency_seconds,max_latency_seconds=self._max_latency_seconds,
                closed=self._closed, thread_alive=self._thread.is_alive())

    def flush(self, timeout=2.):
        with self._cv:
            idle = self._cv.wait_for(lambda: not self._busy and self._pending is None, timeout=timeout)
            return idle and self._last_error is None

    def close(self, timeout=2.):
        with self._cv:
            self._closed = True
            self._cv.notify_all()
        self._thread.join(timeout=timeout)
        return not self._thread.is_alive() and self._last_error is None

    def _run(self):
        # Cache only the latest encoding for each fixed role; no frame history.
        cache = self._cache
        while True:
            with self._cv:
                self._cv.wait_for(lambda: self._pending is not None or self._closed)
                if self._pending is None:
                    return
                packet, self._pending = self._pending, None
                self._busy = True
            try:
                began = time.monotonic()
                write_packet(packet, cache)
                with self._cv:
                    self._counts['written'] += 1
                    self._last_written_step = packet.step
                    self._last_error = None
                    self._last_write_seconds = time.monotonic()-began
                    self._last_latency_seconds = time.monotonic()-packet.created_at
                    self._max_write_seconds = max(self._max_write_seconds,self._last_write_seconds)
                    self._max_latency_seconds = max(self._max_latency_seconds,self._last_latency_seconds)
            except Exception as error:
                with self._cv:
                    self._counts['errors'] += 1
                    self._last_error = f'{type(error).__name__}: {error}'
            finally:
                with self._cv:
                    self._busy = False
                    self._cv.notify_all()
