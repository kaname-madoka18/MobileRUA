"""Episode-local NAS broker client; no network or simulation dependencies."""
from __future__ import annotations
import json
import math
import os
from pathlib import Path
import tempfile
import time


def _atomic_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix='.'+path.name+'.', suffix='.pending', dir=path.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        if os.path.exists(name): os.unlink(name)


class PerceptionFileClient:
    def __init__(self, directory, timeout=90):
        from mobilerua.transport.b1k.result_transport import ReplyReader
        self.directory = Path(directory).resolve()
        self.reader = ReplyReader(self.directory)
        self.timeout = float(timeout)
        if not math.isfinite(self.timeout) or self.timeout < 0:
            raise ValueError('timeout must be a finite nonnegative duration')

    def _inside(self, path):
        path = Path(path)
        resolved = (path if path.is_absolute() else self.directory/path).resolve()
        try:
            resolved.relative_to(self.directory)
        except ValueError:
            raise ValueError('Perception file must belong to the same episode') from None
        return resolved

    def detect(self, image, categories, record_dir):
        image = self._inside(image)
        if not image.is_file():
            raise ValueError('Perception image must be an existing episode file')
        record_dir = self._inside(record_dir)
        if record_dir == self.directory:
            raise ValueError('A named per-request record directory is required')
        if isinstance(categories, (str, bytes)):
            raise ValueError('categories must be a sequence of labels')
        labels = list(dict.fromkeys(str(x).strip() for x in categories if str(x).strip()))
        if not labels:
            raise ValueError('At least one detector category is required')
        key = record_dir.name
        folder = self._inside(self.directory/'requests/perception_floor')
        request = folder/(key+'.request.json')
        response = folder/(key+'.response.json')
        payload = {'id':key, 'image':image.relative_to(self.directory).as_posix(), 'categories':labels}
        began = time.monotonic()
        report = {'id':key,'transport':'episode_NAS_file_broker',
                  'request':request.relative_to(self.directory).as_posix(),
                  'response':response.relative_to(self.directory).as_posix(), 'timeout_seconds':self.timeout}
        try:
            if request.exists():
                if json.loads(request.read_text()) != payload:
                    raise ValueError('Perception request ID already belongs to different input')
            elif response.exists():
                raise ValueError('Orphan response without matching request; refusing stale result')
            else:
                _atomic_json(request, payload)
            while True:
                result = self.reader.read(response)
                if result is not None:
                    if result.get('id', key) != key:
                        raise RuntimeError('Perception response ID differs from request')
                    if result.get('status') != 'completed':
                        raise RuntimeError('Perception service failed: '+str(result.get('error',result.get('status'))))
                    detections = result.get('detections')
                    if not isinstance(detections, list):
                        raise RuntimeError('Completed perception response lacks detections list')
                    report.update(status='completed', detections=len(detections))
                    return detections
                remaining = self.timeout-(time.monotonic()-began)
                if remaining <= 0:
                    raise TimeoutError(f'Perception file response timed out: {key}')
                time.sleep(min(.05,remaining))
        except Exception as error:
            report.update(status='timeout' if isinstance(error,TimeoutError) else 'error',
                          error=f'{type(error).__name__}: {error}')
            raise
        finally:
            report['waited_seconds'] = time.monotonic()-began
            _atomic_json(record_dir/'transport.json',report)
