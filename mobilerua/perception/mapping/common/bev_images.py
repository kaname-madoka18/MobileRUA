"""One bounded PNG encoding cache shared by live and archived BEV consumers."""
from pathlib import Path
import struct
import zlib

import numpy as np


def encode_png(image):
    """Lossless RGB8 PNG with filter 0: skip costly per-row filter searches.

    BEV contains large flat regions. Use one zlib level-1 stream without
    adaptive filter searches, including on older OpenCV builds.
    """
    image = np.asarray(image)
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError('BEV PNG requires an RGB uint8 image')
    height, width = image.shape[:2]
    rows = np.empty((height, width*3+1), np.uint8)
    rows[:, 0] = 0
    rows[:, 1:] = image.reshape(height, width*3)
    def chunk(kind, data):
        return (struct.pack('!I', len(data)) + kind + data
                + struct.pack('!I', zlib.crc32(kind + data)))
    header = struct.pack('!2I5B', width, height, 8, 2, 0, 0, 0)
    return (b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', header)
            + chunk(b'IDAT', zlib.compress(rows.tobytes(), 1)) + chunk(b'IEND', b''))


def encoded_images(policy):
    from mobilerua.envs.b1k.recording.async_images import Picture, image_cache
    images = policy._bev_images()
    cached = getattr(policy, '_bev_png_cache', None)
    if cached is not None and all(a is b for a, b in zip(cached[0], images)):
        return images, cached[1]
    encoded = []
    for name,image in zip(('semantic_map','navigation_map'),images):
        if image is None:
            encoded.append(None)
            continue
        encoded.append(image_cache(policy).encode(Picture(Path(name+'.png'),image)))
    policy._bev_png_cache = (images, tuple(encoded))
    return policy._bev_png_cache


def write_images(policy, directory, *, atomic=False):
    images, encoded = encoded_images(policy)
    for name, data in zip(('semantic_map', 'navigation_map'), encoded):
        if data is None:
            continue
        target = Path(directory) / (name + '.png')
        pending = target.with_suffix('.pending.png') if atomic else target
        pending.write_bytes(data)
        if atomic:
            pending.replace(target)
    return images


def flush_live_bev(policy, timeout=2.):
    writer = getattr(policy, '_bev_image_writer', None)
    return writer is None or writer.flush(timeout)


def close_live_bev(policy, timeout=2.):
    writer = getattr(policy, '_bev_image_writer', None)
    if writer is None:
        return None
    writer.close(timeout)
    stats = writer.stats
    if stats['thread_alive']:
        raise RuntimeError('BEV image writer did not stop within its shutdown timeout')
    policy._bev_image_writer = None
    return stats
