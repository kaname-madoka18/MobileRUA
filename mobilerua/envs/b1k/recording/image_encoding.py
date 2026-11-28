"""Lossless decision images, encoded once before atomic publication."""
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import time

import numpy as np
from PIL import Image

from mobilerua.envs.b1k.recording.async_images import atomic_write


def _png_bytes(pixels):
    image = np.asarray(pixels)
    if image.dtype == np.uint8 and image.ndim == 3 and image.shape[2] in (3, 4):
        try:
            import cv2
        except ImportError:
            pass
        else:
            try:
                conversion = cv2.COLOR_RGB2BGR if image.shape[2] == 3 else cv2.COLOR_RGBA2BGRA
                success, encoded = cv2.imencode('.png', cv2.cvtColor(image, conversion),
                    [cv2.IMWRITE_PNG_COMPRESSION, 1,
                     cv2.IMWRITE_PNG_STRATEGY, cv2.IMWRITE_PNG_STRATEGY_RLE])
                if success:
                    return encoded.tobytes()
            except cv2.error:
                pass
    # Preserve Pillow's other image modes and environments without OpenCV.
    buffer = BytesIO()
    Image.fromarray(pixels).save(buffer, format='PNG', compress_level=1)
    return buffer.getvalue()


def write_png(path, pixels, *, timings=None):
    """Return the digest of the exact published bytes without reading NAS back."""
    began = time.perf_counter()
    data = _png_bytes(pixels)
    encoded = time.perf_counter()
    digest = sha256(data).hexdigest()
    hashed = time.perf_counter()
    atomic_write(Path(path), data)
    if timings is not None:
        for key, value in (('png_encode_seconds', encoded-began),
                           ('image_hash_seconds', hashed-encoded),
                           ('image_write_seconds', time.perf_counter()-hashed),
                           ('png_images', 1), ('png_bytes', len(data))):
            timings[key] = timings.get(key, 0) + value
    return digest
