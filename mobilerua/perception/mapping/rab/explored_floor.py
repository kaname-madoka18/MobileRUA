"""Recover display occlusion using floor pixels observed in this episode only."""
import base64
import io
import numpy as np
from PIL import Image


def map_identity(packet):
    return {k: packet[k] for k in ('shape', 'origin_m', 'resolution_m')}


def observed_floor(packet, history=None):
    image = np.asarray(Image.open(io.BytesIO(base64.b64decode(packet['map_png']))).convert('RGB'))
    h, w = packet['shape']
    if image.shape[:2] != (h*3, w*3):
        raise ValueError('Public map size mismatch')
    floor = np.all(image == [244, 241, 232], axis=2).reshape(h, 3, w, 3).any(axis=(1, 3))
    # Only cells completely hidden by the native red robot overlay qualify.
    # Visible obstacles and unknown cells replace older observations immediately.
    covered = np.all(image == [215, 40, 40], axis=2).reshape(h, 3, w, 3).all(axis=(1, 3))
    if history is not None and history['map'] == map_identity(packet):
        previous = np.unpackbits(np.frombuffer(base64.b64decode(history['floor_bits']), dtype=np.uint8))
        floor |= covered & previous[:h*w].reshape(h, w).astype(bool)
    return floor


def remember_floor(packet, history, episode_id):
    if history is not None and history.get('episode_id') != episode_id:
        history = None
    floor = observed_floor(packet, history)
    return dict(map=map_identity(packet), episode_id=episode_id,
                floor_bits=base64.b64encode(np.packbits(floor).tobytes()).decode())


def navigation_packet(session):
    packet = session.observation.get('navigation')
    if packet is None:
        return None
    return dict(packet, _floor_history=session.state.get('map_floor_history'))
