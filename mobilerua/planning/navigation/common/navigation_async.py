"""Bounded single-flight model work; no simulation or map mutation in workers."""
from concurrent.futures import Future
from threading import Lock, Thread
from queue import Empty, Queue
import copy
import time
from pathlib import Path
import numpy as np
from PIL import Image




def floor_hypothesis(client, image, obs, step, directory, *, grounding_image=None, self_mask=None,
                     self_mask_metadata=None):
    detector_image=image if grounding_image is None else grounding_image
    detections = client.detect(detector_image, ['floor'], directory/'grounding'/f'floor_scale_{step:06d}')
    h,w=obs['head_rgb'].shape[:2]; candidates=[]
    for det in detections:
        box=np.asarray(det.get('box', []),float)
        if det.get('label','').lower().strip() not in ('floor','ground') or box.shape!=(4,) or not np.isfinite(box).all():continue
        x1,y1,x2,y2=box
        if not (0<=x1<x2<w and 0<=y1<y2<h):continue
        low=max(int(np.ceil(h*.45)),int(np.ceil(y1)))
        if (x2-x1)*(y2-low)<.01*h*w:continue
        candidates.append(((x2-x1)*(y2-low),box))
    if not candidates:return None,None
    box=max(candidates,key=lambda x:x[0])[1];x1,y1,x2,y2=box
    mask=np.zeros((h,w),bool)
    mask[max(int(np.ceil(h*.45)),int(np.ceil(y1))):int(y2),int(np.ceil(x1)):int(x2)]=True
    if self_mask is not None:
        if np.asarray(self_mask).shape!=mask.shape:raise ValueError('Floor self mask shape mismatch')
        mask &= ~np.asarray(self_mask,bool)
    evidence=dict(source='groundingpi_rgb_floor',image_path=str(image.resolve()),step=step,
        capture_id=f'capture_{step:06d}',label='floor',detector_score=None,box_validated=True,
        bbox_xyxy=box.tolist(),assumption='model floor box; not independent ground truth')
    if grounding_image is not None:
        evidence.update(grounding_image_path=str(Path(grounding_image).resolve()),self_mask=self_mask_metadata)
    return mask,evidence

"""Compatibility exports; implementation belongs to its benchmark package."""
_COMPAT_EXPORTS = {'freeze_observation': 'mobilerua.perception.mapping.navigation_async', '_CaptureExecutor': 'mobilerua.perception.mapping.navigation_async', 'SingleFlightMapping': 'mobilerua.perception.mapping.navigation_async'}
def __getattr__(name):
    from importlib import import_module
    if name not in _COMPAT_EXPORTS:
        raise AttributeError(name)
    return getattr(import_module(_COMPAT_EXPORTS[name]), name)
