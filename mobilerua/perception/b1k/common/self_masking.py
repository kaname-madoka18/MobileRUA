"""Shared original-resolution body mask and detector-only image preparation."""
from pathlib import Path
import hashlib
import cv2
import numpy as np
from PIL import Image


def expand_self_mask(raw_mask, pixels):
    raw = np.asarray(raw_mask, bool)
    if raw.ndim != 2:
        raise ValueError('Self mask must be two dimensional')
    if isinstance(pixels, bool) or int(pixels) != pixels or pixels < 0:
        raise ValueError('Self-mask dilation must be a nonnegative integer')
    pixels = int(pixels)
    mask = (cv2.dilate(raw.astype(np.uint8), np.ones((2*pixels+1, 2*pixels+1), np.uint8),
                       iterations=1, borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
            if pixels else raw.copy())
    return mask, dict(dilation_pixels=pixels, dilation_kernel='square', dilation_iterations=1 if pixels else 0,
        raw_mask_pixels=int(raw.sum()), raw_mask_sha256=hashlib.sha256(raw.tobytes()).hexdigest(),
        dilation_added_pixels=int(mask.sum()-raw.sum()), mask_pixels=int(mask.sum()),
        mask_sha256=hashlib.sha256(mask.tobytes()).hexdigest())


def expand_visible_self_mask(raw_mask, pixels, depth, robot_depth, *, tolerance_m=.02, device=None):
    """Retain all exact body hits; pad only depth-compatible border pixels.

    A foreground object next to a finger must not disappear merely because
    its image footprint is within two pixels of the rendered silhouette.
    """
    raw=np.asarray(raw_mask,bool);d=np.asarray(depth);rd=np.asarray(robot_depth)
    padded,meta=expand_self_mask(raw,pixels)
    if d.shape!=raw.shape or rd.shape!=raw.shape:raise ValueError('Self-mask depth shapes differ')
    if not np.isfinite(tolerance_m) or tolerance_m<=0:raise ValueError('Invalid self-mask depth tolerance')
    if pixels and device is not None:
        import torch
        import torch.nn.functional as functional
        with torch.no_grad():
            dd=torch.as_tensor(d,device=device,dtype=torch.float32)
            rr=torch.as_tensor(rd,device=device,dtype=torch.float32)
            seeds=torch.as_tensor(raw,device=device)&torch.isfinite(rr)
            nearest=-functional.max_pool2d(-torch.where(seeds,rr,torch.inf)[None,None],
                2*int(pixels)+1,stride=1,padding=int(pixels))[0,0]
            compatible=torch.isfinite(dd)&torch.isfinite(nearest)&((dd-nearest).abs()<=tolerance_m)
            allowed=compatible.cpu().numpy()
    elif pixels:
        values=np.where(raw&np.isfinite(rd),rd,np.inf).astype(np.float64)
        nearest=cv2.erode(values,np.ones((2*int(pixels)+1,2*int(pixels)+1),np.uint8),
            borderType=cv2.BORDER_CONSTANT,borderValue=float('inf'))
        with np.errstate(invalid='ignore'):
            allowed=np.isfinite(d)&np.isfinite(nearest)&(np.abs(d-nearest)<=tolerance_m)
    else:allowed=raw
    result=raw|(padded&allowed)
    return result,dict(meta,padding_depth_tolerance_m=tolerance_m,
        padding_rule='exact body preserved; added border requires matching rendered depth',
        padding_foreground_preserved_pixels=int((padded&~raw&~allowed).sum()),
        dilation_added_pixels=int((result&~raw).sum()),mask_pixels=int(result.sum()),
        mask_sha256=hashlib.sha256(result.tobytes()).hexdigest(),
        padding_backend='torch' if device is not None else 'numpy_opencv')


def depth_expand_self_mask(body_mask, depth, max_pixels=200, *, depth_tolerance_m=.08,
                          seed_mask=None):
    """Add connected depth-similar pixels within a fixed original-seed radius.

    Nearest seed depths stay fixed: gradual depth ramps cannot accumulate an
    unlimited depth change. Ordinary silhouette padding is never a seed when
    the caller supplies the original rendered body pixels separately.
    """
    mask=np.asarray(body_mask,bool);d=np.asarray(depth,float)
    if mask.ndim!=2 or mask.shape!=d.shape or not mask.size:
        raise ValueError('Depth expansion requires nonempty aligned HxW mask/depth')
    if (isinstance(max_pixels,(bool,np.bool_)) or not np.isfinite(max_pixels)
            or int(max_pixels)!=max_pixels or not 0<=max_pixels<=200):
        raise ValueError('Depth-mask expansion radius must be an integer from 0 to 200 pixels')
    if (isinstance(depth_tolerance_m,(bool,np.bool_)) or not np.isfinite(depth_tolerance_m)
            or depth_tolerance_m<=0):
        raise ValueError('Depth-mask expansion tolerance must be finite and positive')
    seeds=mask.copy() if seed_mask is None else np.asarray(seed_mask,bool).copy()
    if seeds.shape!=mask.shape or np.any(seeds&~mask):
        raise ValueError('Depth expansion seeds must be a subset of the body mask')
    valid=np.isfinite(d)&(d>.1)&(d<8.)
    seeds &= valid
    meta=dict(method='connected_nearest_body_depth',max_pixels=int(max_pixels),
        depth_tolerance_m=float(depth_tolerance_m),connectivity=8,
        seed_pixels=int(seeds.sum()),added_pixels=0,max_added_distance_pixels=0.)
    if not max_pixels or not seeds.any():
        return mask.copy(),dict(meta,reason='disabled' if not max_pixels else 'no_valid_body_depth')
    # Work only where some seed could match in both image distance and depth.
    # All seeds remain in this crop, so the nearest-seed rule is unchanged.
    sy,sx=np.nonzero(seeds)
    y0=max(0,int(sy.min())-int(max_pixels));y1=min(mask.shape[0],int(sy.max())+int(max_pixels)+1)
    x0=max(0,int(sx.min())-int(max_pixels));x1=min(mask.shape[1],int(sx.max())+int(max_pixels)+1)
    depths=d[seeds]
    window=d[y0:y1,x0:x1]
    possible=(valid[y0:y1,x0:x1]&(window>=depths.min()-depth_tolerance_m)
              &(window<=depths.max()+depth_tolerance_m))
    py,px=np.nonzero(possible)
    crop=(slice(y0+int(py.min()),y0+int(py.max())+1),
          slice(x0+int(px.min()),x0+int(px.max())+1))
    full_mask=mask
    mask=mask[crop];d=d[crop];valid=valid[crop];seeds=seeds[crop]
    distance,labels=cv2.distanceTransformWithLabels((~seeds).astype(np.uint8),
        cv2.DIST_L2,5,labelType=cv2.DIST_LABEL_PIXEL)
    sy,sx=np.nonzero(seeds)
    # The labelled transform is approximate. Check actual seed-to-pixel Euclidean
    # distance before admitting any pixel, including diagonal growth.
    y,x=np.nonzero(valid&(distance<=max_pixels*1.02+1))
    nearest=labels[y,x]-1
    squared=(y-sy[nearest])**2+(x-sx[nearest])**2
    eligible=(squared<=int(max_pixels)**2)&(np.abs(d[y,x]-d[sy[nearest],sx[nearest]])<=depth_tolerance_m)
    candidates=np.zeros_like(mask);candidates[y[eligible],x[eligible]]=True
    count,regions=cv2.connectedComponents(candidates.astype(np.uint8),connectivity=8)
    connected=np.zeros(count,bool);connected[regions[seeds]]=True;connected[0]=False
    grown=connected[regions]
    added=grown&~mask
    if added.any():
        accepted=added[y,x]
        meta['max_added_distance_pixels']=float(np.sqrt(squared[accepted].max()))
    meta['added_pixels']=int(added.sum())
    result=full_mask.copy();result[crop] |= grown
    return result,dict(meta,reason='expanded' if added.any() else 'no_connected_similar_depth')


def write_grounding_image(original, mask, output):
    """Whiten only the supplied final mask; never modify the original image."""
    original, output = Path(original), Path(output)
    if original.resolve() == output.resolve():
        raise ValueError('Grounding input must be separate from original RGB')
    with Image.open(original) as image:
        rgb = np.array(image.convert('RGB'))
    mask = np.asarray(mask, bool)
    if mask.shape != rgb.shape[:2]:
        raise ValueError('Grounding mask must align with the original RGB')
    white = rgb.copy()
    white[mask] = 255
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        with Image.open(output) as image:
            if not np.array_equal(np.asarray(image.convert('RGB')), white):
                raise ValueError('Grounding image already belongs to different input')
    else:
        pending = output.with_name(output.stem+'.pending.png')
        Image.fromarray(white).save(pending, format='PNG')
        pending.replace(output)
    return dict(fill_rgb=[255, 255, 255], format='PNG', mask_pixels=int(mask.sum()),
        mask_sha256=hashlib.sha256(mask.tobytes()).hexdigest(),
        original_sha256=hashlib.sha256(original.read_bytes()).hexdigest(),
        grounding_image_sha256=hashlib.sha256(output.read_bytes()).hexdigest(),
        original_pixels_preserved_outside_mask=True)
