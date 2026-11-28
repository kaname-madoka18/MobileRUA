"""Capture-frozen gripper end spheres from public FK and measured RGB-D."""
import numpy as np


GRIPPER_EXCLUSION_RADIUS_M = .30






def gripper_depth_mask(depth, intrinsic, base_from_camera, centers_base, *,
                       radius_m=GRIPPER_EXCLUSION_RADIUS_M, device=None, active_arms=None):
    """Exclude measured 3-D endpoints, never a whole projected image disk.

    Only the final boolean mask crosses to the CPU on the CUDA path. Original
    depth/RGB and valid free-space evidence in front of a surface stay intact.
    """
    d = np.asarray(depth)
    k = np.asarray(intrinsic, float)
    camera = np.asarray(base_from_camera, float)
    centers = np.asarray(centers_base, float)
    if (d.ndim != 2 or not d.size or k.shape != (3, 3)
            or camera.shape != (4, 4) or centers.shape != (2, 3)):
        raise ValueError('Gripper exclusion requires aligned depth/K/camera and two end positions')
    if (not np.isfinite(k).all() or not np.isfinite(camera).all()
            or not np.isfinite(centers).all() or min(k[0, 0], k[1, 1]) <= 0):
        raise ValueError('Gripper exclusion requires finite camera/FK geometry')
    if isinstance(radius_m, (bool, np.bool_)) or not np.isfinite(radius_m) or radius_m <= 0:
        raise ValueError('Gripper exclusion radius must be finite and positive')
    centers_camera = (centers-camera[:3, 3]) @ camera[:3, :3]
    active=np.ones(2,bool) if active_arms is None else np.asarray(active_arms,bool)
    if active.shape!=(2,):raise ValueError('Expected two capture-frozen holding flags')
    selected=centers_camera[active]
    inverse = np.linalg.inv(k)
    if not active.any():
        mask=np.zeros(d.shape,bool);backend,allocated='inactive','none'
    elif device is None:
        y, x = np.ogrid[:d.shape[0], :d.shape[1]]
        rays = [inverse[i, 0]*x + inverse[i, 1]*y + inverse[i, 2] for i in range(3)]
        with np.errstate(invalid='ignore', divide='ignore'):
            px, py = d*rays[0]/rays[2], d*rays[1]/rays[2]
            mask = np.zeros(d.shape, bool)
            for cx, cy, cz in selected:
                mask |= (px-cx)**2 + (py-cy)**2 + (d-cz)**2 <= radius_m**2
        mask &= np.isfinite(d) & (d >= .1) & (d <= 8.)
        backend, allocated = 'numpy', 'cpu'
    else:
        import torch
        with torch.no_grad():
            dd = torch.as_tensor(d, device=device, dtype=torch.float64)
            inv = torch.as_tensor(inverse, device=device, dtype=torch.float64)
            cc = torch.as_tensor(selected, device=device, dtype=torch.float64)
            y = torch.arange(d.shape[0], device=device, dtype=torch.float64)[:, None]
            x = torch.arange(d.shape[1], device=device, dtype=torch.float64)[None, :]
            rays = [inv[i, 0]*x + inv[i, 1]*y + inv[i, 2] for i in range(3)]
            px, py = dd*rays[0]/rays[2], dd*rays[1]/rays[2]
            result = torch.zeros(d.shape, device=device, dtype=torch.bool)
            for center in cc:
                result |= (px-center[0]).square() + (py-center[1]).square() + (dd-center[2]).square() <= radius_m**2
            result &= torch.isfinite(dd) & (dd >= .1) & (dd <= 8.)
            mask = result.cpu().numpy()
            backend, allocated = 'torch', str(dd.device)
    return mask, dict(method='gripper_eef_spheres', radius_m=float(radius_m),
        arms=[arm for arm,on in zip(('left','right'),active) if on],
        activation='legacy_always' if active_arms is None else 'same_capture_holding_flags',
        holding_flags=active.tolist(),
        distance='3-D Euclidean <= radius; no image/depth growth',
        centers_base_m=centers.tolist(), centers_camera_m=centers_camera.tolist(),
        filtered_pixels=int(mask.sum()), backend=backend, device=allocated,
        source='same-capture public joint FK; generated eef-link offset')

"""Compatibility exports; implementation belongs to its benchmark package."""
_COMPAT_EXPORTS = {'centers_from_gripper_transforms': 'mobilerua.perception.b1k.gripper_exclusion', 'gripper_centers_base': 'mobilerua.perception.b1k.gripper_exclusion'}
def __getattr__(name):
    from importlib import import_module
    if name not in _COMPAT_EXPORTS:
        raise AttributeError(name)
    return getattr(import_module(_COMPAT_EXPORTS[name]), name)
