"""Contact-stage payload surfaces from public RGB-D, without scene identities.

An object is already in the historical map before it is picked up. Rejecting
all historically occupied pixels therefore removes the very object whose
geometry is needed for the first lift. Fit the connected observed contact
surface instead, separating the observed floor before fitting local spheres.
"""
import hashlib
import numpy as np


def observed_contact_envelopes(depth, intrinsic, base_from_camera, raw_body_mask,
                              kin, proprio, holding, *, device, radius=.30,
                              static_world_keys=None, map_from_base=None, source_map_epoch=0):
    import torch
    import torch.nn.functional as functional
    flags = np.asarray(holding, bool)
    if flags.shape != (2,):
        raise ValueError('Expected two public contact flags')
    if not flags.any():
        return []
    q = np.asarray(proprio, float)
    d = torch.as_tensor(depth, device=device, dtype=torch.float32)
    valid = torch.isfinite(d) & (d > .1) & (d < 8.)
    valid &= ~torch.as_tensor(raw_body_mask, device=device, dtype=torch.bool)
    y, x = torch.where(valid)
    rays = torch.stack((x, y, torch.ones_like(x)), -1).float()
    rays = rays @ torch.linalg.inv(torch.as_tensor(intrinsic, device=device, dtype=torch.float32)).T
    points = rays * (d[y, x] / rays[:, 2])[:, None]
    camera = torch.as_tensor(base_from_camera, device=device, dtype=torch.float32)
    points = points @ camera[:3, :3].T + camera[:3, 3]
    # A robust same-image floor estimate. The public wheeled base frame supplies
    # the initial ground-height range, not a simulator object/plane query.
    floor = points[points[:, 2].abs() < .035][::4]
    plane = torch.zeros(3, device=device)
    tolerance = .002
    if len(floor) >= 64:
        for _ in range(3):
            a = torch.cat((floor[:, :2], torch.ones((len(floor), 1), device=device)), -1)
            plane = torch.linalg.lstsq(a, floor[:, 2:3]).solution[:, 0]
            residual = floor[:, 2] - a @ plane
            scale = float(residual.abs().median()) * 1.4826
            tolerance = max(.002, 3. * scale)
            kept = floor[residual.abs() <= tolerance]
            if len(kept) < 64:
                break
            floor = kept
    height = points[:, 2] - (points[:, :2] @ plane[:2] + plane[2])
    points = points[height > tolerance]
    world = (None if map_from_base is None else
             torch.as_tensor(map_from_base, device=device, dtype=torch.float32))
    history = (None if static_world_keys is None or world is None else
               torch.as_tensor(static_world_keys, device=device, dtype=torch.long))
    envelopes = []
    for arm, on in zip(('left', 'right'), flags):
        if not on:
            continue
        eef = kin.eef_fk(arm, q[57:61], q[3:11] if arm == 'left' else q[30:38])
        tf = torch.as_tensor(eef, device=device, dtype=torch.float32)
        def component(surface):
            local = (surface - tf[:3, 3]) @ tf[:3, :3]
            indices = torch.where(local.square().sum(-1) <= radius ** 2)[0]
            local = local[indices]
            if len(local) < 12:
                return surface[:0], indices[:0]
            keys = torch.floor(local / .025).long() + 16
            grid = torch.zeros((32, 32, 32), device=device, dtype=torch.bool)
            grid[keys[:, 0], keys[:, 1], keys[:, 2]] = True
            seed = keys[local.square().sum(-1).argmin()]
            reached = torch.zeros_like(grid)
            reached[seed[0], seed[1], seed[2]] = True
            for _ in range(32):
                reached = (functional.max_pool3d(reached.float()[None, None], 3,
                           stride=1, padding=1)[0, 0] > 0) & grid
            chosen = indices[reached[keys[:, 0], keys[:, 1], keys[:, 2]]]
            return surface[chosen], chosen

        selected, _ = component(points)
        source = 'observed_depth_contact_component'
        source_keys = None
        if len(selected) < 12 and history is not None and len(history):
            # A closing hand can hide the target from the head camera. Retain
            # only the nearest connected component actually observed earlier;
            # never replace missing observations with a task/object model.
            centers_map = (history.float() + .5) * .05
            centers_base = (centers_map - world[:3, 3]) @ world[:3, :3]
            floor_z = centers_base[:, :2] @ plane[:2] + plane[2]
            history_radius = max(0., radius - np.sqrt(3.) * .025)
            nearby = ((centers_base - tf[:3, 3]).square().sum(-1)
                      <= history_radius ** 2)
            # Reject every voxel whose lower face can contain the floor.
            above = centers_base[:, 2] - .025 > floor_z + tolerance
            candidates = history[nearby & above]
            if len(candidates):
                axis = torch.tensor([-.0249975, 0., .0249975], device=device)
                offsets = torch.stack(torch.meshgrid(axis, axis, axis, indexing='ij'), -1).reshape(-1, 3)
                observed_map = (candidates.float()[:, None] + .5) * .05 + offsets[None]
                observed_base = ((observed_map - world[:3, 3]) @ world[:3, :3]).reshape(-1, 3)
                selected, chosen = component(observed_base)
                if len(selected) >= 12:
                    # Keep original cell identities, rather than carving the
                    # reconstructed volume or a moving bubble from the world.
                    source_keys = torch.unique(candidates[chosen // len(offsets)], dim=0)
                    # Cover each transferred voxel completely, including cells
                    # at the connectivity iteration boundary.
                    observed_map = (source_keys.float()[:, None] + .5) * .05 + offsets[None]
                    selected = ((observed_map - world[:3, 3]) @ world[:3, :3]).reshape(-1, 3)
                    source = 'observed_voxel_contact_component'
        if len(selected) < 12:
            continue
        cell = .025
        while True:
            groups, inverse = torch.unique(torch.floor(selected / cell).long(), dim=0, return_inverse=True)
            if len(groups) <= 32:
                break
            cell *= 2
        count = len(groups)
        index = inverse[:, None].expand(-1, 3)
        low = torch.full((count, 3), float('inf'), device=device)
        high = torch.full_like(low, -float('inf'))
        low.scatter_reduce_(0, index, selected, reduce='amin', include_self=True)
        high.scatter_reduce_(0, index, selected, reduce='amax', include_self=True)
        centers = (low + high) / 2
        # Enclose the observed points while keeping the proxy above the public
        # z=0 ground. An unconstrained enclosing ball can extend below the floor
        # even though every observed payload point is above it.
        if bool((selected[:, 2] <= 0.).any()):
            continue
        xy2 = (selected[:, :2] - centers[inverse, :2]).square().sum(-1)
        tangent_z = (xy2 + selected[:, 2].square()) / (2. * selected[:, 2])
        required_z = torch.zeros(count, device=device)
        required_z.scatter_reduce_(0, inverse, tangent_z, reduce='amax', include_self=True)
        centers[:, 2] = torch.maximum(centers[:, 2], required_z + 8 * torch.finfo(torch.float32).eps)
        distances = torch.linalg.vector_norm(selected - centers[inverse], dim=-1)
        radii = torch.full((count,), .0001, device=device)
        radii.scatter_reduce_(0, inverse, distances, reduce='amax', include_self=True)
        local_centers = (centers - tf[:3, 3]) @ tf[:3, :3]
        values = torch.cat((local_centers, radii[:, None]), -1).cpu().tolist()
        first=len(envelopes)
        for cx, cy, cz, extent in values:
            envelopes.append(dict(arm=arm, center=[cx, cy, cz], radius=extent,
                source=source, observed_surface_only=True,
                samples=len(selected), search_radius_m=float(radius),
                representation=('ground_bounded_observed_voxel_cover' if source_keys is not None
                                else 'ground_bounded_local_sphere_cover'), sphere_count=count,
                floor_separation='same_capture_robust_plane',
                historical_occupancy_does_not_exclude_grasp_target=True,
                grasp_verified=False))
        if world is not None:
            if source_keys is None:
                observed_map=selected@world[:3,:3].T+world[:3,3]
                source_keys=torch.unique(torch.floor(observed_map/.05).long(),dim=0)
            keys=source_keys.cpu().numpy()
            envelopes[first].update(component_map_keys=keys.tolist(),
                component_key_digest=hashlib.sha256(keys.tobytes()).hexdigest(),
                component_map_epoch=int(source_map_epoch))
    return envelopes


class ContactEnvelopeEstimator:
    def __init__(self, nav):
        self.nav=nav

    def __call__(self,*args,**kwargs):
        return observed_contact_envelopes(*args,**kwargs,source_map_epoch=getattr(self.nav,'map_epoch',0))


class ContactWorldFilter:
    """Transfer only the captured target cells to attached collision geometry.

    The historical semantic map is untouched. A released contact immediately
    restores the original world snapshot. Never follow the moving hand with a
    free-space bubble: these are the original observed component's exact cells.
    """
    @staticmethod
    def components(nav):
        return [v for v in getattr(nav,'held_objects',[]) if v.get('component_map_keys')
                and v.get('component_map_epoch')==getattr(nav,'map_epoch',0)]

    def revision(self,nav):
        return tuple(sorted((v['arm'],v['component_key_digest'],v['component_map_epoch'])
                            for v in self.components(nav)))

    def __call__(self,nav,keys):
        parts=self.components(nav)
        if not parts or not len(keys):
            self.last_report=dict(filtered_voxels=0,historical_map_modified=False)
            return keys
        import torch
        device=getattr(nav,'gripper_exclusion_device',None) or 'cpu'
        source=torch.as_tensor(keys,device=device,dtype=torch.long)
        target=torch.as_tensor([k for v in parts for k in v['component_map_keys']],device=device,dtype=torch.long)
        merged,inverse=torch.unique(torch.cat((source,target)),dim=0,return_inverse=True)
        occupied=torch.zeros(len(merged),device=device,dtype=torch.bool)
        occupied[inverse[len(source):]]=True
        remove=occupied[inverse[:len(source)]]
        filtered=source[~remove].cpu().numpy()
        self.last_report=dict(filtered_voxels=len(source)-len(filtered),historical_map_modified=False,
            source='same_capture_contact_component_original_voxels',device=str(source.device),
            carried_surfaces_remain_in_native_collision_model=True)
        return filtered
