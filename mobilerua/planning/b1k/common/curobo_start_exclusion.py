"""Freeze start-adjacent occupied voxels for native feasibility queries only."""
from __future__ import annotations

import hashlib

import torch
from mobilerua.perception.mapping.common.surface_voxels import rows_in_keys


@torch.no_grad()
def start_voxel_mask(keys, spheres, resolution, margin_voxels=2, *, chunk_size=4096):
    """Select boxes intersecting any enabled start sphere expanded by the margin.

    Keys identify full axis-aligned occupied boxes, including at negative map
    coordinates. The test uses box distance, rather than only voxel centers.
    Inputs are never mutated; the returned selection stays fixed for a solve.
    """
    spheres = spheres.reshape(-1, 4)
    spheres = spheres[spheres[:, 3] > 0.]
    selected = torch.zeros(len(keys), dtype=torch.bool, device=keys.device)
    if not len(spheres):
        return selected
    radii2 = (spheres[:, 3] + margin_voxels * resolution).square()
    for begin in range(0, len(keys), chunk_size):
        centers = (keys[begin:begin + chunk_size].to(spheres.dtype) + .5) * resolution
        delta = (centers[:, None] - spheres[None, :, :3]).abs() - resolution / 2.
        selected[begin:begin + chunk_size] = (
            delta.clamp_min(0.).square().sum(-1) <= radii2[None]).any(-1)
    return selected


class StartCollisionExclusion:
    """One request-scoped filtered ESDF; the observed world remains intact."""

    def __init__(self, world, *, margin_voxels=2):
        self.world = world
        self.margin_voxels = margin_voxels
        self.filtered_world = None
        self.report = dict(active=False)
        self._bindings = {}

    @torch.no_grad()
    def configure(self, planner, current, request):
        scene = planner.scene_collision_checker
        # Zero is an explicit strict baseline for reproducible A/B replay.
        if self.margin_voxels <= 0 or request.get('collision_cost_only', False):
            scene.load_constraint_model()
            self.report = dict(active=False, margin_voxels=self.margin_voxels,
                reason='disabled' if self.margin_voxels <= 0 else 'collision_cost_only')
            return self.report
        state = planner.compute_kinematics(current)
        spheres = state.robot_spheres
        if scene.world_sphere_mask is not None:
            spheres = spheres[..., scene.world_sphere_mask, :]
        frozen = request.get('start_collision_exclusion')
        if frozen is None:
            frozen = self.capture(spheres)
        return self.apply(scene, frozen, request['pose'])

    @torch.no_grad()
    def capture(self, spheres):
        """Capture once; navigation shares these exact keys with every solver."""
        if self.margin_voxels <= 0:
            return dict(active=False, margin_voxels=self.margin_voxels, reason='disabled')
        selected = start_voxel_mask(self.world.keys, spheres,
            self.world.resolution, self.margin_voxels)
        # The chassis proxy collides with a virtual projection below the
        # floor. Capture those native boxes on their actual collision plane;
        # their source physical voxels are not inside that virtual sphere.
        projection = self.world.projection_keys(self.world.keys[~selected])
        projected_selected = start_voxel_mask(projection, spheres,
            self.world.resolution, self.margin_voxels)
        frozen = self.world.keys[selected].detach().cpu().numpy()
        projected_frozen = projection[projected_selected].detach().cpu().numpy()
        digest = hashlib.sha256(frozen.tobytes()).hexdigest()
        projected_digest = hashlib.sha256(projected_frozen.tobytes()).hexdigest()
        return dict(active=bool(len(frozen) or len(projected_frozen)), margin_voxels=self.margin_voxels,
            margin_m=self.margin_voxels * self.world.resolution,
            excluded_voxel_count=len(frozen), excluded_keys_sha256=digest,
            excluded_voxel_keys=frozen.tolist(), world_revision=self.world.revision,
            excluded_protection_voxel_count=len(projected_frozen),
            excluded_protection_keys_sha256=projected_digest,
            excluded_protection_voxel_keys=projected_frozen.tolist(),
            physical_voxels_changed_by_projection=False,
            capture='measured_request_start', follows_trajectory=False,
            selection='occupied_box_intersects_expanded_start_sphere',
            loss_uses_full_observed_world=True, historical_map_modified=False,
            constraint_scope='native_ik_prm_trajopt_and_interpolated_trajectory',
            self_collision_excluded=False)

    @torch.no_grad()
    def apply(self, scene, frozen, pose):
        """Rebuild feasibility from the current map without recapturing holes."""
        self.report = frozen
        if frozen.get('active'):
            keys = torch.as_tensor(frozen['excluded_voxel_keys'], device=self.world.device,
                dtype=torch.int64).reshape(-1, 3)
            selected = rows_in_keys(self.world.keys, keys)
            if self.filtered_world is None or self.filtered_world.input_shape != self.world.input_shape:
                from mobilerua.planning.b1k.common.curobo_world import ObservedVoxelWorld
                self.filtered_world = ObservedVoxelWorld(device=str(self.world.device),
                    resolution=self.world.resolution, shape=self.world.input_shape,
                    navigation_protection_radius_m=self.world.protection_radius,
                    navigation_protection_height_range_m=self.world.protection_height_range,
                    world_surface_tolerance_m=self.world.surface_tolerance,
                    protection_plane_key=self.world.protection_plane_key,
                    reserved_z_cells=self.world.reserved_z)
            # Preserve the full world's window, including a long global route.
            center = getattr(self.world, 'center', pose)
            changed = self.filtered_world.update(self.world.keys[~selected],
                ('start_exclusion', self.world.revision, frozen['excluded_keys_sha256'],
                    frozen['excluded_protection_keys_sha256']), center,
                excluded_protection_keys=frozen['excluded_protection_voxel_keys'])
            owner = getattr(scene, 'full', scene)
            token = (id(getattr(owner, 'scene_model', owner)), id(self.filtered_world.scene))
            if changed or self._bindings.get(id(scene)) != token:
                scene.load_constraint_model(self.filtered_world.scene)
                self._bindings[id(scene)] = token
        else:
            scene.load_constraint_model()
            self._bindings.pop(id(scene), None)
        return self.report
