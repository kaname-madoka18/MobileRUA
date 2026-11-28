"""Observed voxel -> cuRobo ESDF adapter, entirely on the worker's CUDA device.

The persistent historical map remains the source of occupancy. Replacing a
snapshot also removes cleared voxels; no simulator scene geometry is queried.
The pinned V2 ParallelBandingEDT is used for nearest-site propagation.
"""
from __future__ import annotations

import time
import numpy as np
import torch

from curobo.scene import Scene, VoxelGrid
from curobo._src.perception.mapper.esdf.edt_parallel_banding import ParallelBandingEDT
from mobilerua.planning.b1k.common.curobo_tolerance import surface_tolerance, apply_surface_tolerance
from mobilerua.perception.mapping.common.voxel_projection import height_projection_keys
from mobilerua.perception.mapping.common.surface_voxels import rows_in_keys


class ObservedVoxelWorld:
    def __init__(self, *, device='cuda:0', resolution=.05, shape=(128, 128, 64),
                 navigation_protection_radius_m=0.,navigation_protection_height_range_m=None,
                 world_surface_tolerance_m=0., protection_plane_key=-16, reserved_z_cells=32):
        self.device, self.resolution = torch.device(device), float(resolution)
        self.protection_radius=float(navigation_protection_radius_m)
        if (isinstance(navigation_protection_radius_m, (bool, np.bool_))
                or not np.isfinite(self.protection_radius) or not 0 <= self.protection_radius <= 1):
            raise ValueError("Invalid protection radius")
        if navigation_protection_height_range_m is None:
            if self.protection_radius:
                raise ValueError("Protection geometry must be explicit")
            navigation_protection_height_range_m=(0., 1.)
        self.protection_plane_key=int(protection_plane_key)
        self.surface_tolerance=surface_tolerance(world_surface_tolerance_m)
        self.protection_height_range=tuple(float(x) for x in navigation_protection_height_range_m)
        if len(self.protection_height_range)!=2 or not np.isfinite(self.protection_height_range).all() or not 0.<=self.protection_height_range[0]<self.protection_height_range[1]:
            raise ValueError('Invalid chassis protection height range')
        self.input_shape=tuple(int(x) for x in shape)
        self.reserved_z=int(reserved_z_cells) if self.protection_radius else 0
        self.shape=self.input_shape[:2]+(self.input_shape[2]+self.reserved_z,)
        if self.resolution != .05 or any(x <= 0 or x > 1024 for x in self.shape):
            raise ValueError('cuRobo world requires 5cm voxels and axes in [1,1024]')
        self.edt = ParallelBandingEDT(self.shape, self.resolution, self.device)
        self.sites = torch.full(self.shape, -1, dtype=torch.int32, device=self.device)
        self.coordinates = torch.stack(torch.meshgrid(*[
            torch.arange(n, device=self.device, dtype=torch.int32) for n in self.shape], indexing='ij'), -1)
        self.features = torch.full(self.shape, 100., dtype=torch.float16, device=self.device)
        self.lower = np.array([-3.2, -3.2, -self.reserved_z*self.resolution])
        self.keys = torch.empty((0, 3), dtype=torch.int64, device=self.device)
        self.revision = None
        self.report = {}
        self._make_scene()

    def _make_scene(self):
        dims = np.asarray(self.shape)*self.resolution
        self.center = self.lower+dims/2
        self.voxel = VoxelGrid(name='observed_depth', pose=[*self.center, 1., 0., 0., 0.],
            dims=dims.tolist(), voxel_size=self.resolution, feature_tensor=self.features.clone())
        # V2 may borrow the initial feature tensor for its internal cache.
        # update_world first clears that cache, so the next input must own a
        # distinct tensor or the clear would erase the ESDF being uploaded.
        self.scene = Scene(voxel=[self.voxel])

    @torch.no_grad()
    def projection_keys(self, keys=None):
        if not self.protection_radius:
            return torch.empty((0, 3), device=self.device, dtype=torch.int64)
        return height_projection_keys(self.keys if keys is None else keys,
            self.resolution, self.protection_height_range, self.protection_plane_key)

    @torch.no_grad()
    def update(self, keys, revision, base_pose, *, excluded_protection_keys=None):
        began = time.perf_counter()
        base = np.asarray(base_pose, float)
        if base.shape != (3,) or not np.isfinite(base).all():raise ValueError('Invalid base pose')
        changed = revision != self.revision
        if changed:
            incoming = torch.as_tensor(keys, dtype=torch.int64, device=self.device)
            if incoming.ndim != 2 or incoming.shape[1] != 3:raise ValueError('Expected occupied voxel keys[N,3]')
            self.keys, self.revision = incoming, revision
        proposed = np.r_[np.floor(base[:2]/.5)*.5-np.asarray(self.shape[:2])*self.resolution/2,
            -self.reserved_z*self.resolution]
        moved = not np.array_equal(proposed, self.lower)
        if not changed and not moved:return False
        self.lower = proposed
        origin_key = torch.as_tensor(np.rint(self.lower/self.resolution), device=self.device, dtype=torch.int64)
        local = self.keys-origin_key
        inside = ((local >= 0) & (local < torch.as_tensor(self.shape, device=self.device))).all(-1)
        local = local[inside]
        physical_count=len(local);protection_count=0
        if self.protection_radius:
            # Project only navigation-height obstacles into the reserved plane.
            # Original geometry and historical TSDF are never inflated/edited.
            projection = self.projection_keys()
            if excluded_protection_keys is not None:
                # Only the independent request-scoped constraint world uses
                # this fixed map-space mask. Physical boxes stay unchanged.
                excluded = torch.as_tensor(excluded_protection_keys,
                    device=self.device, dtype=torch.int64).reshape(-1, 3)
                projection = projection[~rows_in_keys(projection, excluded)]
            projection = projection - origin_key
            valid=((projection>=0)&(projection<torch.as_tensor(self.shape,device=self.device))).all(-1)
            projection=projection[valid];protection_count=len(projection)
            local=torch.cat((local,projection),dim=0)
        self.sites.fill_(-1)
        if len(local):
            # cuRobo packs x in the low 10 bits, followed by y and z.
            packed = (local[:, 0] | (local[:, 1] << 10) | (local[:, 2] << 20)).to(torch.int32)
            self.sites[local[:, 0], local[:, 1], local[:, 2]] = packed
            self.edt.propagate(self.sites)
            nearest = torch.stack((self.sites & 1023, (self.sites >> 10) & 1023,
                                   (self.sites >> 20) & 1023), -1)
            # Distance to the occupied voxel's actual box, with no safety pad.
            delta = (self.coordinates-nearest).abs().to(torch.float32)*self.resolution-self.resolution/2
            sdf = torch.linalg.vector_norm(delta.clamp_min(0.), dim=-1)+delta.amax(-1).clamp_max(0.)
            self.features.copy_(sdf)
            apply_surface_tolerance(self.features,self.surface_tolerance,self.reserved_z)
        else:self.features.fill_(100.)
        self._make_scene()
        self.report = dict(source='observed depth historical voxels', backend='curobo_v2_parallel_banding',
            device=str(self.device), voxel_resolution_m=self.resolution, grid_shape=list(self.shape),
            origin_m=self.lower.tolist(), occupied_voxels=physical_count, revision=revision,
            navigation_protection_radius_m=self.protection_radius,
            protection_projection_cells=protection_count,
            protection_height_range_m=list(self.protection_height_range),
            extra_padding_m=-self.surface_tolerance,
            world_surface_tolerance_m=self.surface_tolerance,
            navigation_protection_surface_tolerance_m=0.,
            snapshot_replaces_cleared_geometry=True,
            compute_seconds=time.perf_counter()-began)
        return True

    def contains(self, positions, *, inset=0.):
        p = torch.as_tensor(positions, device=self.device)
        low = torch.as_tensor(self.lower+inset, device=self.device)
        high = torch.as_tensor(self.lower+np.asarray(self.shape)*self.resolution-inset, device=self.device)
        return ((p >= low) & (p < high)).all(dim=-1)
