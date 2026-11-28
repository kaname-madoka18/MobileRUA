"""Device-resident height-circle geometry, 3-D area opening and BEV inflation.

The CUDA path consumes immutable CUDA voxel snapshots, without uploading the
CPU reader's 3-D map. Only final BEVs and small diagnostic/profile values are
copied to the CPU. CPU devices are supported explicitly for reference tests;
the live Torch navigation backend always requests the allocated CUDA device.
"""
from __future__ import annotations

import math
import time
import numpy as np
import torch
import torch.nn.functional as functional

from mobilerua.perception.mapping.common.layered_bev import GeometryHeightCircles

_OFFSET = 1 << 20


def _device(device):
    value = torch.device(device)
    if value.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA navigation postprocessing requested but CUDA is unavailable')
    return value


def _codes(keys):
    shifted = keys + _OFFSET
    return (shifted[..., 0] << 42) | (shifted[..., 1] << 21) | shifted[..., 2]


def area_opening_tensor(keys, minimum_voxels=8):
    """Exact sparse 26-neighbor components, entirely on the input device.

    Root hooking plus pointer jumping converges to a component's minimum
    vertex index. It does not truncate label propagation after a fixed number
    of iterations, which would split long thin walls into false components.
    """
    if not isinstance(minimum_voxels, int) or minimum_voxels < 1:
        raise ValueError('Area opening requires a positive integer voxel count')
    keys = keys.to(dtype=torch.int64).reshape(-1, 3)
    if bool(((keys < -_OFFSET) | (keys >= _OFFSET)).any()):
        raise ValueError('Voxel coordinate exceeds signed 21-bit extent')
    codes = torch.unique(_codes(keys), sorted=True)
    mask = (1 << 21)-1
    keys = torch.stack(((codes >> 42)-_OFFSET, ((codes >> 21) & mask)-_OFFSET,
        (codes & mask)-_OFFSET), dim=1)
    n = len(keys)
    if n < minimum_voxels:
        return keys[:0]
    if minimum_voxels == 1:
        return keys
    # One orientation of each undirected 26-neighbor edge. Check coordinate
    # bounds before comparing codes so packed-coordinate carries never wrap.
    offsets = [(x, y, z) for x in (-1, 0, 1) for y in (-1, 0, 1)
               for z in (-1, 0, 1) if (x, y, z) > (0, 0, 0)]
    neighbors = keys[:, None, :] + keys.new_tensor(offsets)
    valid = ((neighbors >= -_OFFSET) & (neighbors < _OFFSET)).all(dim=2)
    query = _codes(neighbors)
    at = torch.searchsorted(codes, query.reshape(-1)).reshape(n, -1).clamp(max=n-1)
    valid &= codes[at] == query
    vertices = torch.arange(n, device=keys.device)
    source = vertices[:, None].expand_as(at)[valid]
    target = at[valid]
    labels = vertices
    for _ in range(n+1):
        left, right = labels[source], labels[target]
        high, low = torch.maximum(left, right), torch.minimum(left, right)
        parents = labels.clone()
        parents.scatter_reduce_(0, high, low, reduce='amin', include_self=True)
        parents = parents[parents]
        parents = parents[parents]
        if torch.equal(parents, labels):
            counts = torch.bincount(parents, minlength=n)
            return keys[counts[parents] >= minimum_voxels]
        labels = parents
    raise RuntimeError('GPU area opening did not converge')


def triangle_slab_radii_tensor(triangles, lows, highs, chunk_size=32768):
    """Exact triangle/slab intersections; all vertex/edge reductions on device."""
    radii2 = torch.zeros_like(lows)
    present = torch.zeros_like(lows, dtype=torch.bool)
    for chunk in triangles.split(chunk_size):
        z = chunk[:, :, 2, None]
        inside = (z >= lows) & (z <= highs)
        r2 = chunk[:, :, :2].square().sum(dim=2)[:, :, None]
        radii2 = torch.maximum(radii2, torch.where(inside, r2, 0.).amax(dim=(0, 1)))
        hit = (z.amax(dim=1) >= lows) & (z.amin(dim=1) <= highs)
        present |= hit.any(dim=0)
        a, b = chunk, chunk[:, [1, 2, 0], :]
        az, bz = a[:, :, 2, None], b[:, :, 2, None]
        dz = bz-az
        nonparallel = dz.abs() > 1e-12
        denominator = torch.where(nonparallel, dz, 1.)
        for planes in (lows, highs):
            crosses = (torch.minimum(az, bz) <= planes) & (torch.maximum(az, bz) >= planes) & nonparallel
            fraction = (planes-az)/denominator
            x = a[:, :, 0, None] + fraction*(b[:, :, 0, None]-a[:, :, 0, None])
            y = a[:, :, 1, None] + fraction*(b[:, :, 1, None]-a[:, :, 1, None])
            value = torch.where(crosses, x.square()+y.square(), 0.).amax(dim=(0, 1))
            radii2 = torch.maximum(radii2, value)
    return radii2.sqrt(), present


class TorchGeometryHeightCircles(GeometryHeightCircles):
    backend = 'torch'

    def __init__(self, kin, geometry, resolution=.05, margin=.01, max_radius=.50, *, device,
                 fixed_radius=None, center_offset_xy=(0., 0.)):
        super().__init__(kin, geometry, resolution, margin, max_radius,
            fixed_radius=fixed_radius, center_offset_xy=center_offset_xy)
        self.device = _device(device)
        # Public mesh files are parsed once. Vertex transforms, slab clipping
        # and circle reductions subsequently use CUDA; only small FK matrices
        # and public61 metadata cross from the existing CPU kinematics module.
        triangles = [v[f] for _, v, f in self.geometry]
        self._triangles = torch.as_tensor(np.concatenate(triangles), device=self.device, dtype=torch.float64)
        self._links = torch.repeat_interleave(torch.arange(len(triangles), device=self.device),
            torch.tensor([len(t) for t in triangles], device=self.device))

    @torch.no_grad()
    def _compute_radii(self, transforms):
        matrices = torch.as_tensor(np.asarray(transforms), dtype=torch.float64, device=self.device)
        selected = matrices[self._links]
        triangles = self._triangles @ selected[:, :3, :3].transpose(1, 2) + selected[:, None, :3, 3]
        z = triangles[:, :, 2]
        limits = torch.stack((z.amin()-self.motion_allowance, z.amax()+self.motion_allowance))
        lo, hi = torch.floor(limits/self.resolution).to(torch.int64).cpu().tolist()
        layers = torch.arange(lo, hi+1, device=self.device, dtype=torch.float64)
        lows = layers*self.resolution-self.motion_allowance
        highs = (layers+1)*self.resolution+self.motion_allowance
        if self.fixed_radius is not None:
            present = torch.zeros_like(layers, dtype=torch.bool)
            for chunk in z.split(32768):
                present |= ((chunk.amax(1)[:, None] >= lows)
                    & (chunk.amin(1)[:, None] <= highs)).any(0)
            values = torch.stack((layers[present], torch.full_like(layers[present], self.fixed_radius)), dim=1)
            return {int(k):float(v) for k, v in values.cpu().tolist()}
        triangles = triangles.clone()
        triangles[:, :, :2] -= torch.as_tensor(self.center_offset_xy, device=self.device)
        radii, present = triangle_slab_radii_tensor(triangles,
            lows, highs)
        capped = (radii[present]+self.margin+self.motion_allowance).clamp_max(self.max_radius)
        values = torch.stack((layers[present], capped), dim=1)
        return {int(k):float(v) for k, v in values.cpu().tolist()}


class TorchLayeredBEV:
    backend = 'torch'

    def __init__(self, *, device, minimum_component_voxels=8, floor_clearance_m=.04):
        self.device = _device(device)
        self.minimum_component_voxels = int(minimum_component_voxels)
        self.floor_clearance_m = float(floor_clearance_m)
        self._cache_key = None
        self.cleaned = torch.empty((0, 3), dtype=torch.int64, device=self.device)
        self._kernels = {}
        self.report = {}

    def _check(self, keys, states, zmax, resolution_xyz, grid):
        size = np.asarray(resolution_xyz, float)
        if size.shape != (3,) or not np.allclose(size, grid.config.resolution) or not np.allclose(size, size[0]):
            raise ValueError('Layered BEV requires identical isotropic voxel and BEV resolution')
        if any(x.device != self.device for x in (keys, states, zmax)):
            raise ValueError('GPU postprocessing requires geometry on its allocated device')
        return float(size[0])

    def _cells(self, keys, size, grid):
        # Match the reference's floating-point cell conversion at negative
        # coordinates and the finite grid boundary, rather than assuming an
        # integer origin for every caller.
        origin = torch.as_tensor(grid.origin, dtype=torch.float64, device=self.device)
        return torch.floor(((keys[:, :2]+.5)*size-origin)/grid.config.resolution).to(torch.int64)

    @staticmethod
    def _inside(cells, grid):
        return ((cells >= 0) & (cells < grid.config.cells)).all(dim=1)

    def _disk(self, radius, size):
        key = (float(radius), size)
        if key not in self._kernels:
            if len(self._kernels) >= 128:
                self._kernels.pop(next(iter(self._kernels)))
            effective = radius+math.sqrt(2)*size
            half = math.ceil(effective/size)
            axis = torch.arange(-half, half+1, dtype=torch.float64, device=self.device)
            yy, xx = torch.meshgrid(axis, axis, indexing='ij')
            disk = ((xx.square()+yy.square()).sqrt()*size <= effective).to(torch.float32)
            self._kernels[key] = disk[None, None]
        return self._kernels[key]

    def _project_tensor(self, keys, states, zmax, size, grid, radii, revision):
        cache_key = (revision, len(keys))
        if cache_key != self._cache_key:
            top = torch.minimum((keys[:, 2]+1)*size,
                torch.where(torch.isfinite(zmax), zmax, (keys[:, 2]+1)*size))
            source = keys[(states == 2) & (top > self.floor_clearance_m)]
            self._source_count = len(source)
            self.cleaned = area_opening_tensor(source, self.minimum_component_voxels)
            self._cache_key = cache_key
        result = torch.zeros(grid.grid.shape, dtype=torch.bool, device=self.device)
        for layer, radius in radii.items():
            cells = self._cells(self.cleaned[self.cleaned[:, 2] == layer], size, grid)
            cells = cells[self._inside(cells, grid)]
            if not len(cells):
                continue
            if radius == 0.:
                result[cells[:, 1], cells[:, 0]] = True
                continue
            padding = math.ceil(radius/size)+2
            bounds = torch.stack(((cells.amin(dim=0)-padding).clamp(min=0),
                (cells.amax(dim=0)+padding+1).clamp(max=grid.config.cells))).cpu().tolist()
            (x0, y0), (x1, y1) = bounds
            plane = torch.zeros((y1-y0, x1-x0), dtype=torch.float32, device=self.device)
            plane[cells[:, 1]-y0, cells[:, 0]-x0] = 1.
            disk = self._disk(float(radius), size)
            grown = functional.conv2d(plane[None, None], disk, padding=disk.shape[-1]//2)[0, 0] > .5
            result[y0:y1, x0:x1] |= grown
        border = int(math.ceil(max(radii.values(), default=0.)/size))
        if border:
            result[:border] = True; result[-border:] = True
            result[:, :border] = True; result[:, -border:] = True
        self.report = dict(backend='torch', device=str(self.device),
            geometry_source='immutable device voxel snapshot',
            denoising='3D 26-neighbor morphological area opening',
            minimum_component_voxels=self.minimum_component_voxels,
            occupied_voxels_before=self._source_count, occupied_voxels_after=len(self.cleaned),
            removed_voxels=self._source_count-len(self.cleaned),
            obstacle_cells=int(result.sum()), preinflated=True, second_inflation=False,
            projection=('denoised occupancy without robot dilation' if max(radii.values(),default=0.)==0.
                else 'union of per-height body-circle dilations'),
            legacy_inflation_m=max(radii.values(),default=0.))
        return result

    @torch.no_grad()
    def project(self, keys, states, zmin, zmax, resolution_xyz, grid, radii, revision):
        began = time.perf_counter()
        size = self._check(keys, states, zmax, resolution_xyz, grid)
        result = self._project_tensor(keys, states, zmax, size, grid, radii, revision).cpu().numpy()
        self.report['compute_seconds'] = time.perf_counter()-began
        return result

    def _raw_tensor(self,geometry,resolution_xyz,grid,high,pose):
        keys, states, zmin, zmax = geometry
        size = self._check(keys, states, zmax, resolution_xyz, grid)
        bottom = keys[:, 2]*size; top = bottom+size
        observed_low = torch.maximum(bottom, torch.where(torch.isfinite(zmin), zmin, bottom))
        observed_high = torch.minimum(top, torch.where(torch.isfinite(zmax), zmax, top))
        raw = torch.zeros(grid.grid.shape, dtype=torch.uint8, device=self.device)
        for selection, value in (((states == 1) & (top > self.floor_clearance_m) & (bottom < high), 1),
                ((states == 2) & (observed_high > self.floor_clearance_m) & (observed_low < high), 2)):
            cells = self._cells(keys[selection], size, grid)
            cells = cells[self._inside(cells, grid)]
            raw[cells[:, 1], cells[:, 0]] = value
        # Preserve the reference's small observed-free self footprint without
        # overwriting measured obstacles. This operation also stays on GPU.
        center = torch.as_tensor(np.asarray(pose)[:2], dtype=torch.float64, device=self.device)
        origin = torch.as_tensor(grid.origin, dtype=torch.float64, device=self.device)
        cell = torch.floor((center-origin)/size).to(torch.int64)
        radius = int(math.ceil(grid.config.robot_radius/size))
        axis = torch.arange(-radius, radius+1, device=self.device)
        yy, xx = torch.meshgrid(axis, axis, indexing='ij')
        cells = torch.stack((xx.flatten(), yy.flatten()), dim=1)+cell
        keep = self._inside(cells, grid) & ((((cells+.5)*size+origin-center).square().sum(dim=1)).sqrt() <= grid.config.robot_radius)
        cells = cells[keep]
        cells = cells[raw[cells[:, 1], cells[:, 0]] == 0]
        raw[cells[:, 1], cells[:, 0]] = 1
        return raw

    @torch.no_grad()
    def project_raw_map(self,geometry,resolution_xyz,grid,pose,high=1.4):
        """Semantic occupancy only; full-body collision stays in cuRobo."""
        began=time.perf_counter()
        raw=self._raw_tensor(geometry,resolution_xyz,grid,high,pose).cpu().numpy()
        self.report=dict(backend='torch',device=str(self.device),projection='semantic occupancy only',
            collision_authority='curobo_v2',extra_padding_m=0.,height_range_m=[self.floor_clearance_m,high],
            compute_seconds=time.perf_counter()-began)
        return raw

    @torch.no_grad()
    def project_maps(self, geometry, resolution_xyz, grid, radii, revision, pose):
        """Return raw and preinflated maps for archived legacy configurations."""
        began=time.perf_counter()
        keys,states,zmin,zmax=geometry
        size=self._check(keys,states,zmax,resolution_xyz,grid)
        high=max((k+1)*size for k in radii)
        raw=self._raw_tensor(geometry,resolution_xyz,grid,high,pose)
        blocked = self._project_tensor(keys, states, zmax, size, grid, radii, revision)
        navigation = torch.where(raw == 1, 1, 0).to(torch.uint8)
        navigation[blocked] = 2
        maps = torch.stack((raw, navigation)).cpu().numpy()
        self.report['compute_seconds'] = time.perf_counter()-began
        return maps[0], maps[1]

"""Compatibility exports; implementation belongs to its benchmark package."""
_COMPAT_EXPORTS = {'TorchBodyHeightCircles': 'mobilerua.perception.mapping.torch_layered_bev'}
def __getattr__(name):
    from importlib import import_module
    if name not in _COMPAT_EXPORTS:
        raise AttributeError(name)
    return getattr(import_module(_COMPAT_EXPORTS[name]), name)
