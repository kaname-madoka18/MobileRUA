"""Height-dependent configuration space from public robot triangles and observed voxels.

The navigation profile may use a fixed circle at the chassis centre. Legacy
geometric profiles cover each triangle/slab intersection. Noise removal is a
3-D morphological area opening: remove small connected components without
eroding thin observed walls, table tops, or chair legs.
"""
from __future__ import annotations

import math
import time
import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree


def public_body_geometry(visual_geometry, urdf_path, metadata=None):
    """Include collision meshes and camera housing omitted by the self renderer."""
    from pathlib import Path
    import xml.etree.ElementTree as ET
    from mobilerua.perception.b1k.common.self_visibility import _obj
    from mobilerua.robots.r1_pro.common.kinematics import _rpy
    path=Path(urdf_path)
    report={'urdf':str(path),'available_collision_meshes':[],'unavailable_collision_meshes':[],
            'includes_camera_housing':True}
    parts={item[0]:[(np.asarray(item[1]),np.asarray(item[2]))] for item in visual_geometry}
    for link in ET.parse(path).getroot().findall('link'):
        name=link.get('name')
        nodes=list(link.findall('collision'))
        if name not in parts:nodes+=list(link.findall('visual'))
        for node in nodes:
            mesh=node.find('geometry/mesh')
            if mesh is None:
                raise ValueError('Body profile requires explicit public triangle geometry')
            source=path.parent/mesh.get('filename')
            if node.tag=='collision' and not source.is_file():
                report['unavailable_collision_meshes'].append(str(source));continue
            vertices,faces=_obj(source)
            if node.tag=='collision':report['available_collision_meshes'].append(str(source))
            vertices=vertices*np.fromstring(mesh.get('scale','1 1 1'),sep=' ')
            origin=node.find('origin')
            if origin is not None:
                vertices=vertices@_rpy(np.fromstring(origin.get('rpy','0 0 0'),sep=' ')).T+np.fromstring(origin.get('xyz','0 0 0'),sep=' ')
            parts.setdefault(name,[]).append((vertices,faces))
    result=[]
    for name,pieces in parts.items():
        vertices=[];faces=[];offset=0
        for v,f in pieces:vertices.append(v);faces.append(f+offset);offset+=len(v)
        result.append((name,np.concatenate(vertices),np.concatenate(faces)))
    if metadata is not None:metadata.update(report)
    return result


def area_opening(keys, minimum_voxels=8):
    keys = np.unique(np.asarray(keys, np.int64).reshape(-1, 3), axis=0)
    if not isinstance(minimum_voxels, (int, np.integer)) or minimum_voxels < 1:
        raise ValueError('Area opening requires a positive integer voxel count')
    if len(keys) < minimum_voxels:
        return keys[:0]
    if minimum_voxels == 1:
        return keys
    # Exact 26-neighbor connectivity; sparse coordinates avoid allocating a
    # huge 3-D bounding box when separate rooms are far apart.
    pairs = cKDTree(keys).query_pairs(1.001, p=np.inf, output_type='ndarray')
    graph = coo_matrix((np.ones(len(pairs), np.uint8), (pairs[:, 0], pairs[:, 1])),
                       shape=(len(keys), len(keys)))
    _, labels = connected_components(graph, directed=False)
    sizes = np.bincount(labels)
    return keys[sizes[labels] >= minimum_voxels]


def triangle_slab_radius(triangles, low, high):
    """Exact maximum XY radius over triangle pieces intersecting a Z slab."""
    t = np.asarray(triangles, float).reshape(-1, 3, 3)
    hit = (t[:, :, 2].max(1) >= low) & (t[:, :, 2].min(1) <= high)
    t = t[hit]
    if not len(t):
        return None
    vertices = t.reshape(-1, 3)
    inside = (vertices[:, 2] >= low) & (vertices[:, 2] <= high)
    radius2 = float(np.square(vertices[inside, :2]).sum(1).max(initial=0.))
    a = t[:, [0, 1, 2]].reshape(-1, 3)
    b = t[:, [1, 2, 0]].reshape(-1, 3)
    dz = b[:, 2] - a[:, 2]
    for z in (low, high):
        crosses = (np.minimum(a[:, 2], b[:, 2]) <= z) & (np.maximum(a[:, 2], b[:, 2]) >= z) & (abs(dz) > 1e-12)
        aa, bb = a[crosses], b[crosses]
        fraction = (z-aa[:, 2]) / dz[crosses]
        xy = aa[:, :2] + fraction[:, None] * (bb[:, :2]-aa[:, :2])
        radius2 = max(radius2, float(np.square(xy).sum(1).max(initial=0.)))
    return math.sqrt(radius2)


class GeometryHeightCircles:
    def __init__(self, kin, geometry, resolution=.05, margin=.01, max_radius=.50,
                 *, fixed_radius=None, center_offset_xy=(0., 0.)):
        if resolution <= 0 or margin < 0 or not np.isfinite(max_radius) or max_radius < 0:
            raise ValueError('Invalid body slice resolution or margin')
        self.kin, self.geometry = kin, [(x[0], np.asarray(x[1]), np.asarray(x[2])) for x in geometry]
        self.resolution, self.margin = float(resolution), float(margin)
        self.max_radius = float(max_radius)
        if fixed_radius is not None and (not np.isfinite(fixed_radius) or fixed_radius < 0):
            raise ValueError('Fixed navigation radius must be finite and nonnegative')
        self.fixed_radius = None if fixed_radius is None else float(fixed_radius)
        self.center_offset_xy = np.asarray(center_offset_xy, float)
        if self.center_offset_xy.shape != (2,) or not np.isfinite(self.center_offset_xy).all():
            raise ValueError('Invalid body-circle centre offset')
        self._key = None
        self.motion_allowance = .005
        self._transforms = None
        self._link_radii = [float(np.linalg.norm(x[1],axis=1).max()) for x in self.geometry]
        self.radii = {}
        self.report = {}

    def update(self, joint_positions, *, posture_key):
        qm = dict(joint_positions)
        key = bytes(posture_key)
        if key == self._key:
            return self.radii
        began = time.perf_counter()
        names=[name for name,_,_ in self.geometry]
        transforms=(self.kin.fk_many(names,qm) if hasattr(self.kin,'fk_many')
            else [self.kin.fk(name,qm) for name in names])
        if self._transforms is not None:
            displacement=max(float(np.linalg.norm(a[:3,3]-b[:3,3])+
                np.linalg.norm(a[:3,:3]-b[:3,:3],ord=2)*r)
                for a,b,r in zip(transforms,self._transforms,self._link_radii))
            if displacement<=self.motion_allowance:
                return self.radii
        radii = self._compute_radii(transforms)
        if not radii:
            raise ValueError('Public robot geometry produced no height circles')
        self.radii, self._key, self._transforms = radii, key, transforms
        self.report = dict(source=('fixed XY radius; height bands from public URDF triangles and joint FK'
            if self.fixed_radius is not None else 'available public URDF body triangles and measured joint FK'),
            backend=getattr(self, 'backend', 'numpy'), device=str(getattr(self, 'device', 'cpu')),
            circle_center=('chassis footprint AABB centre' if np.any(self.center_offset_xy) else 'robot base XY origin'),
            center_offset_base_xy_m=self.center_offset_xy.tolist(), resolution_m=self.resolution,
            radius_mode='fixed' if self.fixed_radius is not None else 'geometry', fixed_radius_m=self.fixed_radius,
            margin_m=0. if self.fixed_radius is not None else self.margin,
            height_radii_m={str(k):v for k,v in sorted(radii.items())},
            radius_cap_m=self.fixed_radius if self.fixed_radius is not None else self.max_radius,
            cached_posture_motion_bound_m=self.motion_allowance,
            maximum_radius_m=max(radii.values()), posture_sha256=__import__('hashlib').sha256(key).hexdigest(),
            compute_seconds=time.perf_counter()-began)
        return radii

    def _compute_radii(self, transforms):
        radii = {}
        for (name, vertices, faces),transform in zip(self.geometry,transforms):
            points = vertices @ transform[:3, :3].T + transform[:3, 3]
            triangles = points[faces]
            lo, hi = int(np.floor((points[:,2].min()-self.motion_allowance)/self.resolution)), int(np.floor((points[:,2].max()+self.motion_allowance)/self.resolution))
            if self.fixed_radius is not None:
                zlow, zhigh = triangles[:, :, 2].min(1), triangles[:, :, 2].max(1)
                for layer in range(lo, hi+1):
                    if ((zhigh >= layer*self.resolution-self.motion_allowance)
                            & (zlow <= (layer+1)*self.resolution+self.motion_allowance)).any():
                        radii[layer] = self.fixed_radius
                continue
            triangles = triangles.copy()
            triangles[:, :, :2] -= self.center_offset_xy
            for layer in range(lo, hi+1):
                radius = triangle_slab_radius(triangles, layer*self.resolution-self.motion_allowance,
                    (layer+1)*self.resolution+self.motion_allowance)
                if radius is not None:
                    radii[layer] = min(self.max_radius,
                        max(radii.get(layer, 0.), radius+self.margin+self.motion_allowance))
        return radii


class LayeredBEV:
    def __init__(self, *, minimum_component_voxels=8, floor_clearance_m=.04):
        self.minimum_component_voxels = int(minimum_component_voxels)
        self.floor_clearance_m = float(floor_clearance_m)
        self._cache_key = None
        self.cleaned = np.empty((0, 3), np.int64)
        self.report = {}

    def project(self, keys, states, zmin, zmax, resolution_xyz, grid, radii, revision):
        began = time.perf_counter()
        size = np.asarray(resolution_xyz, float)
        if size.shape != (3,) or not np.allclose(size, grid.config.resolution) or not np.allclose(size, size[0]):
            raise ValueError('Layered BEV requires identical isotropic voxel and BEV resolution')
        keys, states = np.asarray(keys, np.int64), np.asarray(states)
        dz = size[2]
        occupied = states == 2
        # Height observations distinguish floor samples from obstacles sharing
        # the first 5cm voxel. Never inflate the observed floor into a wall.
        top = np.minimum((keys[:, 2]+1)*dz, np.where(np.isfinite(zmax), zmax, (keys[:, 2]+1)*dz))
        occupied &= top > self.floor_clearance_m
        cache_key = (revision, len(keys), int(occupied.sum()))
        if cache_key != self._cache_key:
            source = keys[occupied]
            self.cleaned = area_opening(source, self.minimum_component_voxels)
            self._source_count = len(source)
            self._cache_key = cache_key
        result = np.zeros_like(grid.grid, dtype=bool)
        for layer in np.unique(self.cleaned[:, 2]):
            radius = radii.get(int(layer))
            if radius is None:
                continue
            points = (self.cleaned[self.cleaned[:, 2] == layer]+.5)*size
            cells = grid.cells(points);cells = cells[grid.inside(cells)]
            if not len(cells):
                continue
            if radius == 0.:
                # cuRobo owns robot geometry and collision constraints. Zero
                # means no dilation, including the legacy cell-diagonal pad.
                result[cells[:, 1], cells[:, 0]] = True
                continue
            lo = np.maximum(cells.min(0)-math.ceil(radius/size[0])-2, 0)
            hi = np.minimum(cells.max(0)+math.ceil(radius/size[0])+3, grid.config.cells)
            plane = np.zeros(tuple((hi-lo)[::-1]), bool)
            plane[cells[:, 1]-lo[1], cells[:, 0]-lo[0]] = True
            # Cover the occupied square and every base position in a free
            # candidate square, rather than checking mathematical centers only.
            effective = radius + math.sqrt(2)*size[0]
            grown = ndimage.distance_transform_edt(~plane)*size[0] <= effective
            result[lo[1]:hi[1], lo[0]:hi[0]] |= grown
        # A full robot circle must also remain inside the finite map extent.
        border = int(math.ceil(max(radii.values(), default=0.)/size[0]))
        if border:
            result[:border] = True;result[-border:] = True
            result[:, :border] = True;result[:, -border:] = True
        self.report = dict(denoising='3D 26-neighbor morphological area opening',
            minimum_component_voxels=self.minimum_component_voxels,
            occupied_voxels_before=self._source_count, occupied_voxels_after=len(self.cleaned),
            removed_voxels=self._source_count-len(self.cleaned),
            obstacle_cells=int(result.sum()), preinflated=True, second_inflation=False,
            projection=('denoised occupancy without robot dilation' if max(radii.values(),default=0.)==0.
                else 'union of per-height body-circle dilations'),
            legacy_inflation_m=max(radii.values(),default=0.),compute_seconds=time.perf_counter()-began)
        return result

"""Compatibility exports; implementation belongs to its benchmark package."""
_COMPAT_EXPORTS = {'BodyHeightCircles': 'mobilerua.perception.mapping.layered_bev'}
def __getattr__(name):
    from importlib import import_module
    if name not in _COMPAT_EXPORTS:
        raise AttributeError(name)
    return getattr(import_module(_COMPAT_EXPORTS[name]), name)
