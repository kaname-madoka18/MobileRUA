"""CUDA-resident sparse voxel geometry, with immutable CPU reader snapshots.

Only the fusion owner accesses tensors. Controllers use sorted NumPy snapshots;
they never synchronize a CUDA stream or mutate a live fusion map. Python metadata
is limited to capture records and semantic labels. Geometry and provenance use
batched tensors, including conservative free/occupied conflict resolution.
"""
from collections.abc import Mapping
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np

from mobilerua.perception.mapping.common.voxel_map import VoxelMap

_OFFSET = 1 << 20
_MASK = (1 << 21)-1
_KINDS = ('ray_free', 'surface', 'visible_clear', 'semantic_surface')


def _managed_allocation_uuid(physical_index):
    """Keep the host allocation separate from NVML's isolated numbering."""
    path = os.environ.get('SIM_TASK_MANIFEST')
    if not path:
        return None
    try:
        allocation = json.loads(Path(path).read_text())
        if (allocation['run_id'] != os.environ.get('SIM_RUN_ID')
                or allocation['invocation_id'] != os.environ.get('INVOCATION_ID')
                or not allocation['invocation_id']
                or int(allocation['physical_gpu']) != physical_index):
            raise ValueError('Managed GPU allocation identity does not match this process')
        uuid = allocation['gpu_uuid']
        if not isinstance(uuid, str) or not uuid.startswith('GPU-') or ',' in uuid:
            raise ValueError('Invalid managed GPU UUID')
    except (OSError, KeyError, TypeError, json.JSONDecodeError) as error:
        raise ValueError('Cannot verify managed GPU allocation') from error
    return uuid


def cuda_device_for_physical(physical_index):
    """Resolve a physical allocation without assuming cuda:0 means GPU zero."""
    index = int(physical_index)
    visible = os.environ.get('CUDA_VISIBLE_DEVICES')
    if visible is not None:
        devices = [item.strip() for item in visible.split(',') if item.strip()]
        token = str(index)
        if any(item.startswith('GPU-') for item in devices):
            rows = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid',
                '--format=csv,noheader,nounits'], text=True, timeout=10)
            identities = {}
            for row in rows.splitlines():
                fields = [field.strip() for field in row.split(',')]
                if len(fields) == 2 and fields[0].isdigit() and fields[1].startswith('GPU-'):
                    identities[int(fields[0])] = fields[1]
            # DevicePolicy=closed can renumber the host's GPU 1 as NVML 0.
            # The launch manifest retains the independently checked host UUID.
            uuid = _managed_allocation_uuid(index) or identities.get(index)
            if uuid not in identities.values():
                raise ValueError('Allocated GPU is not in CUDA_VISIBLE_DEVICES or visible to NVML')
            matching = [item for item in devices if item.startswith('GPU-') and uuid
                and uuid.startswith(item)
                and sum(value.startswith(item) for value in identities.values()) == 1]
            token = matching[0] if len(matching) == 1 else None
        if token not in devices:
            raise ValueError('Allocated physical fusion GPU is not in CUDA_VISIBLE_DEVICES')
        index = devices.index(token)
    return f'cuda:{index}'


def cuda_visibility_for_child(physical_index):
    """Select a verified parent-visible token without remasking by host index."""
    visible = os.environ.get('CUDA_VISIBLE_DEVICES')
    if visible is None and os.environ.get('SIM_TASK_MANIFEST'):
        raise ValueError('Managed GPU child requires CUDA_VISIBLE_DEVICES')
    logical = int(cuda_device_for_physical(physical_index).split(':')[1])
    if visible is None:
        return str(int(physical_index))
    devices = [item.strip() for item in visible.split(',') if item.strip()]
    return devices[logical]


def gpu_selector_for_physical(physical_index):
    """Use the managed UUID for NVML queries that may renumber host devices."""
    index = int(physical_index)
    return _managed_allocation_uuid(index) or str(index)


def _decode(codes):
    codes = np.asarray(codes, np.int64)
    return np.column_stack(((codes >> 42)-_OFFSET,
                            ((codes >> 21) & _MASK)-_OFFSET,
                            (codes & _MASK)-_OFFSET))


def _encode_numpy(keys):
    keys = np.asarray(keys, np.int64).reshape(-1, 3)
    inside = ((keys >= -_OFFSET) & (keys < _OFFSET)).all(axis=1)
    shifted = keys+_OFFSET
    return (shifted[:, 0] << 42) | (shifted[:, 1] << 21) | shifted[:, 2], inside


class _Records(Mapping):
    """Compatibility view: materialize a dictionary only for requested rows."""
    def __init__(self, reader):self.reader = reader
    def __len__(self):
        count=getattr(self.reader.data,'row_count',None)
        return count if count is not None else len(self.reader.data['code'])
    def __iter__(self):return map(tuple, self.reader.data['keys'].tolist())
    def __getitem__(self, key):
        r = self.reader;codes, valid = _encode_numpy([key]);i = np.searchsorted(r.data['code'], codes[0])
        if not valid[0] or i == len(self) or r.data['code'][i] != codes[0]:raise KeyError(key)
        d = r.data;cid = int(d['cid'][i]);uid = int(d['uid'][i])
        known_capture=0 <= cid < len(r.capture_names)
        item = dict(point=d['point'][i].tolist(),state=int(d['state'][i]),
                    capture_id=r.capture_names[cid] if known_capture else None,
                    step=int(d['step'][i]) if known_capture else -1,
                    semantics=dict(r.labels.get(uid, {})),sources=[])
        for source, kind in zip(d['sources'][i], d['skind'][i]):
            if source >= 0:
                name = r.capture_names[int(source)]
                item['sources'].append(dict(capture_id=name,step=int(r.captures[name]['step']),kind=_KINDS[int(kind)]))
        if np.isfinite(d['low'][i]):item['surface_z_min'] = float(d['low'][i])
        if np.isfinite(d['high'][i]):item['surface_z_max'] = float(d['high'][i])
        return item


class LazyVoxelData(Mapping):
    """Exact immutable reader metadata; transfer a field only if it is queried.

    GPU navigation uses device_geometry and the small precomputed BEVs. Keeping
    all provenance arrays on device avoids downloading hundreds of MB per map.
    Queries retain the complete old API and materialize their own reader copy.
    """
    def __init__(self,tensors):
        self.tensors=tensors;self.row_count=len(tensors['code']);self.cache={}
        self.downloaded_bytes=0

    def __iter__(self):return iter((*self.tensors,'keys'))
    def __len__(self):return len(self.tensors)+1
    def __getitem__(self,key):
        if key not in self.cache:
            if key=='keys':self.cache[key]=_decode(self['code'])
            else:
                value=self.tensors[key].detach().cpu().numpy().copy()
                self.downloaded_bytes+=value.nbytes
                self.cache[key]=value.astype(np.uint8) if key=='state' else value
        return self.cache[key]


class FrozenVoxelMap(VoxelMap):
    """Stable reader identity for navigation/semantic consumers, CPU arrays only."""
    def __init__(self, resolution=.05, **kwargs):
        super().__init__(resolution, **kwargs)
        self.data = dict(code=np.empty(0,np.int64),keys=np.empty((0,3),np.int64),
                         state=np.empty(0,np.uint8),low=np.empty(0),high=np.empty(0))
        self.capture_names = ();self.labels = {}
        self._device_geometry = None
        self._device_geometry_ready = None

    def adopt(self, snapshot):
        self.data = snapshot['data'];self.captures = snapshot['captures']
        self.capture_names = snapshot['capture_names'];self.labels = snapshot['labels']
        self.frusta = snapshot['frusta'];self.total_stats = snapshot['total_stats']
        self.last_stats = snapshot['last_stats'];self.last_cleared_keys = snapshot['last_cleared_keys']
        self._device_geometry = snapshot.get('device_geometry')
        self._device_geometry_ready = snapshot.get('device_geometry_ready')
        self.voxels = _Records(self)

    def query_occupied(self, points):return self._states(points) == 2

    def _states(self, points):
        p = np.asarray(points, float).reshape(-1,3);states = np.zeros(len(p),np.uint8)
        good = np.flatnonzero(np.isfinite(p).all(axis=1))
        if len(good) and len(self.data['code']):
            codes, valid = _encode_numpy(self.keys(p[good]));at = np.searchsorted(self.data['code'],codes)
            at = np.minimum(at,len(self.data['code'])-1)
            match = valid & (self.data['code'][at] == codes)
            states[good[match]] = self.data['state'][at[match]]
        return states

    def query(self, points):
        p = np.asarray(points,float).reshape(-1,3);states = self._states(p)
        pending = np.isfinite(p).all(axis=1) & (states == 0)
        states[pending] = self._frustum_free(p[pending],self.frusta).astype(np.uint8)
        return states

    def occupied_points(self):return self.centers(self.data['keys'][self.data['state']==2])

    def geometry_arrays(self):
        return self.data['keys'],self.data['state'],self.data['low'],self.data['high']

    def geometry_tensors(self, *, device=None):
        """Immutable CUDA reader copy; never exposes the fusion owner's rows."""
        if self._device_geometry is None:
            if device is not None and not len(self.data['code']) and not self.captures:
                import torch
                return (torch.empty((0,3),dtype=torch.int64,device=device),
                    torch.empty(0,dtype=torch.int64,device=device),
                    torch.empty(0,dtype=torch.float64,device=device),
                    torch.empty(0,dtype=torch.float64,device=device))
            raise RuntimeError('Device voxel snapshot was not published for GPU navigation')
        if self._device_geometry_ready is not None:
            import torch
            torch.cuda.current_stream(self._device_geometry[0].device).wait_event(self._device_geometry_ready)
        return self._device_geometry


class TorchVoxelMap(VoxelMap):
    def __init__(self, resolution=.05, *, device, **kwargs):
        import torch
        super().__init__(resolution, **kwargs)
        self.torch = torch;self.device = torch.device(device)
        if self.device.type == 'cuda' and not torch.cuda.is_available():
            raise RuntimeError('CUDA voxel fusion was requested but CUDA is unavailable')
        self.rows = self._empty(0);self.collisions = self._empty(0)
        self.capture_names = [];self.capture_indices = {};self.labels = {};self.own_labels = {}
        self.next_uid = 0;self.reader = FrozenVoxelMap(resolution, **kwargs)
        self.dims = self._tensor(self.resolution_xyz)
        self._capsules = self._base = None;self._cpu_filter = None
        self.last_timings={}

    def _tensor(self, value, dtype=None):
        if isinstance(value,(list,tuple)):
            value=np.asarray(value)
        return self.torch.as_tensor(value,device=self.device,dtype=dtype or self.torch.float64)

    def _empty(self, n):
        t = self.torch
        shapes = dict(code=(),state=(),step=(),cid=(),kind=(),uid=(),point=(3,),
                      low=(),high=(),own_low=(),own_high=(),sources=(8,),skind=(8,))
        floats = {'point','low','high','own_low','own_high'}
        return {k:t.full((n,*shape),float('nan') if k in floats else -1,
                        dtype=t.float64 if k in floats else t.int64,device=self.device)
                for k,shape in shapes.items()}

    def _select(self, rows, indices):return {k:v[indices] for k,v in rows.items()}
    def _cat(self, a, b):return {k:self.torch.cat((a[k],b[k])) for k in a}

    def _encode(self, keys):
        t = self.torch;keys = t.as_tensor(keys,device=self.device,dtype=t.int64).reshape(-1,3)
        if bool(((keys < -_OFFSET) | (keys >= _OFFSET)).any()):raise ValueError('Voxel coordinate exceeds signed 21-bit extent')
        k = keys+_OFFSET
        return (k[:,0] << 42) | (k[:,1] << 21) | k[:,2]

    def _keys_gpu(self, points):return self.torch.floor(points/self.dims).to(self.torch.int64)

    def _lookup(self, codes):
        t = self.torch
        if not len(self.rows['code']):return t.zeros_like(codes),t.zeros_like(codes,dtype=t.bool)
        pos = t.searchsorted(self.rows['code'],codes).clamp(max=len(self.rows['code'])-1)
        return pos,self.rows['code'][pos] == codes

    def _capture(self, capture_id, step):
        if capture_id not in self.capture_indices:
            self.capture_indices[capture_id] = len(self.capture_names);self.capture_names.append(capture_id)
            self.captures.setdefault(capture_id,dict(step=int(step)))
        return self.capture_indices[capture_id]

    def _reserve_codes(self,codes):
        """Allocate/merge at most once per RGB-D capture, not once per write kind."""
        t=self.torch;codes=t.unique(codes,sorted=True)
        _,exists=self._lookup(codes)
        extra=codes[~exists]
        if not len(extra):return
        old=self.rows;union=t.sort(t.cat((old['code'],extra))).values
        rows = self._empty(len(union));rows['code'] = union
        old_at = t.searchsorted(union,old['code'])
        for k in rows:
            if k != 'code':rows[k][old_at] = old[k]
        self.rows=rows

    def _write(self, keys, state, capture_id, step, kind):
        t = self.torch;codes = t.unique(self._encode(keys),sorted=True)
        if not len(codes):return 0
        self._reserve_codes(codes)
        rows=self.rows;at=t.searchsorted(rows['code'],codes);prior=rows['state'][at]
        allowed = rows['step'][at] <= int(step)
        if state == 1:
            allowed &= ~((prior == 2) & ((kind == 'ray_free') | (rows['step'][at] == int(step))))
        at = at[allowed]
        if not len(at):return 0
        new = rows['uid'][at] < 0;nnew = int(new.sum())
        rows['uid'][at[new]] = t.arange(self.next_uid,self.next_uid+nnew,device=self.device)
        self.next_uid += nnew
        cid = self._capture(str(capture_id),step);ki = _KINDS.index(kind)
        changed_source = (rows['sources'][at,-1] != cid) | (rows['skind'][at,-1] != ki)
        shift = at[changed_source]
        rows['sources'][shift,:-1] = rows['sources'][shift,1:].clone()
        rows['skind'][shift,:-1] = rows['skind'][shift,1:].clone()
        rows['sources'][shift,-1] = cid;rows['skind'][shift,-1] = ki
        code = rows['code'][at]
        key = t.stack(((code >> 42)-_OFFSET,((code >> 21)&_MASK)-_OFFSET,(code&_MASK)-_OFFSET),dim=1)
        rows['point'][at] = (key+.5)*self.dims
        rows['state'][at] = state;rows['step'][at] = int(step);rows['cid'][at] = cid;rows['kind'][at] = ki
        if self.labels:
            touched = set(rows['uid'][at].cpu().tolist())
            for uid in touched & self.labels.keys():
                if state == 1:self.labels.pop(uid,None);self.own_labels.pop(uid,None)
                else:self.own_labels[uid] = dict(self.labels[uid])
        if state == 1:
            for k in ('low','high','own_low','own_high'):rows[k][at] = float('nan')
            if len(self.collisions['code']):
                keep = ~t.isin(self.collisions['code'],code)
                self.collisions = self._select(self.collisions,keep)
        else:
            rows['own_low'][at] = rows['low'][at];rows['own_high'][at] = rows['high'][at]
        self.rows = rows
        return len(at)

    def _surface_heights(self, points, step):
        t = self.torch;p = self._tensor(points).reshape(-1,3)
        if not len(p):return
        codes, inverse, counts = t.unique(self._encode(self._keys_gpu(p)),sorted=True,return_inverse=True,return_counts=True)
        low = t.full((len(codes),),float('inf'),device=self.device,dtype=t.float64)
        high = -low.clone();total = t.zeros((len(codes),3),device=self.device,dtype=t.float64)
        low.scatter_reduce_(0,inverse,p[:,2],reduce='amin');high.scatter_reduce_(0,inverse,p[:,2],reduce='amax')
        total.index_add_(0,inverse,p);means = total/counts[:,None]
        at, exists = self._lookup(codes);good = exists & (self.rows['state'][at] == 2) & (self.rows['step'][at] <= int(step))
        at = at[good];lo = self.rows['low'][at];hi = self.rows['high'][at]
        self.rows['low'][at] = t.where(t.isnan(lo),low[good],t.minimum(lo,low[good]))
        self.rows['high'][at] = t.where(t.isnan(hi),high[good],t.maximum(hi,high[good]))
        self.rows['own_low'][at] = self.rows['low'][at];self.rows['own_high'][at] = self.rows['high'][at]
        self.rows['point'][at] = means[good]

    def _body_gpu(self, points):
        t = self.torch
        if self._cpu_filter is None:return t.zeros(len(points),dtype=t.bool,device=self.device)
        if self._capsules is None:
            return self._tensor(self._cpu_filter(points.cpu().numpy()),t.bool)
        local = (points-self._base[:3,3])@self._base[:3,:3]
        result = t.zeros(len(points),dtype=t.bool,device=self.device)
        a,b,r = self._capsules;ab = b-a;length = (ab*ab).sum(dim=1).clamp(min=1e-8)
        if not len(r):return result
        bound=(t.maximum(t.linalg.vector_norm(a[:,:2],dim=1),t.linalg.vector_norm(b[:,:2],dim=1))+r).amax()
        near = t.nonzero(t.linalg.vector_norm(local[:,:2],dim=1) <= bound).flatten()
        for start in range(0,len(near),32768):
            at = near[start:start+32768];delta = local[at,None,:]-a
            f = ((delta*ab).sum(dim=2)/length).clamp(0,1)
            result[at] = (((delta-f[:,:,None]*ab)**2).sum(dim=2) <= r*r).any(dim=1)
        return result

    def update(self, depth, intrinsic, map_from_camera, *, capture_id, step,
               confidence=None, self_filter=None, pixel_mask=None, body_capsules=None, map_from_base=None):
        t = self.torch;capture_id = str(capture_id);step = int(step)
        if capture_id in self.captures and 'valid_pixels' in self.captures[capture_id]:
            self.total_stats['duplicate_captures'] += 1
            self.last_stats = dict(capture_id=capture_id,step=step,duplicate=True);return dict(self.last_stats)
        d = self._tensor(depth);k = self._tensor(intrinsic);tf = self._tensor(map_from_camera)
        if d.ndim != 2 or k.shape != (3,3) or tf.shape != (4,4):raise ValueError('Invalid RGB-D geometry shapes')
        if not bool(t.isfinite(k).all() & t.isfinite(tf).all()) or bool((t.diag(k)[:2] <= 0).any()):raise ValueError('Invalid camera geometry')
        conf = t.ones_like(d) if confidence is None else self._tensor(confidence)
        mask = t.zeros_like(d,dtype=t.bool) if pixel_mask is None else self._tensor(pixel_mask,t.bool)
        if conf.shape != d.shape or mask.shape != d.shape:raise ValueError('Depth/confidence/self mask shape mismatch')
        self._cpu_filter = self_filter;self._capsules = None
        if body_capsules is not None:
            self._capsules = tuple(self._tensor(v) for v in body_capsules)
            self._base = self._tensor(map_from_base)
        valid = t.isfinite(d) & (d >= self.min_depth) & (d <= self.max_depth)
        confident = t.isfinite(conf) & (conf >= self.min_confidence)
        rejected = int((valid & ~confident).sum());valid &= confident
        clear_valid=valid.clone()
        ray_removed = int((valid & mask).sum());valid &= ~mask;endpoint_removed = 0
        if pixel_mask is None and self_filter is not None:
            yy,xx = t.where(valid);rays = t.stack((xx,yy,t.ones_like(xx)),dim=1).to(t.float64)@t.linalg.inv(k).T
            body = self._body_gpu(rays/rays[:,2:]*d[yy,xx,None]@tf[:3,:3].T+tf[:3,3])
            valid[yy[body],xx[body]] = False;endpoint_removed = int(body.sum())
        self.last_cleared_keys = set();old = t.nonzero((self.rows['state']==2)&(self.rows['step']<step)).flatten()
        cleared=t.empty((0,3),dtype=t.int64,device=self.device)
        timing_started=time.perf_counter()
        if len(old):
            codes = self.rows['code'][old];keys = t.stack(((codes>>42)-_OFFSET,((codes>>21)&_MASK)-_OFFSET,(codes&_MASK)-_OFFSET),dim=1)
            cam = ((keys+.5)*self.dims-tf[:3,3])@tf[:3,:3]
            projected = cam@k.T;positive = cam[:,2] > self.min_depth
            uv = t.zeros((len(cam),2),dtype=t.int64,device=self.device)
            uv[positive] = t.round(projected[positive,:2]/projected[positive,2:]).to(t.int64)
            h,w = d.shape;inside = positive&(uv[:,0]>=1)&(uv[:,0]<w-1)&(uv[:,1]>=1)&(uv[:,1]<h-1)
            at = t.nonzero(inside).flatten();offset = self._tensor([(x,y) for x in (-1,0,1) for y in (-1,0,1)],t.int64)
            patch = uv[at,None,:]+offset;good = clear_valid[patch[:,:,1],patch[:,:,0]].all(dim=1)
            observed = d[patch[:,:,1],patch[:,:,0]].amin(dim=1)
            margin = self.clear_tolerance+float(np.linalg.norm(self.resolution_xyz))/2
            cleared = keys[at[good&(cam[at,2]+margin < observed)]]
            self.last_cleared_keys = set(map(tuple,cleared.cpu().tolist()))
        clearing_finished=time.perf_counter()
        yy,xx = t.meshgrid(t.arange(0,d.shape[0],self.stride,device=self.device),t.arange(0,d.shape[1],self.stride,device=self.device),indexing='ij')
        choose = valid[yy,xx];yy,xx = yy[choose],xx[choose];z = d[yy,xx]
        rays = t.stack((xx,yy,t.ones_like(xx)),dim=1).to(t.float64)@t.linalg.inv(k).T;rays = rays/rays[:,2:]
        endpoints = rays*z[:,None]@tf[:3,:3].T+tf[:3,3]
        distance = self._tensor(np.arange(self.min_depth,self.max_depth,self.resolution_xyz.min()*.5))
        free_codes = []
        for start in range(0,len(rays),512):
            rr,zz = rays[start:start+512],z[start:start+512]
            i,j = t.where(distance[None,:] < zz[:,None]-self.clear_tolerance-self.resolution_xyz.max())
            samples = rr[i]*distance[j,None]@tf[:3,:3].T+tf[:3,3]
            samples = samples[~self._body_gpu(samples)]
            free_codes.append(t.unique(self._encode(self._keys_gpu(samples)),sorted=True))
        codes = t.unique(t.cat(free_codes),sorted=True) if free_codes else t.empty(0,dtype=t.int64,device=self.device)
        free_keys = t.stack(((codes>>42)-_OFFSET,((codes>>21)&_MASK)-_OFFSET,(codes&_MASK)-_OFFSET),dim=1)
        occupied_keys=self._keys_gpu(endpoints)
        rays_finished=time.perf_counter()
        self._reserve_codes(t.cat((codes,self._encode(occupied_keys))))
        self._write(cleared,1,capture_id,step,'visible_clear')
        free_count = self._write(free_keys,1,capture_id,step,'ray_free')
        occ_count = self._write(occupied_keys,2,capture_id,step,'surface')
        self._surface_heights(endpoints,step)
        merge_finished=time.perf_counter()
        self.last_timings=dict(visible_clearing_seconds=clearing_finished-timing_started,
            ray_build_seconds=rays_finished-clearing_finished,
            table_merge_seconds=merge_finished-rays_finished,
            rows=len(self.rows['code']),row_storage_bytes=sum(v.numel()*v.element_size() for v in self.rows.values()),
            scope='fusion owner wall intervals; CUDA work can extend until snapshot synchronization')
        stats = dict(capture_id=capture_id,step=step,duplicate=False,map_from_camera=np.asarray(map_from_camera).tolist(),
                     confidence_provided=confidence is not None,confidence_threshold=self.min_confidence,
                     valid_pixels=int(valid.sum()),self_pixels_removed=endpoint_removed+ray_removed,
                     ray_self_pixels_removed=ray_removed,endpoint_self_pixels_removed=endpoint_removed,
                     low_confidence_pixels=rejected,cleared=len(self.last_cleared_keys),
                     voxel_resolution_xyz_m=self.resolution_xyz.tolist(),occupied_observations=occ_count,free_observations=free_count)
        self.captures[capture_id] = dict(stats)
        if self.frustum_history:
            self.frusta.append(dict(capture_id=capture_id,step=step,depth=np.asarray(depth,np.float32).copy(),
                valid=clear_valid.cpu().numpy().copy(),intrinsic=np.asarray(intrinsic).copy(),
                map_from_camera=np.asarray(map_from_camera).copy(),self_filter=self_filter))
            self.frusta = sorted(self.frusta,key=lambda f:f['step'])[-self.frustum_history:]
        self.last_stats = stats;self.total_stats['updates'] += 1
        for field in ('cleared','occupied_observations','free_observations'):self.total_stats[field] += stats[field]
        return dict(stats)

    def reproject_captures(self, camera_updates):
        t = self.torch;ids = [key for key in camera_updates if key in self.captures and 'map_from_camera' in self.captures[key]]
        corrections = {}
        if ids:
            old = self._tensor([self.captures[key]['map_from_camera'] for key in ids]);new = self._tensor([camera_updates[key] for key in ids])
            if not bool(t.isfinite(new).all()):raise ValueError('Capture reprojection requires finite camera transforms')
            changed = t.nonzero((new-old).abs().amax(dim=(1,2))>1e-8).flatten()
            delta = new[changed]@t.linalg.inv(old[changed]);rotation = delta[:,:3,:3]
            if len(changed) and not (t.allclose(delta[:,3,:],self._tensor([0,0,0,1]).expand(len(changed),4),atol=1e-6)
                and t.allclose(rotation.transpose(1,2)@rotation,t.eye(3,device=self.device,dtype=t.float64).expand(len(changed),3,3),atol=1e-6)
                and t.allclose(delta[:,2,:3],self._tensor([0,0,1]).expand(len(changed),3),atol=1e-6)):
                raise ValueError('Capture correction must preserve planar navigation frame')
            # Copy all correction matrices once. Never launch/synchronize one
            # CUDA operation per historical capture.
            corrections = dict(zip((ids[int(i)] for i in changed.cpu().tolist()),delta.cpu().numpy()))
        if not corrections:return dict(changed_captures=0,retained_captures=len(self.captures),moved_voxels=0)
        rows = self._cat(self.rows,self.collisions) if len(self.collisions['code']) else dict(self.rows)
        n = len(rows['code'])
        delta_table = t.eye(4,device=self.device,dtype=t.float64).repeat(len(self.capture_names),1,1)
        changed_cids=self._tensor([self.capture_indices[name] for name in corrections],t.int64)
        delta_table[changed_cids]=delta
        old_clear=self._encode(list(self.last_cleared_keys)) if self.last_cleared_keys else None
        cleared_origin=(t.isin(rows['code'],old_clear)&(rows['state']==1)) if old_clear is not None else None
        deltas = delta_table[rows['cid']];points = (deltas[:,:3,:3]@rows['point'][:,:,None]).squeeze(2)+deltas[:,:3,3]
        keys = t.floor(points/self.dims+1e-9).to(t.int64);rows['code'] = self._encode(keys);rows['point'] = points
        remapped_clear=rows['code'][cleared_origin].clone() if cleared_origin is not None else None
        for field in ('low','high'):
            rows[field] = rows['own_'+field]+deltas[:,2,3];rows['own_'+field] = rows[field].clone()
        # One stable radix sort replaces three full-table sorts. Translate the
        # observed bounding box to a compact spatial index, then append time
        # and state. The checked fallback covers very distant sparse maps.
        packed=False
        if n:
            bounds=t.cat((keys.amin(dim=0),keys.amax(dim=0),
                rows['step'].amin().reshape(1),rows['step'].amax().reshape(1))).cpu().tolist()
            low=bounds[:3];extent=[b-a+1 for a,b in zip(low,bounds[3:6])]
            time_span=(bounds[7]-bounds[6]+1)*3
            if extent[0]*extent[1]*extent[2]*time_span < (1<<63)-1:
                rank=((keys[:,0]-low[0])*extent[1]+keys[:,1]-low[1])*extent[2]+keys[:,2]-low[2]
                rank=rank*time_span+(rows['step']-bounds[6])*3+rows['state']
                order=t.argsort(rank,stable=True);packed=True
        if not packed:
            order = t.arange(n,device=self.device)
            for field in ('state','step','code'):order = order[t.argsort(rows[field][order],stable=True)]
        rows = self._select(rows,order);unique,groups,counts = t.unique_consecutive(rows['code'],return_inverse=True,return_counts=True)
        index = t.arange(n,device=self.device);last = t.cumsum(counts,0)-1
        nonray = ~((rows['state']==1)&(rows['kind']==0))
        previous = t.cummax(t.where(nonray,index,-1),dim=0).values;safe = previous.clamp(min=0)
        same = (previous>=0)&(groups[safe]==groups)
        ignored = ~nonray&same&(rows['state'][safe]==2)
        rank = t.full((len(unique),),-1,device=self.device,dtype=t.int64)
        rank.scatter_reduce_(0,groups,t.where(nonray,index,-1),reduce='amax')
        chosen = t.where((rank>=0)&(rows['state'][rank.clamp(min=0)]==2),rank,last)
        active = self._select(rows,chosen)
        clear_rank = t.full_like(rank,-1)
        clear_rank.scatter_reduce_(0,groups,t.where((rows['state']==1)&nonray,index,-1),reduce='amax')
        support = (rows['state']==2)&(index>clear_rank[groups])
        low = t.full((len(unique),),float('inf'),device=self.device,dtype=t.float64);high = -low.clone()
        low.scatter_reduce_(0,groups,t.where(support,rows['low'],float('inf')),reduce='amin')
        high.scatter_reduce_(0,groups,t.where(support,rows['high'],-float('inf')),reduce='amax')
        active['low'] = t.where(t.isfinite(low),low,float('nan'));active['high'] = t.where(t.isfinite(high),high,float('nan'))
        # Preserve the last eight chronological provenance entries on device.
        source_ok = (rows['sources']>=0)&~ignored[:,None]
        source = rows['sources'][source_ok];kinds = rows['skind'][source_ok]
        source_groups = groups[:,None].expand(-1,8)[source_ok]
        per_group = t.bincount(source_groups,minlength=len(unique));end = t.cumsum(per_group,0)
        where = end[:,None]-8+t.arange(8,device=self.device)
        good = where >= (end-per_group)[:,None]
        if len(source):
            active['sources'] = t.where(good,source[where.clamp(min=0)],-1)
            active['skind'] = t.where(good,kinds[where.clamp(min=0)],-1)
        winner = t.zeros(n,dtype=t.bool,device=self.device);winner[chosen] = True
        self.collisions = self._select(rows,~winner)
        if self.labels:
            uid = rows['uid'].cpu().numpy();group = groups.cpu().numpy();eligible = support.cpu().numpy()
            winner_uid = active['uid'].cpu().numpy();merged = {}
            for i in np.flatnonzero(eligible):
                labels = self.own_labels.get(int(uid[i]),{})
                if labels:merged.setdefault(int(winner_uid[group[i]]),{}).update(labels)
            self.labels = merged
        moved = int(t.isin(rows['cid'],changed_cids).sum())
        self.rows = active
        for name in corrections:self.captures[name] = {**self.captures[name],'map_from_camera':np.asarray(camera_updates[name]).tolist()}
        for frame in self.frusta:
            name = frame['capture_id']
            if name in corrections:
                delta = corrections[name];frame['map_from_camera'] = delta@frame['map_from_camera']
                fn = frame.get('_original_self_filter',frame['self_filter'])
                if fn is not None:
                    inverse = frame.get('_filter_from_map',np.eye(4))@np.linalg.inv(delta)
                    frame['_original_self_filter'],frame['_filter_from_map'] = fn,inverse
                    frame['self_filter'] = lambda p,fn=fn,t=inverse:fn(np.asarray(p)@t[:3,:3].T+t[:3,3])
        if remapped_clear is not None:
            self.last_cleared_keys = set(map(tuple,_decode(remapped_clear.cpu().numpy()).tolist()))
        self.total_stats['pose_reprojections'] = self.total_stats.get('pose_reprojections',0)+1
        return dict(changed_captures=len(corrections),retained_captures=len(self.captures),moved_voxels=moved,voxels=len(active['code']))

    def export(self, *, device_geometry=False,lazy_cpu=False):
        """Copy completed geometry once on the fusion owner, never the controller."""
        extra = {}
        immutable={k:v.clone() for k,v in self.rows.items()
            if k not in ('own_low','own_high','kind')} if lazy_cpu else None
        if device_geometry:
            source=immutable if immutable is not None else self.rows
            code = source['code']
            keys = self.torch.stack(((code >> 42)-_OFFSET,
                ((code >> 21) & _MASK)-_OFFSET, (code & _MASK)-_OFFSET), dim=1)
            extra['device_geometry'] = (keys, *(source[k] if lazy_cpu else source[k].clone() for k in ('state','low','high')))
            if self.device.type == 'cuda':
                ready = self.torch.cuda.Event()
                ready.record(self.torch.cuda.current_stream(self.device))
                extra['device_geometry_ready'] = ready
        if lazy_cpu:data=LazyVoxelData(immutable)
        else:
            data = {k:v.detach().cpu().numpy().copy() for k,v in self.rows.items()
                    if k not in ('own_low','own_high','kind')}
            data['state'] = data['state'].astype(np.uint8);data['keys'] = _decode(data['code'])
        return dict(data=data,captures=dict(self.captures),capture_names=tuple(self.capture_names),
                    labels={uid:dict(labels) for uid,labels in self.labels.items()},frusta=[dict(f) for f in self.frusta],
                    total_stats=dict(self.total_stats),last_stats=dict(self.last_stats),last_cleared_keys=set(self.last_cleared_keys),**extra)

    def publish(self):
        self.reader.adopt(self.export());self.voxels = self.reader.voxels

    def query(self, points):self.publish();return self.reader.query(points)
    def query_occupied(self, points):self.publish();return self.reader.query_occupied(points)
    def occupied_points(self):self.publish();return self.reader.occupied_points()
    def json(self):self.publish();return self.reader.json()

    def integrate_semantics(self, points, label, object_id, capture_id, step):
        t = self.torch;codes = t.unique(self._encode(self._keys_gpu(self._tensor(points).reshape(-1,3))),sorted=True)
        at,exists = self._lookup(codes);at = at[exists&(self.rows['state'][at]==2)&(self.rows['step'][at]<=int(step))]
        count = 0
        for uid in self.rows['uid'][at].cpu().tolist():
            labels = self.labels.setdefault(uid,{})
            if labels.get(str(object_id),{}).get('step',-1)>int(step):continue
            labels[str(object_id)] = dict(label=str(label),object_id=str(object_id),capture_id=str(capture_id),step=int(step))
            self.own_labels[uid] = dict(labels);count += 1
        return count

    def integrate_observed_surface(self, points, *, capture_id, step):
        p = np.asarray(points,float).reshape(-1,3);p = p[np.isfinite(p).all(axis=1)]
        self.publish();recent = self._frustum_free(p,[f for f in self.frusta if f['step']>step])
        t = self.torch;gpu = self._tensor(p);codes = self._encode(self._keys_gpu(gpu));at,exists = self._lookup(codes)
        eligible = (~exists|(self.rows['step'][at]<=int(step)))&~self._tensor(recent,t.bool) if len(self.rows['code']) else ~self._tensor(recent,t.bool)
        keys = t.unique(self._keys_gpu(gpu[eligible]),dim=0)
        count = self._write(keys,2,capture_id,step,'semantic_surface');self._surface_heights(gpu[eligible],step)
        if count:self.total_stats['semantic_surface_observations'] = self.total_stats.get('semantic_surface_observations',0)+count
        return keys.cpu().numpy()
