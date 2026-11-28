"""Cached single-arm witness lookup and RGB-D projection on the assigned GPU."""
from functools import lru_cache
import time

import numpy as np


@lru_cache(maxsize=2)
def device_workspace(path, modified_ns, size, device):
    import torch
    from mobilerua.perception.b1k.head_affordance import cached_workspace
    _, source, arrays = cached_workspace(path, modified_ns, size)
    fields = {}
    for arm in ('left', 'right'):
        grid = arrays[arm+'_lookup']
        nz, ny, nx = grid.shape
        fields[arm] = dict(
            points=torch.tensor(arrays[arm+'_points'], dtype=torch.float32, device=device),
            lookup=torch.tensor(grid.reshape(-1), dtype=torch.int32, device=device),
            origin=torch.tensor(arrays[arm+'_lookup_origin'], dtype=torch.float32, device=device),
            maximum=torch.tensor([nx-2,ny-2,nz-2], device=device),
            offsets=torch.tensor([0,1,nx,nx+1,nx*ny,nx*ny+1,nx*ny+nx,nx*ny+nx+1], device=device),
            nx=nx, ny=ny)
    return fields, float(source['lookup_spacing_m'])


class GPUWorkspace:
    def __init__(self, atlas, device='cuda:0'):
        import torch
        self.torch = torch
        self.device = torch.device(device)
        if self.device.type == 'cuda' and not torch.cuda.is_available():
            raise RuntimeError('Head affordance requires its assigned CUDA GPU; CPU fallback is disabled')
        signature = atlas.path.stat()
        self.fields, self.spacing = device_workspace(str(atlas.path), signature.st_mtime_ns,
                                                     signature.st_size, str(self.device))
        self.tolerance = atlas.tolerance
        from mobilerua.perception.b1k.head_affordance import COLORS, ALPHA
        self.alpha = ALPHA
        self.eye4 = torch.eye(4, device=self.device)
        self.eye3 = self.eye4[:3,:3].clone()
        chain = []
        link = 'torso_link4'
        while link != atlas.kin.root:
            joint = atlas.kin.parent_joint[link]
            chain.append(joint); link = joint.parent
        self.chain = []
        for joint in reversed(chain):
            origin = torch.tensor(joint.origin, dtype=torch.float32, device=self.device)
            if joint.kind == 'fixed':
                self.chain.append((origin,None,None,None)); continue
            index = 53+atlas.kin.TRUNK_JOINTS.index(joint.name)
            a = joint.axis/np.linalg.norm(joint.axis)
            skew = np.array([[0,-a[2],a[1]],[a[2],0,-a[0]],[-a[1],a[0],0]])
            self.chain.append((origin,index,
                torch.tensor(np.outer(a,a),dtype=torch.float32,device=self.device),
                torch.tensor(skew,dtype=torch.float32,device=self.device)))
        from mobilerua.perception.b1k.arm_workspace import mount_transform
        chest = atlas.kin.fk('torso_link4',{})
        self.arm_origins = torch.tensor(np.stack([np.linalg.inv(chest)@mount_transform(atlas.kin,a,np.zeros(4))
            for a in ('left','right')]),dtype=torch.float32,device=self.device)
        self.palette = torch.tensor([[0,0,0],*[COLORS[i] for i in (1,2,3)]],
                                    dtype=torch.float32,device=self.device)
        self.signature = None
        self.graph = None
        self.last_timing = {}

    def mounts(self, q):
        torch = self.torch
        tf = self.eye4
        for origin,index,outer,skew in self.chain:
            tf = tf@origin
            if index is not None:
                angle = q[index]
                c, s = torch.cos(angle), torch.sin(angle)
                rotation = c*self.eye3+(1-c)*outer+s*skew
                motion = self.eye4.clone()
                motion[:3,:3] = rotation
                tf = tf@motion
        return tf[None]@self.arm_origins

    def query(self, points, q):
        torch = self.torch
        mounts = self.mounts(q)
        labels = torch.zeros(points.shape[0], dtype=torch.uint8, device=self.device)
        for i,arm in enumerate(('left','right')):
            field = self.fields[arm]
            local = (points-mounts[i,:3,3])@mounts[i,:3,:3]
            grid = torch.floor((local-field['origin'])/self.spacing).to(torch.int64)
            inside = ((grid>=0)&(grid<=field['maximum'])).all(-1)
            grid = torch.minimum(torch.maximum(grid,torch.zeros_like(grid)),field['maximum'])
            base = (grid[:,2]*field['ny']+grid[:,1])*field['nx']+grid[:,0]
            indices = field['lookup'][base[:,None]+field['offsets'][None]]
            witnesses = field['points'][indices.clamp_min(0).to(torch.int64)]
            distance = ((witnesses-local[:,None,:])**2).sum(-1)
            distance = torch.where(indices>=0,distance,torch.inf).amin(-1)
            side = points[:,1]>=-1e-9 if i==0 else points[:,1]<=1e-9
            hit = inside & side & (distance <= self.tolerance**2)
            labels = labels | (hit.to(torch.uint8)*(1<<i))
        return labels, mounts

    def classify(self, points, q):
        torch = self.torch
        with torch.inference_mode():
            labels, mounts = self.query(torch.as_tensor(points,dtype=torch.float32,device=self.device),
                                        torch.as_tensor(q,dtype=torch.float32,device=self.device))
            return labels.cpu().numpy(), mounts.cpu().numpy()

    def calculate(self):
        torch = self.torch
        rgb,depth,q,tf,body = self.buffers
        camera = self.rays*depth[...,None]
        points = camera.reshape(-1,3)@tf[:3,:3].T+tf[:3,3]
        labels, mounts = self.query(points,q)
        valid = torch.isfinite(depth)&(depth>.02)&(depth<15.)&~body
        labels = torch.where(valid.reshape(-1),labels,torch.zeros_like(labels))
        colored = torch.round((1-self.alpha)*rgb.reshape(-1,3).float()+self.alpha*self.palette[labels.long()]).to(torch.uint8)
        colored = torch.where(labels[:,None]>0,colored,rgb.reshape(-1,3)).reshape_as(rgb)
        counts = torch.stack([(labels==i).sum() for i in range(4)])
        return colored, labels.reshape_as(depth), mounts, counts

    def prepare(self, height, width, intrinsic):
        torch = self.torch
        signature = (height,width,np.asarray(intrinsic).tobytes())
        if self.signature == signature:
            return 0.
        started = time.perf_counter()
        self.graph = None
        with torch.inference_mode():
            k = torch.as_tensor(intrinsic,dtype=torch.float32,device=self.device)
            y,x = torch.meshgrid(torch.arange(height,device=self.device),
                                  torch.arange(width,device=self.device),indexing='ij')
            pixels = torch.stack((x,y,torch.ones_like(x)),dim=-1).float()
            rays = pixels@torch.linalg.inv(k).T
            self.rays = rays/rays[...,2:3]
            self.buffers = (torch.zeros((height,width,3),dtype=torch.uint8,device=self.device),
                torch.zeros((height,width),device=self.device),torch.zeros(65,device=self.device),
                self.eye4.clone(),torch.zeros((height,width),dtype=torch.bool,device=self.device))
            if self.device.type == 'cuda':
                stream = torch.cuda.Stream(device=self.device)
                stream.wait_stream(torch.cuda.current_stream(self.device))
                with torch.cuda.stream(stream):
                    for _ in range(3):self.outputs = self.calculate()
                torch.cuda.current_stream(self.device).wait_stream(stream)
                self.graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph,stream=stream):self.outputs = self.calculate()
                torch.cuda.synchronize(self.device)
        self.signature = signature
        return time.perf_counter()-started

    def render(self, rgb, depth, intrinsic, transform, q, body):
        torch = self.torch
        setup = self.prepare(*depth.shape,intrinsic)
        started = time.perf_counter()
        with torch.inference_mode():
            inputs = (np.ascontiguousarray(rgb),np.ascontiguousarray(depth,dtype=np.float32),
                np.asarray(q,dtype=np.float32),np.asarray(transform,dtype=np.float32),
                np.zeros(depth.shape,bool) if body is None else np.ascontiguousarray(body))
            for buffer,value in zip(self.buffers,inputs):buffer.copy_(torch.from_numpy(value))
            if self.graph is not None:self.graph.replay()
            else:self.outputs = self.calculate()
            result = tuple(value.cpu().numpy().copy() for value in self.outputs)
        self.last_timing = dict(cache_setup_seconds=setup,per_frame_seconds=time.perf_counter()-started,
            device=str(self.device),backend='torch_cuda_graph' if self.graph is not None else 'torch_explicit_cpu_test',
            workspace_resampled=False,includes_input_upload_and_output_download=True)
        return result

    def close(self):
        # Only immutable point/index tensors persist in the per-process cache.
        self.graph = None
        self.outputs = None
        self.buffers = ()
        self.rays = None
        self.signature = None
