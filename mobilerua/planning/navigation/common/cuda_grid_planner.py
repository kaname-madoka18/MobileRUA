"""CUDA grid connectivity, exact Euclidean clearance and weighted shortest paths.

The graph is implicit: eight grid neighbours, with the same destination-cell
clearance cost and corner rules as OccupancyMap.path. Only the final path and
small timings cross to the CPU during a search. Compilation is cached outside
episode source snapshots; no simulator or extra Python package is required.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import shutil
import threading
import time

import numpy as np

_LOCK = threading.Lock()
_MODULE = None
_CPP = r'''
#include <torch/extension.h>
std::vector<torch::Tensor> prepare_cuda(torch::Tensor safe, torch::Tensor free_space, double resolution);
std::vector<torch::Tensor> solve_cuda(torch::Tensor safe, torch::Tensor labels,
    torch::Tensor clearance, int64_t start, int64_t goal, double limit_seconds);
'''
_CUDA = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <chrono>
#include <cfloat>
#include <climits>

__device__ int root(int* p, int x) {
    int y = p[x];
    while (y != x) {
        int z = p[y];
        atomicMin(p + x, z);
        x = y; y = z;
    }
    return x;
}
__device__ void join(int* p, int a, int b) {
    while (true) {
        a = root(p, a); b = root(p, b);
        if (a == b) return;
        int hi = max(a, b), lo = min(a, b);
        if (atomicCAS(p + hi, hi, lo) == hi) return;
    }
}
__global__ void init_map(const bool* safe, const bool* free_space, int* labels, float* padded, int h, int w) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < h*w) labels[i] = safe[i] ? i : -1;
    if (i < (h+2)*(w+2)) {
        int y = i/(w+2), x = i%(w+2);
        padded[i] = y && x && y <= h && x <= w && free_space[(y-1)*w+x-1] ? 1.e20f : 0.f;
    }
}
__global__ void union_map(const bool* safe, int* labels, int h, int w) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= h*w || !safe[i]) return;
    int x = i%w, y = i/w;
    if (x+1 < w && safe[i+1]) join(labels, i, i+1);
    if (y+1 < h && safe[i+w]) join(labels, i, i+w);
}
__global__ void compress_map(int* labels, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && labels[i] >= 0) labels[i] = root(labels, i);
}
// Felzenszwalb/Huttenlocher separable squared EDT. The padded boundary is an
// obstacle, matching scipy.ndimage.distance_transform_edt(pad(~occupied, 1)).
__global__ void edt(const float* in, float* out, int* sites, float* boundaries,
                    int h, int w, bool columns) {
    int line = blockIdx.x * blockDim.x + threadIdx.x;
    int n = columns ? h : w, lines = columns ? w : h;
    if (line >= lines) return;
    int* v = sites + line*(n+1); float* z = boundaries + line*(n+1);
    int k = 0; v[0] = 0; z[0] = -FLT_MAX; z[1] = FLT_MAX;
    for (int q = 1; q < n; ++q) {
        float fq = in[columns ? q*w+line : line*w+q];
        float s;
        while (true) {
            int r = v[k]; float fr = in[columns ? r*w+line : line*w+r];
            s = ((fq + float(q*q)) - (fr + float(r*r))) / float(2*(q-r));
            if (s > z[k]) break;
            --k;
        }
        ++k; v[k] = q; z[k] = s; z[k+1] = FLT_MAX;
    }
    k = 0;
    for (int q = 0; q < n; ++q) {
        while (z[k+1] < q) ++k;
        int r = v[k]; float f = in[columns ? r*w+line : line*w+r];
        out[columns ? q*w+line : line*w+q] = float((q-r)*(q-r)) + f;
    }
}
__global__ void unpad(const float* squared, float* clearance, int h, int w, float resolution) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < h*w) clearance[i] = sqrtf(squared[(i/w+1)*(w+2)+i%w+1])*resolution;
}
std::vector<torch::Tensor> prepare_cuda(torch::Tensor safe, torch::Tensor free_space, double resolution) {
    TORCH_CHECK(safe.is_cuda() && safe.scalar_type() == at::kBool && safe.is_contiguous() && safe.dim()==2,
        "CUDA planner needs a contiguous HxW CUDA boolean map");
    c10::cuda::CUDAGuard guard(safe.device());
    int h=safe.size(0), w=safe.size(1);
    TORCH_CHECK(h>0 && w>0 && int64_t(h)*w<INT_MAX && resolution>0, "Invalid grid dimensions");
    auto stream=at::cuda::getCurrentCUDAStream();
    auto labels=torch::empty({h,w}, safe.options().dtype(at::kInt));
    auto clearance=torch::empty({h,w}, safe.options().dtype(at::kFloat));
    auto a=torch::empty({h+2,w+2}, clearance.options()), b=torch::empty_like(a);
    int64_t work=std::max(int64_t(h+2)*(w+3), int64_t(w+2)*(h+3));
    auto sites=torch::empty({work}, labels.options()), boundaries=torch::empty({work}, clearance.options());
    init_map<<<((h+2)*(w+2)+255)/256,256,0,stream>>>(safe.data_ptr<bool>(),free_space.data_ptr<bool>(),labels.data_ptr<int>(),a.data_ptr<float>(),h,w);
    union_map<<<(h*w+255)/256,256,0,stream>>>(safe.data_ptr<bool>(),labels.data_ptr<int>(),h,w);
    compress_map<<<(h*w+255)/256,256,0,stream>>>(labels.data_ptr<int>(),h*w);
    edt<<<(h+2+63)/64,64,0,stream>>>(a.data_ptr<float>(),b.data_ptr<float>(),sites.data_ptr<int>(),boundaries.data_ptr<float>(),h+2,w+2,false);
    edt<<<(w+2+63)/64,64,0,stream>>>(b.data_ptr<float>(),a.data_ptr<float>(),sites.data_ptr<int>(),boundaries.data_ptr<float>(),h+2,w+2,true);
    unpad<<<(h*w+255)/256,256,0,stream>>>(a.data_ptr<float>(),clearance.data_ptr<float>(),h,w,float(resolution));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {labels,clearance};
}
__device__ bool edge(const bool* safe, int u, int x, int y, int dx, int dy, int h, int w) {
    int xx=x+dx, yy=y+dy;
    return xx>=0 && xx<w && yy>=0 && yy<h && safe[yy*w+xx]
        && (!(dx && dy) || (safe[y*w+xx] && safe[yy*w+x]));
}
__device__ float octile(int a, int b, int w) {
    int dx=abs(a%w-b%w), dy=abs(a/w-b/w);
    return float(max(dx,dy)) + 0.4142135623730951f*float(min(dx,dy));
}
__global__ void search_init(float* distance, int* stamps, int* queue, int* counts, int n, int start) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<n) { distance[i]=i==start ? 0.f : FLT_MAX; stamps[i]=0; }
    if (!i) { queue[0]=start; counts[0]=1; counts[1]=0; }
}
__global__ void relax(const bool* safe, const float* clearance, float* distance,
    int* stamps, const int* current, int* next, const int* ncurrent, int* nnext,
    int h, int w, int goal, int epoch) {
    int count=*ncurrent;
    for (int j=blockIdx.x*blockDim.x+threadIdx.x; j<count; j+=blockDim.x*gridDim.x) {
        int u=current[j], x=u%w, y=u/w; float g=distance[u], best=distance[goal];
        // An admissible octile lower bound prunes work after the first route.
        // Small slack avoids pruning a tie due to float roundoff.
        if (g + octile(u,goal,w)*0.999999f > best+1.e-4f) continue;
        for (int dy=-1;dy<=1;++dy) for (int dx=-1;dx<=1;++dx) {
            if (!(dx||dy) || !edge(safe,u,x,y,dx,dy,h,w)) continue;
            int v=(y+dy)*w+x+dx;
            float weight=(dx&&dy ? 1.4142135623730951f : 1.f)*(1.f+0.05f/fmaxf(clearance[v],0.1f));
            float candidate=g+weight;
            int previous=atomicMin(reinterpret_cast<int*>(distance+v),__float_as_int(candidate));
            if (candidate < __int_as_float(previous) && atomicExch(stamps+v,epoch)!=epoch)
                next[atomicAdd(nnext,1)]=v;
        }
    }
}
__global__ void traceback(const bool* safe, const float* clearance, const float* distance,
    int* path, int* info, int h, int w, int start, int goal, int rounds) {
    if (threadIdx.x || blockIdx.x) return;
    info[0]=1; info[1]=0; info[2]=rounds;
    if (distance[goal]==FLT_MAX) return;
    int u=goal, count=0, n=h*w;
    while (count<n) {
        path[count++]=u;
        if (u==start) {info[0]=0;info[1]=count;return;}
        int x=u%w,y=u/w,chosen=-1; float best=FLT_MAX;
        // Cost is charged at the destination u, as in the CPU A*.
        for (int dy=-1;dy<=1;++dy) for (int dx=-1;dx<=1;++dx) {
            if (!(dx||dy) || !edge(safe,u,x,y,dx,dy,h,w)) continue;
            int v=(y+dy)*w+x+dx;
            float cost=(dx&&dy ? 1.4142135623730951f : 1.f)*(1.f+0.05f/fmaxf(clearance[u],0.1f));
            float candidate=distance[v]+cost;
            if (distance[v]<distance[u] && candidate<best) {best=candidate;chosen=v;}
        }
        if (chosen<0) {info[0]=3;return;}
        u=chosen;
    }
    info[0]=3;
}
std::vector<torch::Tensor> solve_cuda(torch::Tensor safe, torch::Tensor labels,
    torch::Tensor clearance, int64_t start, int64_t goal, double limit_seconds) {
    c10::cuda::CUDAGuard guard(safe.device());
    int h=safe.size(0),w=safe.size(1),n=h*w;
    TORCH_CHECK(start>=0 && start<n && goal>=0 && goal<n && limit_seconds>0,"Invalid grid search");
    auto stream=at::cuda::getCurrentCUDAStream();
    auto distance=torch::empty({n},clearance.options());
    auto stamps=torch::empty({n},labels.options()), q0=torch::empty_like(stamps),q1=torch::empty_like(stamps);
    auto counts=torch::empty({2},labels.options()), path=torch::empty_like(stamps),info=torch::zeros({3},labels.options());
    search_init<<<(n+255)/256,256,0,stream>>>(distance.data_ptr<float>(),stamps.data_ptr<int>(),q0.data_ptr<int>(),counts.data_ptr<int>(),n,start);
    int current=0, rounds=0, remaining=1;
    auto began=std::chrono::steady_clock::now();
    while (remaining && rounds<=n) {
        for (int batch=0;batch<32 && rounds<=n;++batch) {
            int next=1-current; ++rounds;
            C10_CUDA_CHECK(cudaMemsetAsync(counts.data_ptr<int>()+next,0,sizeof(int),stream));
            relax<<<128,128,0,stream>>>(safe.data_ptr<bool>(),clearance.data_ptr<float>(),distance.data_ptr<float>(),
                stamps.data_ptr<int>(),current?q1.data_ptr<int>():q0.data_ptr<int>(),
                next?q1.data_ptr<int>():q0.data_ptr<int>(),counts.data_ptr<int>()+current,
                counts.data_ptr<int>()+next,h,w,goal,rounds);
            current=next;
        }
        C10_CUDA_CHECK(cudaMemcpyAsync(&remaining,counts.data_ptr<int>()+current,sizeof(int),cudaMemcpyDeviceToHost,stream));
        C10_CUDA_CHECK(cudaStreamSynchronize(stream));
        double elapsed=std::chrono::duration<double>(std::chrono::steady_clock::now()-began).count();
        if (remaining && elapsed>limit_seconds) {
            auto failed=torch::tensor({2,0,rounds},torch::TensorOptions().dtype(at::kInt));
            return {path,failed.to(safe.device()),distance.index({goal}).reshape({1})};
        }
    }
    traceback<<<1,1,0,stream>>>(safe.data_ptr<bool>(),clearance.data_ptr<float>(),distance.data_ptr<float>(),
        path.data_ptr<int>(),info.data_ptr<int>(),h,w,start,goal,rounds);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {path,info,distance.index({goal}).reshape({1})};
}
'''


def extension():
    global _MODULE
    with _LOCK:
        if _MODULE is None:
            from torch.utils.cpp_extension import load_inline
            digest = hashlib.sha256((_CPP+_CUDA).encode()).hexdigest()[:12]
            from mobilerua.config.b1k.paths import ROOT
            root = ROOT
            folder = root/'cache/cuda_grid_planner'/digest
            folder.mkdir(parents=True, exist_ok=True)
            if shutil.which('ninja') is None:
                ninja = root/'cache/planner_build_tools/ninja/data/bin'
                if not (ninja/'ninja').is_file():
                    raise RuntimeError('CUDA planner build needs deployment/install_grid_planner.sh')
                os.environ['PATH'] = str(ninja)+os.pathsep+os.environ.get('PATH','')
            os.environ.setdefault('MAX_JOBS','2')
            _MODULE = load_inline('b1k_grid_'+digest, cpp_sources=_CPP, cuda_sources=_CUDA,
                functions=['prepare_cuda','solve_cuda'], extra_cflags=['-O3'],
                extra_cuda_cflags=['-O3'], build_directory=str(folder), verbose=False)
    return _MODULE


class CudaGridPlanner:
    backend = 'cuda_weighted_sssp'

    def __init__(self, *, device, time_limit_seconds=5.):
        import torch
        self.torch = torch
        self.device = torch.device(device)
        if self.device.type != 'cuda' or not torch.cuda.is_available():
            raise RuntimeError('CUDA grid planning requires the allocated NVIDIA GPU')
        self.module = extension()
        self.search_stream=torch.cuda.Stream(device=self.device,priority=-1)
        self.time_limit_seconds = float(time_limit_seconds)
        self.safe = self.clearance = self.labels = None
        self._safe_cpu = self._clearance_cpu = self._labels_cpu = None
        self._occupied_cpu = None
        self._revision = None
        self._grid_token=None
        self.report = {}

    def prepare(self, grid):
        token=(id(grid),grid.config.resolution,grid.grid.shape,grid.ignore_unknown)
        if self._grid_token!=token:
            self._safe_cpu=self._occupied_cpu=None
        if self._grid_token==token and self._revision == grid.updates:
            return self._safe_cpu, self._clearance_cpu
        began = time.perf_counter()
        safe = grid.grid != 2 if grid.ignore_unknown else grid.grid == 1
        occupied = grid.grid == 2
        if (self._safe_cpu is not None and np.array_equal(safe, self._safe_cpu)
                and np.array_equal(occupied, self._occupied_cpu)):
            self._revision = grid.updates
            return self._safe_cpu, self._clearance_cpu
        self.safe = self.torch.as_tensor(safe, device=self.device).contiguous()
        free_space = self.torch.as_tensor(~occupied,device=self.device).contiguous()
        self.labels, clearance = self.module.prepare_cuda(self.safe,free_space,grid.config.resolution)
        self.clearance = clearance.contiguous()
        self._safe_cpu = safe.copy()
        self._occupied_cpu = occupied.copy()
        self._clearance_cpu = self.clearance.cpu().numpy()
        self._labels_cpu = None
        self._revision = grid.updates
        self._grid_token=token
        self.report = dict(backend=self.backend,device=str(self.device),
            map_prepare_seconds=time.perf_counter()-began,revision=grid.updates,
            grid_shape=list(safe.shape),corner_cutting=False)
        return self._safe_cpu, self._clearance_cpu

    def path_cells(self, grid, start, goal):
        self.prepare(grid)
        began = time.perf_counter()
        width = self.safe.shape[1]
        a, b = int(start[1])*width+int(start[0]), int(goal[1])*width+int(goal[0])
        labels = self.labels.flatten()[self.torch.tensor([a,b],device=self.device)].cpu().tolist()
        if labels[0] < 0 or labels[0] != labels[1]:
            self.report.update(status='unreachable',reason='different_connected_components',
                search_seconds=time.perf_counter()-began,rounds=0)
            return None
        with self.torch.cuda.stream(self.search_stream):
            path, info, cost = self.module.solve_cuda(self.safe,self.labels,self.clearance,
                a,b,self.time_limit_seconds)
            status, count, rounds = info.cpu().tolist()
        self.report.update(status=('ok','unreachable','planning_timeout','invalid_traceback')[status],
            search_seconds=time.perf_counter()-began,rounds=rounds)
        if status == 2:
            raise TimeoutError('GPU shortest-path search exceeded its planning budget')
        if status != 0:
            if status == 3:raise RuntimeError('GPU shortest-path traceback failed')
            return None
        with self.torch.cuda.stream(self.search_stream):
            vertices = path[:count].cpu().numpy()[::-1].copy()
            self.report['path_cost'] = float(cost.cpu().item())
        self.report['path_cells'] = count
        return np.column_stack((vertices%width,vertices//width))

    def prepared(self):
        """Immutable map preparation for adoption by another planner owner."""
        return dict(safe=self.safe,clearance=self.clearance,labels=self.labels,
            safe_cpu=self._safe_cpu,clearance_cpu=self._clearance_cpu,
            occupied_cpu=self._occupied_cpu,report=dict(self.report))

    def adopt(self, grid, prepared):
        self.safe,self.clearance,self.labels=(prepared[k] for k in ('safe','clearance','labels'))
        self._safe_cpu,self._clearance_cpu=(prepared[k] for k in ('safe_cpu','clearance_cpu'))
        self._occupied_cpu=prepared['occupied_cpu']
        self._labels_cpu=None;self._revision=grid.updates;self.report=dict(prepared['report'])
        self._grid_token=(id(grid),grid.config.resolution,grid.grid.shape,grid.ignore_unknown)

    def closest_reachable(self, grid, start, goal, max_distance):
        """Select a reachable goal in a local GPU window, reusing CUDA labels."""
        self.prepare(grid)
        began = time.perf_counter()
        goal = np.asarray(goal, float)
        lower = np.maximum(grid.cells(goal-max_distance), 0)
        upper = np.minimum(grid.cells(goal+max_distance), grid.config.cells-1)
        if (lower > upper).any():
            return None
        torch = self.torch
        x = torch.arange(int(lower[0]), int(upper[0])+1, device=self.device, dtype=torch.float64)
        y = torch.arange(int(lower[1]), int(upper[1])+1, device=self.device, dtype=torch.float64)
        dx = grid.origin[0]+(x+.5)*grid.config.resolution-goal[0]
        dy = grid.origin[1]+(y+.5)*grid.config.resolution-goal[1]
        distance_squared = dy[:, None]**2+dx[None, :]**2
        label = self.labels[int(start[1]), int(start[0])]
        labels = self.labels[int(lower[1]):int(upper[1])+1, int(lower[0]):int(upper[0])+1]
        valid = (label >= 0) & (labels == label) & (distance_squared <= max_distance**2+1e-12)
        costs = torch.where(valid, distance_squared, torch.inf).flatten()
        index = costs.argmin()
        index, found = torch.stack((index, torch.isfinite(costs[index]).to(torch.int64))).cpu().tolist()
        self.report.update(goal_resolution_backend='torch',
            goal_resolution_seconds=time.perf_counter()-began, goal_search_radius_m=float(max_distance))
        if not found:
            return None
        row, column = divmod(index, int(upper[0]-lower[0]+1))
        return grid.xy(lower+np.array([column, row]))

    def reachable(self, grid, cell):
        self.prepare(grid)
        if self._labels_cpu is None:self._labels_cpu=self.labels.cpu().numpy()
        label=self._labels_cpu[cell[1],cell[0]]
        return self._labels_cpu==label if label>=0 else np.zeros_like(self._safe_cpu)
