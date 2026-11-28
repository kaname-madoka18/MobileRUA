"""Capture-local public visual-triangle self visibility. Never modifies a map."""
from __future__ import annotations
from functools import lru_cache
from pathlib import Path
import time
import hashlib
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial import ConvexHull
from numba import njit
from mobilerua.robots.r1_pro.common.kinematics import _rpy


@njit(cache=True,inline='always')
def _box_scalar(ox,oy,oz,dx,dy,dz,lo,hi,upper):
    lower=0.
    for axis in range(3):
        o=ox if axis==0 else (oy if axis==1 else oz)
        d=dx if axis==0 else (dy if axis==1 else dz)
        if abs(d)<1e-14:
            if o<lo[axis] or o>hi[axis]:return False
        else:
            a=(lo[axis]-o)/d;b=(hi[axis]-o)/d
            lower=max(lower,min(a,b));upper=min(upper,max(a,b))
            if upper<lower:return False
    return True


@njit(cache=True,inline='always')
def _triangle_scalar(ox,oy,oz,dx,dy,dz,t):
    ax=t[1,0]-t[0,0];ay=t[1,1]-t[0,1];az=t[1,2]-t[0,2]
    bx=t[2,0]-t[0,0];by=t[2,1]-t[0,1];bz=t[2,2]-t[0,2]
    px=dy*bz-dz*by;py=dz*bx-dx*bz;pz=dx*by-dy*bx
    det=ax*px+ay*py+az*pz
    if abs(det)<1e-12:return np.inf
    inv=1./det;sx=ox-t[0,0];sy=oy-t[0,1];sz=oz-t[0,2]
    u=(sx*px+sy*py+sz*pz)*inv
    if u<0. or u>1.:return np.inf
    qx=sy*az-sz*ay;qy=sz*ax-sx*az;qz=sx*ay-sy*ax
    v=(dx*qx+dy*qy+dz*qz)*inv
    if v<0. or u+v>1.:return np.inf
    distance=(bx*qx+by*qy+bz*qz)*inv
    return distance if distance>1e-8 else np.inf


@njit(cache=True,nogil=True)
def _cast_link(rays, origin, rotation, triangles, lower, upper, left, right, start, count, order, nearest):
    # Single-threaded exact triangle leaves. Bounds only prune; never mask pixels.
    stack=np.empty(len(left),np.int64);ox,oy,oz=origin
    for i in range(len(rays)):
        x,y,z=rays[i]
        dx=rotation[0,0]*x+rotation[0,1]*y+rotation[0,2]*z
        dy=rotation[1,0]*x+rotation[1,1]*y+rotation[1,2]*z
        dz=rotation[2,0]*x+rotation[2,1]*y+rotation[2,2]*z
        if not _box_scalar(ox,oy,oz,dx,dy,dz,lower[0],upper[0],nearest[i]):continue
        stack[0]=0;size=1;best=nearest[i]
        while size:
            size-=1;node=stack[size]
            if not _box_scalar(ox,oy,oz,dx,dy,dz,lower[node],upper[node],best):continue
            if count[node]:
                for j in range(start[node],start[node]+count[node]):
                    best=min(best,_triangle_scalar(ox,oy,oz,dx,dy,dz,triangles[order[j]]))
            else:
                stack[size]=left[node];size+=1;stack[size]=right[node];size+=1
        nearest[i]=best


def _bvh(triangles):
    centers=triangles.mean(axis=1);mins=triangles.min(axis=1);maxs=triangles.max(axis=1)
    order=np.arange(len(triangles),dtype=np.int64);nodes=[]
    def build(a,b):
        ids=order[a:b];lo=mins[ids].min(0);hi=maxs[ids].max(0)
        index=len(nodes);nodes.append([lo,hi,-1,-1,a,b-a])
        if b-a>12:
            axis=int(np.argmax(np.ptp(centers[ids],axis=0)))
            order[a:b]=ids[np.argsort(centers[ids,axis])]
            mid=(a+b)//2;nodes[index][2]=build(a,mid);nodes[index][3]=build(mid,b);nodes[index][5]=0
        return index
    build(0,len(order))
    return (np.array([n[0] for n in nodes]),np.array([n[1] for n in nodes]),
            *[np.array([n[j] for n in nodes],dtype=np.int64) for j in range(2,6)],order)


def _obj(path):
    v=[];f=[]
    for line in path.read_text().splitlines():
        x=line.split()
        if not x:continue
        if x[0]=='v':v.append([float(a) for a in x[1:4]])
        elif x[0]=='f':
            ids=[int(a.split('/')[0]) for a in x[1:]]
            ids=[a-1 if a>0 else len(v)+a for a in ids]
            f.extend([[ids[0],ids[j],ids[j+1]] for j in range(1,len(ids)-1)])
    vertices=np.asarray(v,float);faces=np.asarray(f,np.int64)
    if vertices.ndim!=2 or vertices.shape[1]!=3 or faces.ndim!=2 or faces.shape[1]!=3:
        raise ValueError('Invalid public OBJ triangle geometry: '+str(path))
    if not np.isfinite(vertices).all() or faces.min()<0 or faces.max()>=len(vertices):raise ValueError('Invalid public OBJ vertices/indices')
    return vertices,faces




@lru_cache(maxsize=4)
def _mesh_hashes(path):
    path=Path(path);files={path}
    for mesh in ET.parse(path).getroot().findall('link/visual/geometry/mesh'):
        files.add((path.parent/mesh.get('filename')).resolve())
    return {str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(files)}

"""Compatibility exports; implementation belongs to its benchmark package."""
_COMPAT_EXPORTS = {'_model': 'mobilerua.perception.b1k.self_visibility', 'PublicRobotSelfMask': 'mobilerua.perception.b1k.self_visibility'}
def __getattr__(name):
    from importlib import import_module
    if name not in _COMPAT_EXPORTS:
        raise AttributeError(name)
    return getattr(import_module(_COMPAT_EXPORTS[name]), name)
