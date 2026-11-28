"""Measured/planned R1Pro visual meshes, without touching simulator state."""
from functools import lru_cache
import hashlib
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from numba import njit

from mobilerua.perception.b1k.common.self_visibility import _obj
from mobilerua.robots.r1_pro.common.kinematics import _rpy
from mobilerua.robots.r1_pro.joint_state import named_positions


@lru_cache(maxsize=4)
def visual_model(urdf):
    path=Path(urdf);items=[];hashes={path.name:hashlib.sha256(path.read_bytes()).hexdigest()}
    for link in ET.parse(path).getroot().findall('link'):
        name=link.get('name')
        color=([44,123,229] if name.startswith('left_') else
            [233,145,44] if name.startswith('right_') else
            [60,68,80] if name in ('zed_link','base_link') else [174,186,201])
        for visual in link.findall('visual'):
            mesh=visual.find('geometry/mesh')
            if mesh is None:continue
            filename=mesh.get('filename');source=path.parent/filename
            vertices,faces=_obj(source)
            vertices*=np.fromstring(mesh.get('scale','1 1 1'),sep=' ')
            origin=visual.find('origin')
            if origin is not None:
                vertices=vertices@_rpy(np.fromstring(origin.get('rpy','0 0 0'),sep=' ')).T
                vertices+=np.fromstring(origin.get('xyz','0 0 0'),sep=' ')
            items.append((name,vertices,faces,np.asarray(color,float)))
            hashes[filename]=hashlib.sha256(source.read_bytes()).hexdigest()
    if not items:raise ValueError('URDF has no visual meshes for joint-state review')
    return items,hashes


@njit(cache=True,nogil=True)
def rasterize(image,depth,points,faces,colors):
    h,w=depth.shape
    for i in range(len(faces)):
        a,b,c=points[faces[i,0]],points[faces[i,1]],points[faces[i,2]]
        area=(b[1]-c[1])*(a[0]-c[0])+(c[0]-b[0])*(a[1]-c[1])
        if abs(area)<1e-9:continue
        x0=max(0,int(np.floor(min(a[0],b[0],c[0]))));x1=min(w-1,int(np.ceil(max(a[0],b[0],c[0]))))
        y0=max(0,int(np.floor(min(a[1],b[1],c[1]))));y1=min(h-1,int(np.ceil(max(a[1],b[1],c[1]))))
        for y in range(y0,y1+1):
            for x in range(x0,x1+1):
                u=((b[1]-c[1])*(x+.5-c[0])+(c[0]-b[0])*(y+.5-c[1]))/area
                v=((c[1]-a[1])*(x+.5-c[0])+(a[0]-c[0])*(y+.5-c[1]))/area
                if u<0 or v<0 or u+v>1:continue
                z=u*a[2]+v*b[2]+(1-u-v)*c[2]
                if z<depth[y,x]:
                    depth[y,x]=z
                    image[y,x]=colors[i]


def joint_values(q):
    values=named_positions(q)
    for arm,indices in (('left',range(24,26)),('right',range(49,51))):
        values.update({f'{arm}_gripper_finger_joint{i+1}':float(q[j]) for i,j in enumerate(indices)})
    return values
