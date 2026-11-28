"""R1Pro capture self visibility over shared mesh/ray algorithms."""
from functools import lru_cache
from pathlib import Path
import time
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial import ConvexHull
from mobilerua.robots.r1_pro.common.kinematics import _rpy
from mobilerua.perception.b1k.common.self_visibility import _obj, _bvh, _cast_link, _mesh_hashes

@lru_cache(maxsize=4)
def _model(path):
    path=Path(path);root=ET.parse(path).getroot();model=[]
    for link in root.findall('link'):
        name=link.get('name')
        if name=='zed_link':continue
        vertices=[];faces=[];offset=0
        for visual in link.findall('visual'):
            mesh=visual.find('geometry/mesh')
            if mesh is None:continue
            source=path.parent/mesh.get('filename')
            if source.suffix.lower()!='.obj':raise ValueError('Unsupported public mesh format: '+str(source))
            v,f=_obj(source);v*=np.fromstring(mesh.get('scale','1 1 1'),sep=' ')
            org=visual.find('origin')
            if org is not None:v=np.einsum('ij,nj->ni',_rpy(np.fromstring(org.get('rpy','0 0 0'),sep=' ')),v,optimize=False)+np.fromstring(org.get('xyz','0 0 0'),sep=' ')
            vertices.append(v);faces.append(f+offset);offset+=len(v)
        if not vertices:continue
        v=np.concatenate(vertices);f=np.concatenate(faces);triangles=v[f]
        # Convex enclosure is used ONLY to conservatively EXCLUDE a link around
        # the camera, never to generate hits/mask pixels or fill mesh holes.
        hull=None
        if len(v)>=4 and np.linalg.matrix_rank(np.cov(v.T))==3:hull=ConvexHull(v).equations
        model.append((name,v,f,triangles,hull,_bvh(triangles)))
    if not model:raise ValueError('No public visual triangle geometry found')
    return model


class PublicRobotSelfMask:
    NEAR_CLIP_M=.03
    FOREGROUND_TOLERANCE_M=.02

    def __init__(self,kin,urdf_path=None,backend="numba",gpu_index=None):
        started=time.perf_counter()
        self.kin=kin
        if urdf_path is None:
            from mobilerua.robots.r1_pro.paths import robot_urdf
            urdf_path=robot_urdf()
        if urdf_path is None:raise ValueError('Public robot URDF not found; supply urdf_path')
        self.urdf_path=Path(urdf_path).resolve()
        self._geometry=_model(str(self.urdf_path))
        self._hashes=_mesh_hashes(str(self.urdf_path))
        self._open3d=None;self._renderer=None;self._backend_reason=None
        if backend=='open3d':
            import open3d as o3d
            self._open3d=o3d
        elif backend=='egl':
            from mobilerua.perception.b1k.common.robot_depth_renderer import RobotDepthRenderer
            self._renderer=RobotDepthRenderer([(item[0],item[1],item[2]) for item in self._geometry],
                gpu_index=gpu_index)
        elif backend!='numba':raise ValueError('Expected egl, numba or explicit open3d backend')
        self._build_seconds=time.perf_counter()-started

    def close(self):
        if self._renderer is not None:self._renderer.close()

    def compute(self,proprio,K,depth,base_from_camera=None,sampling_mode="center"):
        started=time.perf_counter()
        if sampling_mode not in ("center","official_square_padding_518"):
            raise ValueError("Unknown self visibility sampling_mode")
        q=np.asarray(proprio,float);K=np.asarray(K,float);depth=np.asarray(depth,float)
        if q.shape!=(65,) or not np.isfinite(q).all():raise ValueError('Expected finite public65 proprioception')
        if depth.ndim!=2 or K.shape!=(3,3) or not np.isfinite(K).all():raise ValueError('Expected HxW depth and finite 3x3 intrinsic')
        inverse=np.linalg.inv(K)
        t=self.kin.camera_fk('head',q[57:61]) if base_from_camera is None else np.asarray(base_from_camera,float)
        if (t.shape!=(4,4) or not np.isfinite(t).all() or not np.allclose(t[3],[0,0,0,1],atol=1e-7)
            or not np.allclose(t[:3,:3].T@t[:3,:3],np.eye(3),atol=1e-5)
            or not np.isclose(np.linalg.det(t[:3,:3]),1.,atol=1e-5)):
            raise ValueError('base_from_camera must be a finite rigid transform')
        h,w=depth.shape
        if min(h,w)<=0:raise ValueError('Expected a nonempty depth image')
        # Inverse-projective ray Z is affine in image coordinates. Checking its
        # four extrema avoids constructing half a million rays on the GPU path.
        corners=np.array([[0,0,1],[w-1,0,1],[0,h-1,1],[w-1,h-1,1]],float)
        corner_rays=corners@inverse.T
        if not np.isfinite(corner_rays).all() or np.any(corner_rays[:,2]<=1e-12):
            raise ValueError('Intrinsic produces invalid forward camera rays')
        if self._renderer is None:
            yy,xx=np.indices(depth.shape)
            pixels=np.c_[xx.ravel(),yy.ravel(),np.ones(depth.size)]
            rays=np.einsum('ij,nj->ni',inverse,pixels,optimize=False)
            rays/=rays[:,2:3] # Parameter is optical-axis depth, NOT Euclidean distance.
        qm=self.kin._qmap(q[57:61],q[3:11],'left');qm.update(self.kin._qmap(q[57:61],q[30:38],'right'))
        for arm,sl in [('left',slice(26,28)),('right',slice(53,55))]:
            qm.update(zip([f'{arm}_gripper_finger_joint1',f'{arm}_gripper_finger_joint2'],q[sl]))
        excluded=[{'link':'zed_link','reason':'source_camera_housing'}];active=[]
        for item in self._geometry:
            name,v,f,triangles,hull,bvh=item;link=self.kin.fk(name,qm)
            origin=link[:3,:3].T@(t[:3,3]-link[:3,3]);rotation=link[:3,:3].T@t[:3,:3]
            if hull is not None:
                distances=hull[:,:3]@origin+hull[:,3]
                if np.all(distances<=1e-9):
                    excluded.append({'link':name,'reason':'camera_inside_visual_convex_enclosure_exclusion_only'});continue
                # A camera within near-clip distance of all hull planes is
                # conservatively excluded; this can only remove candidate hits.
                if np.all(distances<=self.NEAR_CLIP_M):
                    excluded.append({'link':name,'reason':'camera_near_visual_enclosure_exclusion_only'});continue
            active.append((item,link,origin,rotation))
        if self._renderer is not None:
            camera_from_base=np.eye(4);camera_from_base[:3,:3]=t[:3,:3].T
            camera_from_base[:3,3]=-t[:3,:3].T@t[:3,3]
            robot_depth=self._renderer.render([(item[0],camera_from_base@link)
                for item,link,origin,rotation in active],K,depth.shape)
            backend='egl_opengl_urdf_gpu_rasterization'
        elif self._open3d is None:
            nearest=np.full(depth.size,np.inf)
            for item,link,origin,rotation in active:
                _cast_link(rays,origin,rotation,item[3],*item[5],nearest)
            backend='numba_exact_triangle_bvh_cpu_single_thread'
            robot_depth=nearest.reshape(depth.shape)
        else:
            o3d=self._open3d;scene=o3d.t.geometry.RaycastingScene(nthreads=1)
            for item,link,origin,rotation in active:
                v=np.einsum('ij,nj->ni',link[:3,:3],item[1],optimize=False)+link[:3,3]
                scene.add_triangles(o3d.core.Tensor(v.astype(np.float32)),o3d.core.Tensor(item[2].astype(np.uint32)))
            world=np.einsum('ij,nj->ni',t[:3,:3],rays,optimize=False)
            raypack=np.c_[np.broadcast_to(t[:3,3],world.shape),world].astype(np.float32)
            nearest=np.asarray(scene.cast_rays(o3d.core.Tensor(raypack),nthreads=1)['t_hit'].numpy(),float)
            backend='open3d_exact_triangle_cpu_single_thread'
            robot_depth=nearest.reshape(depth.shape)
        valid_hit=np.isfinite(robot_depth)&(robot_depth>self.NEAR_CLIP_M)
        valid_depth=np.isfinite(depth)&(depth>0.)
        mask=valid_hit&valid_depth&(depth>=robot_depth-self.FOREGROUND_TOLERANCE_M)
        center_mask=mask.copy()
        support=np.full(depth.shape,np.inf)
        native_body=None
        sampling={'sampling_mode':sampling_mode,'native_resolution':None,'kernel':None,
                  'padding':None,'scale':None}
        if sampling_mode=='official_square_padding_518':
            if self._renderer is not None:yy,xx=np.indices(depth.shape)
            h,w=depth.shape;side=max(h,w);left=(side-w)//2;top=(side-h)//2;scale=518./side
            image_transform=np.array([[scale,0.,left*scale],[0.,scale,top*scale],[0.,0.,1.]])
            native_K=image_transform@K
            native_body=np.full((518,518),np.inf)
            # A translated homogeneous image frame gives integer center +/- .5
            # rays without assuming diagonal K or discarding its third row.
            for dx,dy in [(0.,0.),(-.5,-.5),(.5,-.5),(-.5,.5),(.5,.5)]:
                shift=np.eye(3);shift[0,2]=-dx;shift[1,2]=-dy
                sampled=self.compute(q,shift@native_K,np.full((518,518),np.nan),t)['robot_depth']
                sampled=np.where(np.isfinite(sampled)&(sampled>self.NEAR_CLIP_M),sampled,np.inf)
                np.minimum(native_body,sampled,out=native_body)
            xn=(xx+left+.5)*scale-.5;yn=(yy+top+.5)*scale-.5
            x0=np.floor(xn).astype(int);y0=np.floor(yn).astype(int)
            fx=xn-x0;fy=yn-y0
            for dx,dy in [(0,0),(1,0),(0,1),(1,1)]:
                weight=(fx if dx else 1-fx)*(fy if dy else 1-fy)
                sample=native_body[np.clip(y0+dy,0,517),np.clip(x0+dx,0,517)]
                np.minimum(support,np.where(weight>0.,sample,np.inf),out=support)
            mask |= np.isfinite(support)&valid_depth&(depth>=support-self.FOREGROUND_TOLERANCE_M)
            sampling.update(native_resolution=[518,518],kernel='order1 bilinear; nonzero weights only; nearest boundary',
                            padding={'left':left,'top':top,'side':side},scale=scale,native_intrinsic=native_K.tolist(),
                            native_samples='integer center and four pixel-area corners +/-0.5',
                            limitations='Finite triangle-hit samples, not continuous footprint coverage; no native model depth inference')
        metadata={'backend':backend,'backend_fallback_reason':self._backend_reason,
                  'nthreads':1 if self._renderer is None else None,
                  'near_clip_m':self.NEAR_CLIP_M,'foreground_tolerance_m':self.FOREGROUND_TOLERANCE_M,
                  'ray_parameter':'camera_optical_z; full inverse K','excluded_links':excluded,
                  'active_links':len(active),'triangles':sum(len(x[0][2]) for x in active),
                  'near_clip_rejected_pixels':int((np.isfinite(robot_depth)&~valid_hit).sum()),
                  'body_hit_pixels':int(valid_hit.sum()),'masked_pixels':int(mask.sum()),
                  'foreground_preserved_pixels':int((valid_hit&valid_depth&~mask).sum()),
                  'static_geometry_build_seconds':self._build_seconds,'mesh_sha256':dict(self._hashes),
                  'center_masked_pixels':int(center_mask.sum()),
                  'support_additional_masked_pixels':int((mask&~center_mask).sum()),
                  **sampling,
                  'compute_seconds':time.perf_counter()-started,'source':'same-capture public FK and actual visual triangles',
                  'physically_verified':False,'historical_map_modified':False}
        if self._renderer is not None:
            metadata['gpu_rendering']=dict(self._renderer.metadata,**self._renderer.last_timing)
        result={'mask':mask,'robot_depth':robot_depth,'support_robot_depth':support,'metadata':metadata}
        if native_body is not None:result['native_body_depth']=native_body
        return result
