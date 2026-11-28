"""G1 RGB masks, calibrated rays and explicit support planes; no depth model."""
from pathlib import Path
from uuid import uuid4
import hashlib
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
from mobilerua.perception.rab import mask_geometry as sight
from mobilerua.perception.rab.object_extent import object_geometry
from mobilerua.perception.rab.segmentation_client import SegmentationClient

CAMERAS=('head','left','right')


class Geometry:
    def __init__(self,session,sam_endpoint=None,*,segmenter=None):
        self.session=session;self.root=session.run/'rgb_geometry';self.root.mkdir(exist_ok=True)
        self.segmenter=segmenter or (SegmentationClient(sam_endpoint)if sam_endpoint else None)
        if session.cfg.get('support_z')is not None:
            raise ValueError('RAB support planes must be derived from current public RGB features')

    def view(self,camera):
        if camera not in CAMERAS:raise ValueError('Expected head/left/right camera')
        with Image.open(self.session.state['images'][camera])as image:w,h=image.size
        pose=self.session.model.camera(self.session.observation,camera)@np.diag([1.,-1.,-1.,1.])
        return sight.View(self.session.model.intrinsic(camera,w,h),pose,(h,w))

    def support_plane(self,point_ids):
        if len(point_ids)<3 or len(set(point_ids))!=len(point_ids):raise ValueError('Use at least three distinct current table features')
        points=[]
        for ident in point_ids:
            value=self.session.state.get('observed_points',{}).get(ident)
            if value is None or value['observation_id']!=self.session.state['observation_id']:
                raise ValueError('Unknown or stale support feature')
            if not value.get('correspondences'):raise ValueError('Support features must come from calibrated triangulation')
            points.append(value['xyz'])
        points=np.asarray(points,float)
        if points.shape!=(len(point_ids),3)or not np.isfinite(points).all():raise ValueError('Invalid support features')
        center=points.mean(axis=0)
        spread=np.linalg.svd(points[:,:2]-center[:2],compute_uv=False)
        if len(spread)<2 or spread[1]<.02:raise ValueError('Support features are nearly collinear or too close')
        if np.ptp(points[:,2])>.02:raise ValueError('This geometry model requires an approximately horizontal support plane')
        ident=uuid4().hex;plane=dict(plane_id=ident,z=float(np.median(points[:,2])),
            source='current public RGB triangulated support features',point_ids=list(point_ids),
            observation_id=self.session.state['observation_id'],episode_id=self.session.state['episode_id'])
        self.session.state.setdefault('support_planes',{})[ident]=plane;self.session.record()
        return plane

    def plane(self,ident):
        plane=self.session.state.get('support_planes',{}).get(ident)
        if plane is None or plane['episode_id']!=self.session.state['episode_id']:
            raise ValueError('Unknown support plane; triangulate visible support features first')
        if plane.get('source')!='current public RGB triangulated support features':
            raise ValueError('RAB support planes must be derived from current public RGB features')
        return plane

    def segment(self,*,camera='head',text_prompt=None,point=None,min_score=.2):
        if camera not in CAMERAS:raise ValueError('Expected head/left/right camera')
        if self.segmenter is None:raise ValueError('Configure --sam-endpoint for RGB segmentation')
        if bool(text_prompt)==(point is not None):raise ValueError('Supply exactly one text prompt or pixel')
        if text_prompt is not None and (not isinstance(text_prompt,str)or not text_prompt.strip()):
            raise ValueError('Supply a nonempty text prompt')
        if not np.isfinite(min_score)or not 0<=min_score<=1:raise ValueError('Invalid SAM3 score threshold')
        view=self.view(camera)
        if point is not None and (len(point)!=2 or any(type(x)is not int for x in point)
                or not(0<=point[0]<view.shape[0]and 0<=point[1]<view.shape[1])):
            raise ValueError('Pixel outside current RGB image')
        ident=uuid4().hex;path=self.root/(ident+'.mask.npy')
        result=self.segmenter.segment(self.session.state['images'][camera],path,
            text_prompt=text_prompt,point=point,min_score=min_score)
        if not result['found']:return dict(found=False,camera=camera,reason=result.get('reason'))
        mask=np.asarray(result['mask'],bool)
        if mask.shape!=view.shape or not mask.any():raise ValueError('SAM3 mask shape or contents invalid')
        if not path.exists():
            with path.open('xb')as stream:np.save(stream,mask,allow_pickle=False)
        rows,cols=np.nonzero(mask)
        value=dict(mask_id=ident,camera=camera,path=str(path),score=result.get('score'),
            box_rc=[int(rows.min()),int(cols.min()),int(rows.max()),int(cols.max())],
            observation_id=self.session.state['observation_id'],
            rgb_sha256=hashlib.sha256(Path(self.session.state['images'][camera]).read_bytes()).hexdigest())
        self.session.state.setdefault('object_masks',{})[ident]=value;self.session.record()
        return dict(found=True,**{k:v for k,v in value.items()if k!='path'})

    def mask(self,ident):
        value=self.session.state.get('object_masks',{}).get(ident)
        if value is None or value['observation_id']!=self.session.state['observation_id']:
            raise ValueError('Unknown or stale RGB mask')
        with Path(value['path']).open('rb')as stream:mask=np.load(stream,allow_pickle=False)
        view=self.view(value['camera'])
        if mask.shape!=view.shape:raise ValueError('Mask and current camera dimensions differ')
        return value,sight.Sight(view,mask,self.session.model.robot_pixels(self.session.observation,
            value['camera'],view.shape))

    def locate(self,support_plane_id,*,camera='head',text_prompt=None,mask_ids=None,min_score=.2,arm=None):
        if arm not in (None,'left','right'):raise ValueError('Expected left/right arm')
        plane=self.plane(support_plane_id)
        if camera not in CAMERAS:raise ValueError('Expected head/left/right camera')
        if bool(mask_ids)==bool(text_prompt):raise ValueError('Supply either current mask_ids or text_prompt')
        if mask_ids:
            inputs=[self.mask(ident)for ident in mask_ids]
        elif text_prompt:
            first=self.segment(camera=camera,text_prompt=text_prompt,min_score=min_score)
            if not first['found']:return first
            inputs=[self.mask(first['mask_id'])]
            spots=sight.seeds(inputs[0][1],plane['z'])
            for other in CAMERAS:
                if other==camera:continue
                candidate=self.segment(camera=other,text_prompt=text_prompt,min_score=min_score)
                candidates=[self.mask(candidate['mask_id'])]if candidate['found']else[]
                view=self.view(other);r,c,d=view.project(spots);tried=[]
                for row,col,depth in zip(r,c,d):
                    if not np.isfinite([row,col,depth]).all():continue
                    at=[int(round(float(row))),int(round(float(col)))]
                    if depth<=0 or not(0<=at[0]<view.shape[0]and 0<=at[1]<view.shape[1]):continue
                    if any(entry[1].mask[tuple(at)]for entry in candidates):continue
                    if any(np.linalg.norm(np.array(at)-old)<6 for old in tried):continue
                    if len(tried)>=3:break
                    tried.append(at);candidate=self.segment(camera=other,point=at,min_score=min_score)
                    if candidate['found']:candidates.append(self.mask(candidate['mask_id']))
                inputs.extend(candidates)
        else:raise ValueError('Supply text_prompt or current mask_ids')
        primary=[v for v in inputs if v[0]['camera']==camera]
        if len(primary)!=1:raise ValueError('Choose exactly one primary mask in the requested camera')
        others=[[s for meta,s in inputs if meta['camera']==name]for name in CAMERAS if name!=camera]
        measurement=sight.measure(primary[0][1],[group for group in others if group],base_z=plane['z'])
        if measurement is None:return dict(found=True,geometry_available=False,reason='Masks do not establish an object above this support plane')
        extent=object_geometry(measurement['points'],support_z=plane['z'])
        if extent is None:return dict(found=True,geometry_available=False,reason='Insufficient RGB object geometry')
        angle=np.deg2rad(extent['narrow_axis_deg']);x=np.array([np.cos(angle),np.sin(angle),0.]);z=np.array([0.,0.,-1.])
        rotation=np.column_stack([x,np.cross(z,x),z])
        ident=uuid4().hex;path=self.root/(ident+'.surface.npz')
        with path.open('xb')as stream:np.savez_compressed(stream,points=measurement['points'],rows=measurement['rows'],cols=measurement['cols'])
        value=dict(measurement_id=ident,camera=camera,support_plane_id=support_plane_id,
            observation_id=self.session.state['observation_id'],path=str(path),**extent,
            quaternion=Rotation.from_matrix(rotation).as_quat().tolist(),views=measurement['views'],
            match=measurement['match'],kind=measurement['kind'],height_is_guess=measurement['views']==1,
            source='RGB masks and explicit support geometry')
        if arm is not None:
            value.update(self.session.model.contact_target(self.session.observation,arm,extent['center_xyz'],rotation))
        self.session.state.setdefault('rgb_measurements',{})[ident]=value;self.session.record()
        return dict(found=True,geometry_available=True,**{k:v for k,v in value.items()if k!='path'})

    def back_project(self,row,col,camera='head',*,measurement_id=None,support_plane_id=None):
        if measurement_id is not None and support_plane_id is not None:
            raise ValueError('Supply one geometry source')
        view=self.view(camera)
        if type(row)is not int or type(col)is not int or not(0<=row<view.shape[0]and 0<=col<view.shape[1]):
            raise ValueError('Pixel outside current RGB image')
        if measurement_id is not None:
            value=self.session.state.get('rgb_measurements',{}).get(measurement_id)
            if value is None or value['observation_id']!=self.session.state['observation_id']or value['camera']!=camera:
                raise ValueError('Unknown, stale or camera-mismatched RGB measurement')
            with np.load(value['path'],allow_pickle=False)as data:
                distances=(data['rows']-row)**2+(data['cols']-col)**2;i=int(np.argmin(distances))
                if distances[i]>2.5**2:raise ValueError('Pixel does not identify this measured RGB object')
                xyz=data['points'][i]
            source='current RGB object mask geometry'
            provenance=dict(geometry_kind='rgb_object_surface',measurement_id=measurement_id,
                height_is_guess=value['height_is_guess'],views=value['views'])
        elif support_plane_id is not None:
            plane=self.plane(support_plane_id);xy,ok=view.on_plane(np.array([row]),np.array([col]),plane['z'])
            if not ok[0]:raise ValueError('Pixel ray does not meet the support plane in front of camera')
            xyz=np.r_[xy[0],plane['z']];source='explicit support plane assumption; not an object surface'
            provenance=dict(geometry_kind='support_plane_assumption',support_plane_id=support_plane_id)
        else:raise ValueError('RGB alone defines a ray: supply measurement_id or support_plane_id, or triangulate two views')
        value=dict(xyz=np.asarray(xyz).tolist(),pixel=[row,col],camera=camera,frame='map',
            point_id=uuid4().hex,observation_id=self.session.state['observation_id'],source=source,**provenance)
        self.session.state.setdefault('observed_points',{})[value['point_id']]=value;self.session.record()
        return value
