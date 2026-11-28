"""Metric two-view geometry from explicit public camera intrinsics and poses."""
import numpy as np


def triangulate(intrinsic_a,pose_a,pixel_a,intrinsic_b,pose_b,pixel_b,
                *,maximum_miss=.015,minimum_angle_degrees=3.):
    def ray(k,t,pixel):
        k=np.asarray(k,float);t=np.asarray(t,float);rc=np.asarray(pixel,float)
        if k.shape!=(3,3)or t.shape!=(4,4)or rc.shape!=(2,)or not np.isfinite(k).all()or not np.isfinite(t).all()or not np.isfinite(rc).all():
            raise ValueError('Invalid calibrated camera or row/col pixel')
        d=t[:3,:3]@np.linalg.solve(k,[rc[1],rc[0],1.]);d/=np.linalg.norm(d)
        return t[:3,3],d
    a,x=ray(intrinsic_a,pose_a,pixel_a);b,y=ray(intrinsic_b,pose_b,pixel_b)
    angle=float(np.rad2deg(np.arccos(np.clip(abs(x@y),0,1))))
    if np.linalg.norm(a-b)<.005 or angle<minimum_angle_degrees:
        raise ValueError('Insufficient camera baseline or nearly parallel rays')
    distances=np.linalg.lstsq(np.column_stack([x,-y]),b-a,rcond=None)[0]
    if np.any(distances<=0):raise ValueError('Correspondence triangulates behind a camera')
    p=a+x*distances[0];q=b+y*distances[1];miss=float(np.linalg.norm(p-q))
    if miss>maximum_miss:raise ValueError('Pixel correspondence miss %.4f m exceeds %.4f m'%(miss,maximum_miss))
    return dict(xyz=((p+q)/2).tolist(),ray_miss_m=miss,ray_angle_degrees=angle,
        source='calibrated public RGB ray intersection; no scene truth or depth scaling')


def project(intrinsic,pose,xyz):
    t=np.asarray(pose,float);point=t[:3,:3].T@(np.asarray(xyz,float)-t[:3,3])
    if point[2]<=0:return None
    uv=np.asarray(intrinsic)@point
    return dict(pixel_rc=[float(uv[1]/uv[2]),float(uv[0]/uv[2])],camera_depth_m=float(point[2]))
