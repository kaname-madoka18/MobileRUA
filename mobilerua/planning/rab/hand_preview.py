"""Project the public hand model at a proposed TCP into the current RGB views."""
from itertools import product
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
from mobilerua.robots.agibot_g1.model import TCP
from mobilerua.perception.rab.calibrated_rays import project


def hand_preview(session, arm, endpoint):
    model=session.model;obs=session.observation
    bounds=model.calibration['hand_geometry']['bounds']
    frames=model.hand_frames(obs)
    tcp_inverse=np.linalg.inv(model.fk(obs,TCP[arm],frame='base'))
    target=np.eye(4)
    target[:3,:3]=Rotation.from_quat(endpoint['quaternion_xyzw']).as_matrix()
    target[:3,3]=endpoint['xyz']
    prefix='gripper_'+('l' if arm=='left' else 'r')+'_'
    corners={}
    for name,limits in bounds.items():
        if not name.startswith(prefix) or name not in frames:continue
        low,high=np.asarray(limits,float)
        local=np.asarray(list(product(*zip(low,high))))
        pose=target@tcp_inverse@frames[name]
        corners[name]=local@pose[:3,:3].T+pose[:3,3]
    pads=np.asarray(model.pad_geometry(obs,arm)['pad_centers_tcp'])
    pads=pads@target[:3,:3].T+target[:3,3]
    views={}
    for camera in ('head','left','right'):
        with Image.open(session.state['images'][camera]) as image:w,h=image.size
        intrinsic=model.intrinsic(camera,w,h);pose=model.camera(obs,camera)
        links={}
        for name,points in corners.items():
            projected=[project(intrinsic,pose,p) for p in points]
            pixels=[p['pixel_rc'] for p in projected if p is not None]
            links[name]=dict(corner_pixels_rc=[p['pixel_rc'] if p else None for p in projected],
                bbox_rc_min_max=[np.min(pixels,axis=0).tolist(),np.max(pixels,axis=0).tolist()] if pixels else None,
                all_corners_in_front=len(pixels)==8)
        views[camera]=dict(image_dimensions_wh=[w,h],links=links,
            pad_centers=[project(intrinsic,pose,p) for p in pads])
    return dict(arm=arm,observation_id=session.state['observation_id'],views=views,
        measured_gripper_rad=obs['joints']['idx41_gripper_l_outer_joint1' if arm=='left' else 'idx81_gripper_r_outer_joint1'],
        source='public hand mesh bounds, measured hand FK, current RGB camera calibration',
        approximation=True,endpoint_only=True,cameras='current observation poses',
        scene_geometry_checked=False,plan_admission_changed=False,
        guidance='Compare the palm and BOTH fingers with visible neighbors in multiple views. Image overlap is advisory. After changing opening, remeasure and preview again.')
