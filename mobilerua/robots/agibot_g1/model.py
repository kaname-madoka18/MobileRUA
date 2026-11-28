"""G1 named units and FK from the pinned public robot, independent of B1K."""
import hashlib
from functools import cached_property
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation
from mobilerua.robots.agibot_g1.kinematics import URDFTree
from mobilerua.perception.localization.rab.public_pose import map_from_base

ASSETS = Path(__file__).resolve().parent / 'assets'
CONTRACT = json.loads((ASSETS/'robot_contract.json').read_text())
COMMANDS = tuple(CONTRACT['command_order'])
STATE_NAMES = tuple(j['name'] for j in CONTRACT['state_joints'])
ARMS = {side: tuple(CONTRACT['arms'][side]) for side in ('left', 'right')}
TCP = {'left': 'gripper_l_center_link', 'right': 'gripper_r_center_link'}


def array(value, size, label):
    a = np.asarray(value, float)
    if a.shape != (size,) or not np.isfinite(a).all():
        raise ValueError('Expected finite '+label)
    return a


def make_urdf(destination):
    """Lossless body-frame conversion of the public arm-only MuJoCo tree."""
    source = ET.parse(ASSETS/'robot_arm_kinematics.xml').getroot()
    robot = ET.Element('robot', name='rab_agibot_g1')
    def visit(body, parent=None):
        name = body.get('name')
        ET.SubElement(robot, 'link', name=name)
        if parent is not None:
            node = body.find('joint')
            kind = 'fixed' if node is None else 'prismatic' if node.get('type') == 'slide' else 'revolute'
            joint = ET.SubElement(robot, 'joint', name=('fixed_'+name if node is None else node.get('name')), type=kind)
            ET.SubElement(joint, 'parent', link=parent)
            ET.SubElement(joint, 'child', link=name)
            quat = np.fromstring(body.get('quat', '1 0 0 0'), sep=' ')
            rpy = Rotation.from_quat(quat, scalar_first=True).as_euler('xyz')
            ET.SubElement(joint, 'origin', xyz=body.get('pos', '0 0 0'), rpy=' '.join(map(str, rpy)))
            if node is not None:
                if np.any(np.fromstring(node.get('pos', '0 0 0'), sep=' ')):
                    raise ValueError('Nonzero joint pivot needs explicit conversion')
                low, high = np.fromstring(node.get('range'), sep=' ')
                ET.SubElement(joint, 'axis', xyz=node.get('axis', '0 0 1'))
                ET.SubElement(joint, 'limit', lower=str(low), upper=str(high), effort='1000', velocity='1.0')
        for child in body.findall('body'):
            visit(child, name)
    visit(source.find('worldbody/body'))
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    ET.indent(robot)
    ET.ElementTree(robot).write(destination, encoding='unicode')
    return destination


class G1Model:
    def __init__(self, directory, calibration=None):
        self.urdf = make_urdf(Path(directory)/'g1.urdf')
        self.tree = URDFTree(self.urdf)
        self.calibration = {} if calibration is None else json.loads(Path(calibration).read_text())
        self.self_primitives=json.loads((ASSETS/'robot_self_primitives.json').read_text())['geometry']

    @cached_property
    def self_collision(self):
        from mobilerua.planning.rab.self_collision import SelfCollision
        return SelfCollision(self)

    @cached_property
    def body_collision_diagnostic(self):
        from mobilerua.planning.rab.self_collision import SelfCollision
        return SelfCollision(self,include_body=True)

    @staticmethod
    def validate_joints(joints):
        if set(joints) != set(STATE_NAMES) or not np.isfinite(list(joints.values())).all():
            raise ValueError('All 34 measured G1 joints are required')

    def fk(self, observation, link, *, frame='map'):
        self.validate_joints(observation['joints'])
        pose = self.tree.fk(link, observation['joints'])
        if frame == 'base':
            return pose
        if frame != 'map':
            raise ValueError('Expected map/base frame')
        base = observation['base_state']
        return map_from_base(base['position_world_m'], base['orientation_world_xyzw']) @ pose

    def camera(self, observation, camera='head', *, frame='map'):
        info = self.calibration['cameras'][camera]
        return self.fk(observation, info['link'], frame=frame) @ np.asarray(info['link_from_optical'])

    def hand_frames(self,observation):
        """Forward kinematics of public hand links, including measured mimic joints."""
        geometry=self.calibration.get('hand_geometry',{})
        frames={f'gripper_{s}_base_link':self.fk(observation,f'gripper_{s}_base_link',frame='base')for s in ('l','r')}
        pending=[j for j in geometry.get('joints',[])if j['enabled']and not j['exclude_from_articulation']]
        while pending:
            remaining=[];progress=False
            for j in pending:
                if j['parent']not in frames:remaining.append(j);continue
                if j['child']in frames:continue
                movement=np.eye(4)
                if j['type']in ('revolute','prismatic'):
                    if j['name']not in observation['joints']:remaining.append(j);continue
                    axis=np.eye(3)['XYZ'.index(j['axis'])];q=observation['joints'][j['name']]
                    if j['type']=='revolute':movement[:3,:3]=Rotation.from_rotvec(axis*q).as_matrix()
                    else:movement[:3,3]=axis*q
                elif j['type']!='fixed':continue
                frames[j['child']]=frames[j['parent']]@np.asarray(j['frame0'])@movement@np.linalg.inv(j['frame1'])
                progress=True
            if not progress:break
            pending=remaining
        return frames

    def robot_pixels(self,observation,camera,shape):
        """Public FK silhouette for RGB visibility only; never a planning constraint."""
        from mobilerua.perception.rab.robot_self_mask import ray_entry
        self.validate_joints(observation['joints'])
        h,w=shape
        if min(h,w)<=0:raise ValueError('Invalid RGB dimensions')
        stride=4;rows,cols=np.mgrid[:h:stride,:w:stride]
        k=self.intrinsic(camera,w,h);pose=self.camera(observation,camera,frame='base')
        rays=np.column_stack([(cols.ravel()-k[0,2])/k[0,0],
            (rows.ravel()-k[1,2])/k[1,1],np.ones(rows.size)])@pose[:3,:3].T
        rays/=np.linalg.norm(rays,axis=1)[:,None];origin=pose[:3,3]
        masked=np.zeros(rows.size,bool);camera_link=self.calibration['cameras'][camera]['link']
        for geometry in self.self_primitives:
            if geometry['body']==camera_link:continue
            local=np.eye(4)
            local[:3,:3]=Rotation.from_quat(geometry['quat'],scalar_first=True).as_matrix()
            local[:3,3]=geometry['pos']
            pose_shape=self.tree.fk(geometry['body'],observation['joints'])@local
            masked|=np.isfinite(ray_entry((origin-pose_shape[:3,3])@pose_shape[:3,:3],
                rays@pose_shape[:3,:3],geometry['type'],geometry['size']))
        frames=self.hand_frames(observation)
        for name,bounds in self.calibration.get('hand_geometry',{}).get('bounds',{}).items():
            if name not in frames or name==camera_link:continue
            low,high=np.asarray(bounds);pose_shape=frames[name].copy()
            pose_shape[:3,3]+=pose_shape[:3,:3]@((low+high)/2)
            masked|=np.isfinite(ray_entry((origin-pose_shape[:3,3])@pose_shape[:3,:3],
                rays@pose_shape[:3,:3],'box',(high-low)/2))
        return masked.reshape(rows.shape).repeat(stride,axis=0).repeat(stride,axis=1)[:h,:w]

    def pad_geometry(self,observation,arm):
        """Measured public distal-mesh references, independent of scene objects."""
        if arm not in ARMS:raise ValueError('Expected left/right arm')
        side='l'if arm=='left'else'r'
        bounds=self.calibration.get('hand_geometry',{}).get('bounds',{})
        names=[f'gripper_{side}_{part}_link4'for part in ('inner','outer')]
        if any(n not in bounds for n in names):raise ValueError('Public finger mesh calibration unavailable')
        frames=self.hand_frames(observation);tcp=self.fk(observation,TCP[arm],frame='base')
        centers=[];ranges=[]
        for name in names:
            if name not in frames:raise ValueError('Measured finger FK unavailable')
            low,high=np.asarray(bounds[name],float);relative=np.linalg.inv(tcp)@frames[name]
            center=(relative@np.r_[(low+high)/2,1.])[:3];centers.append(center)
            corners=np.array([[x,y,z]for x in (low[0],high[0])for y in (low[1],high[1])for z in (low[2],high[2])])
            corners=corners@relative[:3,:3].T+relative[:3,3]
            ranges.append([float(corners[:,0].min()),float(corners[:,0].max())])
        ranges.sort(key=lambda r:sum(r))
        return dict(arm=arm,pad_centers_tcp=np.asarray(centers).tolist(),
            pad_midpoint_tcp=np.mean(centers,axis=0).tolist(),
            inner_gap_estimate_m=max(0.,ranges[1][0]-ranges[0][1]),
            source='public distal visual-mesh bounds and current measured hand FK',
            approximation=True,changes_during_closure=True)

    def contact_target(self,observation,arm,center,rotation):
        """Explicit TCP target that aligns current pad midpoint to a contact center."""
        reference=self.pad_geometry(observation,arm)
        xyz=np.asarray(center,float)-np.asarray(rotation,float)@np.asarray(reference['pad_midpoint_tcp'])
        return dict(tcp_xyz=xyz.tolist(),contact_center_xyz=np.asarray(center).tolist(),pad_reference=reference)

    def state(self, observation):
        result=dict(joints=observation['joints'], base=observation['base_state'],
            tcp={side: self.fk(observation, link).tolist() for side, link in TCP.items()},
            joint_units='body lift metres; all angular joints radians',
            payload_collision_envelope='disabled',manipulation_collision_checking=False,
            manipulation_planner='g1_damped_least_squares')
        if self.calibration.get('hand_geometry',{}).get('bounds'):
            result['gripper_reference']={side:self.pad_geometry(observation,side)for side in ARMS}
        return result

    def intrinsic(self,camera,width,height):
        """Match Isaac Camera.get_intrinsics_matrix using actual RGB resolution."""
        info=self.calibration['cameras'][camera]
        if info['projection']!='perspective'or info['lens_model']!='pinhole':
            raise ValueError('Only the public pinhole camera is calibrated')
        if abs(info['horizontal_aperture_offset'])+abs(info['vertical_aperture_offset'])>1e-8:
            raise ValueError('Noncentral aperture requires explicit camera calibration')
        focal=info['focal_length'];ha=info['horizontal_aperture'];va=info['vertical_aperture']
        if min(width,height,focal,ha,va)<=0:raise ValueError('Invalid simulator intrinsics')
        return np.array([[width*focal/ha,0.,width*.5],
                         [0.,height*focal/va,height*.5],[0.,0.,1.]])

    @staticmethod
    def row(held, forward=0., yaw_rate=0.):
        if set(held) != set(COMMANDS):
            raise ValueError('Exactly 20 explicit held command targets required')
        values = [float(held[name]) for name in COMMANDS]+[float(forward), float(yaw_rate)]
        if not np.isfinite(values).all():
            raise ValueError('Nonfinite raw22 command')
        return values
