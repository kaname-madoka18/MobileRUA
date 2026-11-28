"""R1Pro adapters built only from the public URDF, sphere file and proprioception.

No simulator imports or scene object handles belong in this module. cuRobo uses
wxyz quaternions; the generated EEF transform matches URDFKinematics.eef_fk.
"""
from __future__ import annotations
from mobilerua.envs.b1k.profile import TCP_OFFSET_EEF_M
from mobilerua.planning.b1k.common.curobo_robot import active_trajectory, add_fixed

import copy
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from mobilerua.robots.r1_pro.base_limits import BASE_LINEAR_SPEED, BASE_YAW_RATE
import yaml

from mobilerua.robots.r1_pro.kinematics import URDFKinematics
from mobilerua.planning.b1k.curobo_protection import PROTECTION_LINK, PROTECTION_PLANE_Z, chassis_center, protection_radius


BASE_JOINTS = ('navigation_x', 'navigation_y', 'navigation_yaw')
BASE_ATTITUDE_JOINTS = ('navigation_z','navigation_tilt_yaw','navigation_tilt_pitch','navigation_tilt_roll')
ARM_JOINTS = URDFKinematics.ARM_JOINTS
TRUNK_JOINTS = URDFKinematics.TRUNK_JOINTS
FINGER_JOINTS = tuple(f'{arm}_gripper_finger_joint{i}'
                      for arm in ('left', 'right') for i in (1, 2))
ALL_JOINTS = (*BASE_JOINTS, *TRUNK_JOINTS, *ARM_JOINTS['left'],
              *ARM_JOINTS['right'], *FINGER_JOINTS)
MODEL_JOINTS = (*ALL_JOINTS, *BASE_ATTITUDE_JOINTS)
BODY_JOINTS = (*TRUNK_JOINTS, *ARM_JOINTS['left'], *ARM_JOINTS['right'])
MANIPULATION_JOINTS = (*BASE_JOINTS, *BODY_JOINTS)
# Joint-space Home and torso goals retain the coordinated body profile.
# Single-hand EEF goals use pitch plus the selected arm, with the other arm locked.
MANIPULATION_ACTIVE_JOINTS = (*TRUNK_JOINTS[:3], *ARM_JOINTS['left'], *ARM_JOINTS['right'])
MANIPULATION_LOCKED_JOINTS = (*BASE_JOINTS, TRUNK_JOINTS[3])


def reach_active_joints(arm):
    return (*TRUNK_JOINTS[:3], *ARM_JOINTS[arm])


def body_vector(proprio):
    q=np.asarray(proprio,float)
    if q.shape!=(65,) or not np.isfinite(q).all():raise ValueError('Expected finite proprio[65]')
    return np.r_[q[57:61],q[3:11],q[30:38]]


def with_body(proprio, bodies):
    bodies=np.asarray(bodies,float)
    if bodies.shape[-1:]!=(20,) or not np.isfinite(bodies).all():raise ValueError('Expected finite body targets[...,20]')
    q=np.broadcast_to(np.asarray(proprio,float),bodies.shape[:-1]+(65,)).copy()
    q[...,57:61]=bodies[...,:4];q[...,3:11]=bodies[...,4:12];q[...,30:38]=bodies[...,12:]
    return q


def navigation_posture(proprio, torso_target=None, arms_target=None):
    """Planning posture with the navigation-start body, without altering feedback."""
    q=np.asarray(proprio,float).copy()
    body_vector(q)  # Validate the public state before applying a lock.
    if torso_target is not None:
        target=np.asarray(torso_target,float)
        if target.shape!=(4,) or not np.isfinite(target).all():
            raise ValueError('Expected finite navigation torso_target[4]')
        q[57:61]=target
    if arms_target is not None:
        target=np.asarray(arms_target,float)
        if target.shape!=(16,) or not np.isfinite(target).all():
            raise ValueError('Expected finite navigation arms_target[16]')
        q[3:11]=target[:8];q[30:38]=target[8:]
    return q


def joint_values(proprio, base_pose=(0., 0., 0.), base_attitude=(0.,0.,0.)):
    q, pose = np.asarray(proprio, float), np.asarray(base_pose, float)
    if q.shape != (65,) or pose.shape != (3,) or not np.isfinite(q).all() or not np.isfinite(pose).all():
        raise ValueError('cuRobo requires finite proprio[65] and base_link pose[3]')
    values = np.r_[pose, q[57:61], q[3:11], q[30:38], q[26:28], q[53:55]]
    result=dict(zip(ALL_JOINTS, values.tolist()))
    from scipy.spatial.transform import Rotation
    from mobilerua.robots.r1_pro.base_frame import pose_matrix
    # Preserve the planar proxy under yaw while matching the simulator's XYZ root.
    planar=pose_matrix(pose)[:3,:3]
    correction=planar.T@pose_matrix(pose,base_attitude)[:3,:3]
    roll,pitch,yaw=Rotation.from_matrix(correction).as_euler('xyz')
    result.update(zip(BASE_ATTITUDE_JOINTS,[float(base_attitude[0]),yaw,pitch,roll]))
    return result


def joint_vector(names, proprio, base_pose=(0., 0., 0.), base_attitude=(0.,0.,0.)):
    values = joint_values(proprio, base_pose, base_attitude)
    return np.asarray([values[name] for name in names], dtype=np.float32)


def joint_velocity_vector(names, proprio, base_pose=(0., 0., 0.), base_attitude=(0.,0.,0.)):
    """Measured public qdot, ordered like the solver's active joints.

    The three navigation joints use map axes, whereas proprio[:2] is a
    body-frame velocity. Arm, torso and finger velocities are already joint
    derivatives. Do not replace moving starts with a stationary boundary.
    """
    q, pose = np.asarray(proprio, float), np.asarray(base_pose, float)
    if q.shape != (65,) or pose.shape != (3,) or not np.isfinite(q).all() or not np.isfinite(pose).all():
        raise ValueError('cuRobo requires finite proprio[65] and base_link pose[3]')
    c, s = np.cos(pose[2]), np.sin(pose[2])
    base = [c*q[0]-s*q[1], s*q[0]+c*q[1], q[2]]
    values = dict(zip(ALL_JOINTS, np.r_[base, q[61:65], q[11:19],
                                     q[38:46], q[28:30], q[55:57]].tolist()))
    values.update({name:0. for name in BASE_ATTITUDE_JOINTS})
    return np.asarray([values[name] for name in names], dtype=np.float32)



def prepare_robot(urdf_path, destination, *, navigation_protection_radius_m=0.,
                  maximum_linear_speed=BASE_LINEAR_SPEED, maximum_yaw_rate=BASE_YAW_RATE):
    """Write a derived URDF; never modify benchmark assets."""
    source, destination = Path(urdf_path).resolve(), Path(destination)
    radius=protection_radius(navigation_protection_radius_m)
    destination.mkdir(parents=True, exist_ok=True)
    root = ET.parse(source).getroot()
    # The observed robot state has no wheel-spin angles. The wheel collision
    # primitives are spheres and invariant to spin; bake that unobserved spin
    # into the derived model. This also avoids V2's continuous-joint parser
    # requiring a limit element that the valid source URDF does not contain.
    for joint in root.findall('joint'):
        if joint.get('type')=='continuous' and joint.get('name','').startswith('wheel_motor_joint'):
            joint.set('type','fixed')
    for node in root.findall('.//mesh'):
        filename = node.get('filename', '')
        if filename and not filename.startswith('package://') and not Path(filename).is_absolute():
            node.set('filename', str((source.parent/filename).resolve()))
    ET.SubElement(root, 'link', name='navigation_map')
    parent = 'navigation_map'
    for name, kind, axis, child, bound, speed in (
            ('navigation_x', 'prismatic', '1 0 0', 'navigation_x_link', 64., maximum_linear_speed),
            ('navigation_y', 'prismatic', '0 1 0', 'navigation_y_link', 64., maximum_linear_speed),
            ('navigation_yaw', 'revolute', '0 0 1', 'navigation_planar_base', 100., maximum_yaw_rate),
            ('navigation_z','prismatic','0 0 1','navigation_z_link',64.,maximum_linear_speed),
            ('navigation_tilt_yaw','revolute','0 0 1','navigation_tilt_yaw_link',100.,maximum_yaw_rate),
            ('navigation_tilt_pitch','revolute','0 1 0','navigation_tilt_pitch_link',100.,maximum_yaw_rate),
            ('navigation_tilt_roll','revolute','1 0 0','base_link',100.,maximum_yaw_rate)):
        if child != 'base_link':ET.SubElement(root, 'link', name=child)
        j = ET.SubElement(root, 'joint', name=name, type=kind)
        ET.SubElement(j, 'parent', link=parent)
        ET.SubElement(j, 'child', link=child)
        ET.SubElement(j, 'axis', xyz=axis)
        ET.SubElement(j, 'limit', lower=str(-bound), upper=str(bound), effort='1000', velocity=str(speed))
        parent = child
    for arm in ('left', 'right'):
        add_fixed(root, arm+'_eef_link', arm+'_gripper_link', '0 0 -0.06', '0 3.141592653589793 0')
        # Plan the near-root grasp centre directly. Subtracting an offset along
        # the initial approach is wrong when the solver may rotate the tool.
        add_fixed(root, arm+'_tcp', arm+'_eef_link', f'0 0 {TCP_OFFSET_EEF_M}', '0 0 0')
        add_fixed(root, arm+'_finger_pad', arm+'_gripper_finger_link1', '.00017 -.01175 -.03963', '0 0 0')
    if radius:
        xy=chassis_center(source)
        add_fixed(root,PROTECTION_LINK,'navigation_planar_base',
            ' '.join(str(float(v)) for v in (*xy,PROTECTION_PLANE_Z)),'0 0 0')
    output = destination/'r1pro_navigation.urdf'
    ET.indent(root)
    ET.ElementTree(root).write(output, encoding='unicode', xml_declaration=True)
    legacy = yaml.safe_load((source.parent.parent/'curobo/r1pro_description_curobo_default.yaml').read_text())
    kinematics=legacy['robot_cfg']['kinematics']
    public=yaml.safe_load((source.parent.parent/'r1pro.yaml').read_text())
    # Preserve full public convex-volume coverage while removing the empty
    # corners of the old shoulder spheres and the uncovered torso/fingers. All native pair exclusions,
    # padding and acceptance thresholds remain unchanged.
    from mobilerua.config.b1k.paths import ROOT
    r1pro_root=(ROOT/'mobilerua/robots/r1_pro/assets/r1pro').resolve(strict=True)
    cover=json.loads((r1pro_root/'curobo/conservative_sphere_cover.json').read_text())
    expected={'left_arm_link1','right_arm_link1','torso_link1','torso_link2','torso_link3','torso_link4','zed_link'}|{f'{a}_gripper_finger_link{i}' for a in ('left','right') for i in (1,2)}
    if set(cover['spheres'])!=expected:
        raise ValueError('Unexpected conservative cover links')
    mesh_dir=(r1pro_root/'urdf/meshes').resolve(strict=True)
    for name,expected_sha in cover['mesh_sha256'].items():
        mesh=(mesh_dir/Path(name).name).resolve(strict=True)
        if not mesh.is_relative_to(mesh_dir) or hashlib.sha256(mesh.read_bytes()).hexdigest()!=expected_sha:
            raise ValueError('Conservative sphere cover mesh changed: '+name)
    for link,values in cover['spheres'].items():
        array=np.asarray([[*sphere['center'],sphere['radius']] for sphere in values],float)
        if array.ndim!=2 or array.shape[1:]!=(4,) or len(array)<1 or not np.isfinite(array).all() or (array[:,3]<=0).any():
            raise ValueError('Invalid conservative sphere cover')
        kinematics['collision_spheres'][link]=copy.deepcopy(values)
        if link not in kinematics['collision_link_names']:
            kinematics['collision_link_names'].append(link)
    kinematics['collision_sphere_cover']=dict(version=cover['version'],
        construction=cover['construction'],padding_m=cover['padding_m'],mesh_sha256=cover['mesh_sha256'])
    # Preserve the simulator's public, structural contact exclusions. The
    # older sphere YAML omits several fixed housing/camera adjacency pairs.
    for a,b in public.get('disabled_collision_pairs',[]):
        pairs=kinematics['self_collision_ignore'].setdefault(a,[])
        if b not in pairs:pairs.append(b)
    # Directly populated attachment spheres need the same local grasp-contact
    # exclusions as native attachment APIs. The wrist/camera housing is rigidly
    # adjacent to the palm (R1 wrist links 6/7). Keep forearm, torso and
    # opposite-arm checks active.
    for arm in ('left','right'):
        attached='attached_object_'+arm+'_eef_link'
        pairs=kinematics['self_collision_ignore'].setdefault(attached,[])
        for part in ('gripper_link','gripper_finger_link1','gripper_finger_link2',
                     'realsense_link','arm_link6','arm_link7'):
            link=arm+'_'+part
            if link not in pairs:pairs.append(link)
    if radius:
        physical_links=list(kinematics['collision_link_names'])
        kinematics['collision_link_names'].append(PROTECTION_LINK)
        kinematics['collision_spheres'][PROTECTION_LINK]=[dict(center=[0.,0.,0.],radius=radius)]
        # The proxy is a planar constraint, not a physical self-collision body.
        kinematics['self_collision_ignore'][PROTECTION_LINK]=physical_links
    return str(output.resolve()),kinematics


def arm_collision_links(sphere_config, arm):
    return [name for name in sphere_config['collision_link_names']
        if name.startswith(arm+'_') or name.startswith('attached_object_'+arm+'_')]


def scope_self_collision(kinematics, arm):
    """Keep native self-collision pairs involving the moving arm only."""
    moving=set(arm_collision_links(kinematics,arm))
    fixed=set(kinematics['collision_link_names'])-moving
    ignored=kinematics['self_collision_ignore']
    for name in fixed:
        ignored[name]=sorted(set(ignored.get(name,())) | (fixed-{name}))


def robot_config(urdf_path, sphere_config, *, profile='full', proprio=None, base_pose=(0., 0., 0.),held_arms=(),base_attitude=(0.,0.,0.)):
    """Convert the public V1 sphere description to V2 with zero extra padding."""
    q = np.zeros(65) if proprio is None else np.asarray(proprio, float)
    values = joint_values(q, base_pose, base_attitude)
    if profile == 'full':active, tools = MODEL_JOINTS, ['base_link', 'left_eef_link', 'right_eef_link']
    elif profile == 'base':active, tools = BASE_JOINTS, ['base_link']
    elif profile == 'navigation':
        held_arms=tuple(held_arms)
        if any(a not in ARM_JOINTS for a in held_arms):raise ValueError('Invalid holding arm')
        # Native Home preparation either arrived or released its bounded try.
        # Travel locks the entire measured body; obstacles cannot raise an arm.
        active=BASE_JOINTS
        tools=['base_link','torso_link4']
    elif profile in ('left', 'right', 'left_pad', 'right_pad'):
        arm = profile.split('_')[0]
        active, tools = ARM_JOINTS[arm], [arm+('_finger_pad' if profile.endswith('_pad') else '_eef_link')]
    elif profile in ('left_single', 'right_single', 'left_single_pad', 'right_single_pad'):
        arm = profile.split('_')[0]
        active, tools = ARM_JOINTS[arm], [arm+('_finger_pad' if profile.endswith('_pad') else '_tcp')]
    elif profile in ('left_reach', 'right_reach', 'left_reach_pad', 'right_reach_pad'):
        arm = profile.split('_')[0]
        active = reach_active_joints(arm)
        tools = [arm+('_finger_pad' if profile.endswith('_pad') else '_tcp')]
    elif profile in ('left_whole', 'right_whole', 'left_whole_pad', 'right_whole_pad'):
        arm = profile.split('_')[0]
        # Native locks hold the current chassis pose and torso yaw. The three
        # sagittal pitch joints and both arms may cooperate; fingers keep intent.
        active = MANIPULATION_ACTIVE_JOINTS
        tools = [arm+('_finger_pad' if profile.endswith('_pad') else '_tcp')]
    elif profile == 'torso_whole':
        active, tools = MANIPULATION_ACTIVE_JOINTS, ['torso_link4']
    elif profile.startswith('joint_state:'):
        from mobilerua.robots.r1_pro.joint_state import profile_joints
        active = profile_joints(profile)
        tools = ['left_tcp', 'right_tcp', 'torso_link4']
    else:raise ValueError('Unsupported cuRobo robot profile: '+str(profile))
    kin = {k:copy.deepcopy(sphere_config[k]) for k in (
        'collision_link_names', 'collision_spheres', 'extra_collision_spheres',
        'extra_links', 'self_collision_ignore')}
    if '_single' in profile:scope_self_collision(kin,profile.split('_')[0])
    # Wheel spin is immaterial to the public wheel spheres. No steering state
    # is included in public65, so use the same neutral-wheel model as BEV.
    locks = {f'steer_motor_joint{i}':0. for i in (1, 2, 3)}
    locks.update({name:value for name, value in values.items() if name not in active})
    kin.update(format_version=2., urdf_path=str(Path(urdf_path).resolve()),
        asset_root_path=str(Path(urdf_path).resolve().parent), base_link='navigation_map',
        tool_frames=tools, lock_joints=locks, collision_sphere_buffer=0.,
        self_collision_buffer={}, load_meshes=False,
        grasp_contact_link_names=[f'{arm}_{part}' for arm in ('left', 'right')
            for part in ('gripper_link', 'gripper_finger_link1', 'gripper_finger_link2')])
    kin['cspace'] = dict(joint_names=list(MODEL_JOINTS),
        default_joint_position=[values[n] for n in MODEL_JOINTS],
        cspace_distance_weight=[1.]*len(MODEL_JOINTS), null_space_weight=[1.]*len(MODEL_JOINTS),
        max_acceleration=3., max_jerk=50.)
    if '_reach' in profile:
        weights=[8. if n in TRUNK_JOINTS[:3] else 1. for n in MODEL_JOINTS]
        kin['cspace'].update(cspace_distance_weight=weights,null_space_weight=weights)
    if profile=='navigation':
        weights=[1. if n in BASE_JOINTS else 4. if n in TRUNK_JOINTS else 2. for n in MODEL_JOINTS]
        kin['cspace'].update(cspace_distance_weight=weights,null_space_weight=weights)
    return {'robot_cfg':{'kinematics':kin}}


def arm_action_targets(names, positions):
    values = dict(zip(names, np.asarray(positions, float).tolist()))
    return {arm:[values[n] for n in ARM_JOINTS[arm]] for arm in ('left', 'right')
            if all(n in values for n in ARM_JOINTS[arm])}
