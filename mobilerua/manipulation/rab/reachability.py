"""Public G1 geometry for contact previews; no scene labels or task bindings."""
import numpy as np
from scipy.spatial.transform import Rotation
from mobilerua.planning.rab.body import LIFT_JOINT
from mobilerua.planning.rab.joints import PITCH_JOINT


def matches_failed_motion(failure, arm, tcp_xyz, base_xy, body_pose, joint_targets):
    """Same current-episode geometric comparison used by contact previews."""
    return bool(failure['arm']==arm and
        np.linalg.norm(np.asarray(failure['tcp_xyz'])-tcp_xyz)<.12 and
        np.linalg.norm(np.asarray(failure['base_xy'])-base_xy)<.15 and
        abs(failure['body_pose'][LIFT_JOINT]-body_pose[LIFT_JOINT])<.04 and
        abs(failure['body_pose'][PITCH_JOINT]-body_pose[PITCH_JOINT])<.10 and
        joint_targets and all(abs(v-failure['joint_targets'].get(n,v+1))<.15
                              for n,v in joint_targets.items()))


def at_stance(observation, xy, yaw, height=None, pitch=None):
    synthetic = dict(observation, joints=dict(observation['joints']),
                     base_state=dict(observation['base_state']))
    base = observation['base_state']
    state = synthetic['base_state']
    state['position_world_m'] = [float(xy[0]), float(xy[1]), base['position_world_m'][2]]
    rotation = Rotation.from_euler('z', yaw-base['yaw_world_unwrapped_rad'])
    state['orientation_world_xyzw'] = (rotation*Rotation.from_quat(base['orientation_world_xyzw'])).as_quat().tolist()
    state['yaw_world_unwrapped_rad'] = float(yaw)
    if height is not None:
        synthetic['joints'][LIFT_JOINT] = float(height)
    if pitch is not None:
        synthetic['joints'][PITCH_JOINT] = float(pitch)
    return synthetic


def arm_span(model, side):
    suffix = 'l' if side == 'left' else 'r'
    shoulder = 'arm_'+suffix+'_link1'
    link = 'gripper_'+suffix+'_center_link'
    length = 0.
    while link != shoulder:
        joint = model.tree.parent_joint[link]
        length += float(np.linalg.norm(joint.origin[:3, 3]))
        link = joint.parent
    return shoulder, length


def reach_diagnostics(model, observation, side, target, span):
    shoulder_link, length = span
    shoulder = model.fk(observation, shoulder_link)[:3, 3]
    distance = float(np.linalg.norm(np.asarray(target)-shoulder))
    return dict(shoulder_xyz=shoulder.tolist(), shoulder_to_tcp_m=distance,
                arm_length_upper_bound_m=length, reach_margin_m=length-distance,
                body_height_m=float(observation['joints'][LIFT_JOINT]),
                body_pitch_rad=float(observation['joints'][PITCH_JOINT]))


def body_pitches(observation, limits):
    low, high = limits[PITCH_JOINT]
    current = float(np.clip(observation['joints'][PITCH_JOINT],low,high))
    values = [current, *np.linspace(low, high, 4).tolist()]
    result = []
    for value in values:
        if not any(abs(value-old)<1e-5 for old in result):result.append(value)
    return result


def lift_heights(model, observation, center, side, limits, span):
    current = float(observation['joints'][LIFT_JOINT])
    shoulder = model.fk(observation, span[0])[:3, 3]
    low, high = limits[LIFT_JOINT]
    aligned = float(np.clip(current+float(center[2])-shoulder[2], low, high))
    values = [current, (current+aligned)/2, aligned, low, high]
    result = []
    for value in values:
        value = float(np.clip(value, low, high))
        if not any(abs(value-old) < 1e-5 for old in result):
            result.append(value)
    return result


def contact_rotations(current, shoulder, center):
    """Keep current rotation first, then side/downward approaches and wrist rolls."""
    result = [('current', np.asarray(current))]
    horizontal = np.asarray(center)-np.asarray(shoulder)
    horizontal[2] = 0.
    if np.linalg.norm(horizontal) < 1e-8:
        horizontal = np.array([1., 0., 0.])
    horizontal /= np.linalg.norm(horizontal)
    directions = [('down', np.array([0., 0., -1.])), ('side', horizontal),
                  ('diagonal', (horizontal+np.array([0., 0., -1.]))/2**.5)]
    for label, z in directions:
        x = current[:, 0]-z*float(current[:, 0]@z)
        if np.linalg.norm(x) < 1e-6:
            x = current[:, 1]-z*float(current[:, 1]@z)
        x /= np.linalg.norm(x)
        y = np.cross(z, x)
        rotation = np.column_stack([x, y, z])
        result.extend([(label, rotation),
                       (label+'_roll90', np.column_stack([y, -x, z]))])
    return result
