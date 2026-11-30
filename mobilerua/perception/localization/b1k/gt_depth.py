"""Calibrated RGB-D sensor depth validation and policy observation boundary."""
import hashlib
import json
from pathlib import Path

import numpy as np



def array_sha256(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def read_gt_intrinsic(sensor, render, *, record=None, max_render_attempts=8):
    """Wait only for the actual sensor calibration buffer; never step physics."""
    for attempt in range(max_render_attempts+1):
        try:
            value=sensor.intrinsic_matrix
        except AssertionError as error:
            if 'intrinsic matrix' not in str(error) or 'degenerate' not in str(error):raise
            reason=str(error)
        else:
            k=value.detach().cpu().numpy().copy()
            valid=(k.shape==(3,3) and np.isfinite(k).all() and k[0,0]>0 and k[1,1]>0
                   and np.allclose(k[2],[0,0,1]) and abs(np.linalg.det(k))>1e-9)
            if valid:
                if attempt and record:record(dict(event='GT_intrinsic_ready',render_refreshes=attempt,intrinsic=k.tolist(),physical_steps=0))
                return k
            reason='GT sensor intrinsic buffer returned an invalid calibration matrix'
        if record:record(dict(event='GT_intrinsic_not_ready',render_refreshes=attempt,reason=reason,physical_steps=0))
        if attempt==max_render_attempts:
            raise RuntimeError('GT intrinsic buffer did not become ready: '+reason)
        render()


def validate_gt_geometry(obs):
    """Validate the sensor contract; an empty usable-depth mask is a valid frame."""
    depth = np.asarray(obs['head_depth'])
    k = np.asarray(obs['head_intrinsic'])
    if (depth.ndim != 2 or depth.shape != np.asarray(obs['head_rgb']).shape[:2]
            or depth.dtype.kind != 'f'):
        raise ValueError('Linear sensor depth must align with the original head RGB')
    if (k.shape != (3, 3) or not np.isfinite(k).all() or k[0, 0] <= 0
            or k[1, 1] <= 0 or not np.allclose(k[2], [0, 0, 1])
            or abs(np.linalg.det(k)) < 1e-9):
        raise ValueError('Sensor depth requires its matching finite camera intrinsic matrix')
    valid = np.isfinite(depth) & (depth > .1) & (depth < 8.)
    # A nearby surface can fill the view below the existing 10cm mapping range.
    # Keep the original measurement and zero confidence so tracking/mapping can
    # handle missing geometry without terminating the policy request channel.
    return depth.copy(), k.copy(), valid.astype(np.float32)


def isolate_policy_observation(obs, geometry_source):
    """The sensor-depth mode is selected by the frozen run config, never by payload."""
    expected = {'proprio', *[f'{role}_{modality}' for role in
                ('head', 'left_wrist', 'right_wrist') for modality in ('rgb', 'depth')]}
    if geometry_source == 'gt_depth':
        expected.add('head_intrinsic')
    elif geometry_source != 'vggt':
        raise ValueError('Unsupported navigation_geometry_source')
    # Sensor intrinsics are public calibration for the wrist review images,
    # independent of the navigation depth source. The worker reads them with
    # read_gt_intrinsic before transport; do not admit sensor world poses.
    expected.update(name for name in ('left_wrist_intrinsic', 'right_wrist_intrinsic') if name in obs)
    # Both are part of the target evaluator's public robot observation.
    # Camera poses are relative to the robot; world/simulator poses stay out.
    expected.update(name for name in ('native_proprio', 'camera_relative_poses') if name in obs)
    if 'gripper_holding' in obs:
        flags=np.asarray(obs['gripper_holding'])
        if flags.shape!=(2,) or flags.dtype.kind!='b':
            raise ValueError('Gripper holding state must contain exactly two booleans')
        expected.add('gripper_holding')
    if 'gripper_contact_stability' in obs:
        evidence = obs['gripper_contact_stability']
        keys = {'stable', 'native_window_steps', 'samples', 'position_range_m', 'net_speed_m_s',
            'raw_finger_speed_m_s', 'criterion', 'wide_grasp_confirmed'}
        if ('gripper_holding' not in obs or not isinstance(evidence, tuple) or len(evidence) != 2
                or any(not isinstance(item, dict) or set(item) != keys for item in evidence)):
            raise ValueError('Gripper contact diagnostics must match the shared holding state')
        expected.add('gripper_contact_stability')
    if 'navigation_contact' in obs:
        contact=obs['navigation_contact']
        # The simulator owns filtering and identities. Only its two stopping
        # flags may cross the observation boundary, never contact geometry.
        if (not isinstance(contact,dict) or set(contact)!={'available','collision'}
                or any(type(value) is not bool for value in contact.values())):
            raise ValueError('Navigation contact receipt must contain exactly two booleans')
        expected.add('navigation_contact')
    velocity_fields={'reported_joint_proprio','joint_velocity_source'}
    if velocity_fields.intersection(obs):
        if not velocity_fields.issubset(obs):
            raise ValueError('Public joint-velocity provenance requires both fields')
        reported=np.asarray(obs['reported_joint_proprio'])
        source=obs['joint_velocity_source']
        if (reported.shape!=(65,) or reported.dtype.kind not in 'fiu'
                or not np.isfinite(reported).all()):
            raise ValueError('Reported joint proprioception must be a finite numeric vector[65]')
        if not isinstance(source,str) or source not in (
                'reported_proprio','native_position_difference','control_interval_position_difference'):
            raise ValueError('Unsupported public joint-velocity source')
        expected.update(velocity_fields)
    base_fields={'base_virtual_joint_positions','base_velocity_source'}
    if base_fields.intersection(obs):
        if not base_fields.issubset(obs):
            raise ValueError('Public base-velocity provenance requires both fields')
        positions=np.asarray(obs['base_virtual_joint_positions'])
        if (positions.shape!=(6,) or positions.dtype.kind not in 'fiu'
                or not np.isfinite(positions).all()):
            raise ValueError('Public base joint positions must be a finite numeric vector[6]')
        source=obs['base_velocity_source']
        if not isinstance(source,str) or source!='control_interval_position_difference':
            raise ValueError('Unsupported public base-velocity source')
        expected.update(base_fields)
    if set(obs) != expected or np.asarray(obs['proprio']).shape != (65,):
        raise ValueError('Unexpected policy observation fields: '
            f'extra={sorted(set(obs)-expected)}, missing={sorted(expected-set(obs))}')
    if geometry_source == 'gt_depth':
        validate_gt_geometry(obs)
    else:
        del obs['head_depth']
    return obs
