"""RoboHarness torso position commands on B1K's public 30 Hz action channel.

Height LUT/sampling and pitch smoothstep follow RoboHarness 69b811646beaf6409.
No cuRobo planner or simulator state assignment is used for these commands.
Physical convergence is reported separately from submission of the targets.
"""
import math
from numbers import Real

import numpy as np

from mobilerua.manipulation.b1k.torso_lut import chest_height_lut_frame_m, plan_absolute_height_trajectory, sample_lut_execution_waypoints, torso_chest_height_local_m
from mobilerua.planning.b1k.curobo_robot import MANIPULATION_JOINTS, joint_vector
from mobilerua.robots.r1_pro.joint_state import positions_request

REFERENCE = 'RoboHarness/69b811646beaf6409194fc505ee70fb45e12da44'
HEIGHT_TOLERANCE_RAD = .025
HEIGHT_STABLE_QVEL = .05
HEIGHT_STABLE_STEPS = 5
TRACKING_STALL_STEPS = 20


def finite_number(value, name):
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError(name+' must be a finite number')
    return float(value)


def measured_pitch(proprio):
    return math.degrees(float(proprio[59]-proprio[57]-proprio[58]))


def prepare(kin, proprio, pose, name, args, step):
    q = np.asarray(proprio, float)
    if q.shape != (65,) or not np.isfinite(q).all():
        raise ValueError('Expected finite proprio[65]')
    start = q[57:61].copy()
    meta = dict(reference=REFERENCE, name=name, start_step=int(step),
                start_trunk=start.tolist(), last_feedback_step=int(step),
                stable_steps=0, stall_steps=0, best_error=None)
    if name == 'adjust_height':
        upward = finite_number(args['upward'], 'upward')
        source, plan = plan_absolute_height_trajectory(start, upward)
        targets, sampling = sample_lut_execution_waypoints(source, plan['phases_used'])
        meta.update(plan=plan, sampling=sampling, upward_m=upward,
                    initial_height_m=torso_chest_height_local_m(start))
        active = set(kin.TRUNK_JOINTS)
    elif name == 'adjust_pitch':
        degree = finite_number(args['degree'], 'degree')
        target = start.copy()
        target[2] += math.radians(degree)
        positions_request({'torso_joint3': float(target[2])}, joints=kin.joints)
        count = max(2, int(math.ceil(np.max(np.abs(target-start))/.10)))
        targets = []
        for index in range(1, count+1):
            fraction = index/count
            alpha = fraction*fraction*(3.-2.*fraction)
            targets.append(start+alpha*(target-start))
        meta.update(degree=degree, initial_pitch_degrees=measured_pitch(q))
        active = {'torso_joint3'}
    else:
        raise ValueError('Unknown torso primitive')
    if name == 'adjust_height':
        for target in targets:
            positions_request(dict(zip(kin.TRUNK_JOINTS, map(float, target))), joints=kin.joints)
    # Pitch only requests q3, checked above. The other columns are measured
    # holds, not new joint goals. In particular, a sub-microradian physical
    # overshoot of q2 at the lowest LUT row must not reject a q3 recovery.
    meta.update(target_trunk=np.asarray(targets[-1]).tolist(), command_frames=len(targets),
                execution='roboharness_absolute_lut' if name=='adjust_height' else 'roboharness_q3_smoothstep',
                trajectory_authority='public_joint_position_commands', collision_planning=False)
    names = list(MANIPULATION_JOINTS)
    initial = joint_vector(names, q, pose).astype(float)
    path = np.repeat(initial[None], len(targets)+1, axis=0)
    for index, target in enumerate(targets, 1):
        for joint, value in zip(kin.TRUNK_JOINTS, target):
            path[index, names.index(joint)] = value
    # Reuse the production 30 Hz sample transport. The initial row is the
    # timeline origin; the first consumed sample is the first upstream command.
    return dict(action='posture', primitive_name=name, torso_control=meta,
        curobo_trajectory=path.tolist(), curobo_velocity=np.zeros_like(path).tolist(),
        curobo_trajectory_dt=1./30., curobo_joint_names=names,
        curobo_locked_joint_names=[n for n in names if n not in active])


def feedback(command, obs, step):
    """Consume each public native sample once; intermediate points never wait."""
    meta = command['torso_control']
    target = np.asarray(meta['target_trunk'])
    step = int(step)
    if step-meta['start_step'] < meta['command_frames']:
        return None
    history = list(obs.get('native_joint_observations') or [])
    native_history = bool(history)
    if not history or history[-1]['step'] != step:
        history.append(dict(step=step, proprio=obs['proprio']))
    stalled = False
    height = meta['name']=='adjust_height'
    tolerance = HEIGHT_TOLERANCE_RAD if height else .03
    qvel_limit = HEIGHT_STABLE_QVEL if height else .03
    for row in history:
        current = int(row['step'])
        if current <= meta['last_feedback_step'] or current-meta['start_step'] < meta['command_frames']:
            continue
        q = np.asarray(row['proprio'], float)
        error = float(np.max(np.abs(target-q[57:61])))
        velocity = float(np.max(np.abs(q[61:65])))
        gap = current-meta['last_feedback_step']
        maximum_gap = 1 if native_history else meta.get('feedback_period_steps',5)
        if gap > maximum_gap:
            meta['stable_steps'] = 0
        if error <= tolerance:
            meta['stall_steps'] = 0
            credit = 1 if native_history or not meta['stable_steps'] else gap
            meta['stable_steps'] = meta['stable_steps']+credit if velocity <= qvel_limit else 0
        else:
            meta['stable_steps'] = 0
            best = meta['best_error']
            meta['stall_steps'] = 0 if best is None or error+1e-4 < best else meta['stall_steps']+1
        meta['best_error'] = error if meta['best_error'] is None else min(meta['best_error'], error)
        meta['last_feedback_step'] = current
        if meta['stall_steps'] >= TRACKING_STALL_STEPS:
            stalled = True
            break
    stable = meta['stable_steps'] >= HEIGHT_STABLE_STEPS
    if not stable and not stalled:
        return None
    q = np.asarray(obs['proprio'], float)
    report = dict(reference=REFERENCE, execution=meta['execution'],
        target_trunk=target.tolist(), achieved_trunk=q[57:61].tolist(),
        max_joint_error_rad=float(np.max(np.abs(target-q[57:61]))),
        stable_steps=meta['stable_steps'], tracking_stalled=stalled,
        trajectory_authority=meta['trajectory_authority'], collision_planning=False,
        actual_height_m=torso_chest_height_local_m(q[57:61]),
        actual_pitch_degrees=measured_pitch(q), target_pitch_degrees=math.degrees(target[2]-target[0]-target[1]),
        ok=stable, reached=stable, reason=None if stable else 'RoboHarness torso tracking stalled')
    if height:
        plan = meta['plan']
        z_start = chest_height_lut_frame_m(meta['start_trunk'])
        z_end = chest_height_lut_frame_m(q[57:61])
        actual_upward = z_end-z_start
        height_tolerance = max(.02, HEIGHT_TOLERANCE_RAD)
        direction = plan['direction']
        direction_ok = ((direction=='down' and actual_upward < -1e-3)
            or (direction=='up' and actual_upward > 1e-3)
            or (direction=='hold' and abs(actual_upward) <= height_tolerance))
        requested_ok = abs(z_end-plan['z_tgt_m']) <= height_tolerance
        unfulfilled_hold = (direction=='hold' and plan['requested_direction']!='hold'
            and not plan['saturated_hold'] and not requested_ok)
        height_ok = abs(z_end-plan['z_predicted_m']) <= height_tolerance and not unfulfilled_hold
        report.update(upward_m=meta['upward_m'], actual_upward_m=actual_upward,
            workspace_saturated=plan['z_clamped'], target_height_m=torso_chest_height_local_m(target),
            requested_lut_height_m=plan['z_tgt_m'], direction_verified=direction_ok,
            unfulfilled_hold=unfulfilled_hold, height_converged=height_ok,
            planner=plan, waypoint_sampling=meta['sampling'])
        report['ok'] = report['reached'] = bool(stable and direction_ok and height_ok)
        if not report['ok'] and report['reason'] is None:
            report['reason'] = ('LUT selected an unfulfilled hold' if unfulfilled_hold
                else 'Measured height/direction did not converge to the RoboHarness LUT target')
    return report
