"""Whole-reference Cartesian planning through the official V2 interfaces."""
import time

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from curobo.types import GoalToolPose, ToolPoseCriteria
from curobo._src.trajectory.trajectory_pose_reference import interpolate_pose_waypoints

from mobilerua.transport.b1k.files import write_json
from mobilerua.envs.b1k.profile import WAYPOINT_POSITION_TOLERANCE_M, WAYPOINT_ORIENTATION_TOLERANCE_RAD
from mobilerua.planning.b1k import NATIVE_PLANNING_MAX_ATTEMPTS
from mobilerua.planning.b1k.curobo_robot import ARM_JOINTS, MANIPULATION_JOINTS, reach_active_joints, joint_vector, joint_velocity_vector, active_trajectory, with_body, body_vector
from mobilerua.manipulation.b1k.common.arm_trajectory import terminal_motion_samples
from mobilerua.planning.b1k.common.curobo_acceptance import collision_policy


def linear_move_request(engine, request):
    """Express the resolved controlled-tool line with public EEF quaternions."""
    from mobilerua.robots.r1_pro.base_frame import pose_matrix
    from mobilerua.robots.r1_pro.cartesian_waypoints import measured_waypoint, densify_cartesian
    from mobilerua.planning.b1k.common.curobo_manipulation import goal_quaternion
    q=np.asarray(request['proprio'],float);arm=request['arm']
    pad=bool(request.get('fingertip',False))
    tf=pose_matrix(request['pose'],engine.base_attitude)
    start=measured_waypoint(engine.public_kin,q,tf,arm,pad)
    eef_rotation=Rotation.from_quat(start[3:],scalar_first=True).as_matrix()
    relative=np.eye(3)
    if pad:
        sl=slice(3,11) if arm=='left' else slice(30,38)
        fs=slice(26,28) if arm=='left' else slice(53,55)
        eef=engine.public_kin.eef_fk(arm,q[57:61],q[sl])
        finger=engine.public_kin.fingertip_fk(arm,q[57:61],q[sl],q[fs])
        relative=eef[:3,:3].T@finger[:3,:3]
    # direction/quaternion here already describe the native TCP/pad frame.
    # Public waypoint orientations always describe EEF, so undo the pad
    # rotation once before the regular waypoint adapter reapplies it.
    measured=Rotation.from_matrix(eef_rotation@relative).as_quat(scalar_first=True)
    desired=Rotation.from_quat(goal_quaternion(request,measured),scalar_first=True).as_matrix()
    goal=np.r_[request['target'],Rotation.from_matrix(desired@relative.T).as_quat(scalar_first=True)]
    return dict(request,locked_proprio=q.tolist(),whole_body=False,
        waypoints_map=densify_cartesian(start,[goal]).tolist(),waypoint_index=0)


def plan_linear_move(engine, request):
    result=plan_arm_waypoints(engine,linear_move_request(engine,request))
    result.update(planning_scope='selected_arm_7dof',
        collision_scope=dict(world='selected_arm',self_collision='pairs_involving_selected_arm',arm=request['arm']),
        cartesian_reference='straight',trajectory_source='linear_move')
    return result


def _diagnostic(value):
    values=value.detach().cpu().numpy()
    return np.where(np.isfinite(values),values.astype(object),None).tolist()


def _solve_once(planner, goals, current, *, track_orientation, tolerance):
    stationary=all(getattr(current,name) is None or not bool(getattr(current,name).any())
        for name in ('velocity','acceleration','jerk'))
    if stationary:
        return planner.plan_pose_waypoints(goals,current,path_tolerance=tolerance,
            final_tolerance=tolerance,track_orientation=track_orientation,
            max_attempts=1), \
            'MotionPlanner.plan_pose_waypoints'
    # The high-level factory rejects any nonzero derivative. The official
    # TrajectoryOptimizer supports the same whole-reference objective with
    # measured moving boundaries. Keep those derivatives unchanged.
    reference=interpolate_pose_waypoints(goals,planner.compute_kinematics(current).tool_poses,
        horizon=planner.native_horizon,padding=planner.config.spline_layout.padding)
    terminal=GoalToolPose(reference.tool_frames,reference.position[:,-1:].contiguous(),
        reference.quaternion[:,-1:].contiguous())
    solver=planner.trajopt_solver;seeds=solver.config.num_seeds
    ik=planner.ik_solver.solve_pose(terminal,current_state=current,return_seeds=seeds)
    valid=torch.nonzero(ik.success.reshape(-1),as_tuple=False).flatten()
    if not valid.numel():
        return None,'TrajectoryOptimizer.solve_pose(track_intermediate=True)'
    indices=valid[torch.arange(seeds,device=valid.device)%valid.numel()]
    configurations=ik.solution.reshape(-1,solver.action_dim)[indices].unsqueeze(0)
    result=solver.solve_pose(reference,current,seed_config=configurations,
        use_implicit_goal=True,track_intermediate=True,track_orientation=track_orientation,
        path_tolerance=tolerance,final_tolerance=tolerance,
        initial_iters=4*solver.config.initial_check_interval)
    return result,'TrajectoryOptimizer.solve_pose(track_intermediate=True)'


def _solve(planner, goals, current, *, track_orientation, tolerance):
    for attempt in range(1, NATIVE_PLANNING_MAX_ATTEMPTS+1):
        result, api = _solve_once(planner, goals, current,
            track_orientation=track_orientation, tolerance=tolerance)
        if result is not None and bool(result.success.any()):
            break
    return result, api, attempt


def plan_arm_waypoints(engine, request):
    began=time.perf_counter();arm=request['arm'];whole=bool(request.get('whole_body',True))
    pad=bool(request.get('fingertip',False));q=np.asarray(request['proprio'],float)
    locked=np.asarray(request['locked_proprio'],float);pose=np.asarray(request['pose'],float)
    points=np.asarray(request['waypoints_map'],float)[request['waypoint_index']:]
    profile=arm+('_reach' if whole else '_single')+('_pad' if pad else '')
    active=list(reach_active_joints(arm) if whole else ARM_JOINTS[arm])
    export=list(MANIPULATION_JOINTS if whole else ARM_JOINTS[arm])
    # The public boundary validates poses. The native reference builder retains
    # all targets and reports its own 256-target capacity; never drop a point.
    knots=32 if len(points)<=136 else 64
    body=body_vector(locked)
    current_body=body_vector(q);body_names=list(MANIPULATION_JOINTS[3:])
    for name in active:body[body_names.index(name)]=current_body[body_names.index(name)]
    planning_q=with_body(q,body)
    ignore=bool(request.get('ignore_collisions',False))
    planner=engine._get_planner(profile,planning_q,pose,native_accept=True,
        ignore_collisions=ignore,cartesian_waypoints=True,num_knots=knots)
    current=engine._state(planner.joint_names,q,pose)
    frame=arm+('_finger_pad' if pad else '_tcp')
    rotation=Rotation.from_quat(points[:,3:],scalar_first=True).as_matrix()
    if pad:
        sl=slice(3,11) if arm=='left' else slice(30,38)
        fs=slice(26,28) if arm=='left' else slice(53,55)
        eef=engine.public_kin.eef_fk(arm,q[57:61],q[sl])
        tool=engine.public_kin.fingertip_fk(arm,q[57:61],q[sl],q[fs])
        rotation=rotation@eef[:3,:3].T@tool[:3,:3]
    track_orientation=not request.get('orientation_free',False)
    planner.update_tool_pose_criteria({frame:ToolPoseCriteria(
        terminal_rotation_projector=None if track_orientation else torch.zeros((3,3),device='cuda'))})
    goals=GoalToolPose([frame],torch.as_tensor(points[:,:3],dtype=torch.float32,device='cuda')[None,:,None,None],
        torch.as_tensor(Rotation.from_matrix(rotation).as_quat(scalar_first=True),
            dtype=torch.float32,device='cuda')[None,:,None,None])
    tolerance=(WAYPOINT_POSITION_TOLERANCE_M,WAYPOINT_ORIENTATION_TOLERANCE_RAD)
    result,api,attempts=_solve(planner,goals,current,track_orientation=track_orientation,tolerance=tolerance)
    reply=dict(status='unreachable',trajectory=[],joint_names=export,
        reason='Native whole-path optimization did not converge' if result is not None else 'Native terminal IK produced no waypoint seed',
        collision_policy=collision_policy(ignore_collisions=ignore),acceptance_authority='native_solver',
        official_waypoint_api=api,whole_path_optimized=True,waypoint_count=len(points),
        planning_attempts=attempts,planning_attempt_limit=NATIVE_PLANNING_MAX_ATTEMPTS,
        ik_candidate_ranking='native_pose_and_start_cspace',
        path_tolerance=list(tolerance),final_tolerance=list(tolerance),
        track_orientation=track_orientation,measured_start_velocity=joint_velocity_vector(
            planner.joint_names,q,pose,engine.base_attitude).tolist(),
        active_joint_names=active,trajectory_source='waypoints',
        native_num_knots=planner.config.num_knots)
    if request.get('include_review_candidate'):
        from mobilerua.planning.b1k.common.curobo_candidate import review_candidate, retain_candidate
        selected=review_candidate(result,planner,export,
            dict(zip(export,joint_vector(export,locked,pose,engine.base_attitude))))
        retain_candidate(reply,selected)
    if result is not None:
        reply['solver_diagnostics']={name:_diagnostic(getattr(result,name))
            for name in ('success','position_error','rotation_error','path_position_error','path_rotation_error')
            if getattr(result,name,None) is not None}
        reply['native_validation']={name:_diagnostic(value)
            for name,value in (result.debug_info or {}).get('validation',{}).items()}
        reply['native_timeopt_duration']=_diagnostic(result.timeopt_duration) if result.timeopt_duration is not None else None
    if result is None or not bool(result.success.any()):
        from mobilerua.manipulation.b1k.common.manipulation_diagnostics import native_failure_diagnostics
        reply['failure_diagnostics']=native_failure_diagnostics(engine,planner,current,result,
            dict(request,target=points[-1,:3].tolist(),quaternion=points[-1,3:].tolist()))
    if result is not None and bool(result.success.any()):
        native=result.get_interpolated_plan();arrays={}
        positions=native.position.detach().cpu().numpy()
        success=result.success.detach().cpu().numpy()
        values=dict(zip(export,joint_vector(export,locked,pose,engine.base_attitude)))
        for key in ('position','velocity','acceleration'):
            component=positions if key=='position' else getattr(native,key).detach().cpu().numpy()
            arrays[key],seed=active_trajectory(component,
                native.joint_names,export,success,
                locked_values=values if key=='position' else {name:0. for name in values})
        count=terminal_motion_samples(arrays['position'],arrays['velocity'],arrays['acceleration'])
        reply.update(status='planned',reason=None,trajectory=arrays['position'][:count].tolist(),
            velocity=arrays['velocity'][:count].tolist(),acceleration=arrays['acceleration'][:count].tolist(),
            dt=float(native.dt.detach().cpu().reshape(-1)[seed]))
    reply['compute_seconds']=time.perf_counter()-began
    artifact=engine.directory/'waypoint_plans'/f'{time.time_ns()}.json'
    reply['artifact_path']=str(artifact)
    write_json(artifact,dict(request=request,result=reply))
    return reply
