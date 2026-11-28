"""Native manipulation planning; solver success is the acceptance authority."""
import time
import numpy as np
import torch
from scipy.spatial.transform import Rotation

from curobo.types import JointState, Pose, GoalToolPose, ToolPoseCriteria
from mobilerua.planning.b1k.common.curobo_timing import timed_call, finish_plan_timing
from mobilerua.planning.b1k.common.curobo_linear import linear_pose_criteria


def goal_quaternion(request, measured):
    """Resolve a native tool orientation without changing frame conventions."""
    quaternion=np.asarray(measured,float)
    if request.get('direction') is not None:
        z=np.asarray(request['direction'],float);z=z/np.linalg.norm(z)
        x=np.asarray(request.get('long_axis',[1.,0.,0.]),float).copy()
        x-=z*(x@z)
        if np.linalg.norm(x)<1e-8:x=np.cross([0.,1.,0.],z)
        x/=np.linalg.norm(x)
        quaternion=Rotation.from_matrix(np.column_stack((x,np.cross(z,x),z))).as_quat(scalar_first=True)
    if request.get('quaternion') is not None:
        quaternion=np.asarray(request['quaternion'],float)
        if quaternion.shape!=(4,) or not np.isfinite(quaternion).all() or np.linalg.norm(quaternion)<1e-8:
            raise ValueError('Invalid native goal quaternion')
        quaternion=quaternion/np.linalg.norm(quaternion)
    return quaternion


def native_arm_plan(engine, request, *, binding):
    began=time.perf_counter()
    timings={'planner_requests':[]}
    def get_planner(*args,**kwargs):
        planner=timed_call(timings,'planner_lookup_seconds',engine._get_planner,*args,**kwargs)
        entry=getattr(engine,'last_planner_timing',None)
        if entry is not None:timings['planner_requests'].append(dict(entry))
        return planner
    q,pose=np.asarray(request['proprio'],float),np.asarray(request['pose'],float)
    arm, whole, names, profile, frame = binding.request_context(request)
    max_attempts = getattr(binding, 'planning_max_attempts', 1)
    joint_goal=request.get('goal_joints') is not None or request.get('joint_targets') is not None
    cost_only=bool(request.get('collision_cost_only',False))
    acceptance_fields={'collision_cost_only':True} if cost_only else {}
    planner=get_planner(profile,q,pose,joint_space=joint_goal,native_accept=True,**acceptance_fields)
    started=time.perf_counter()
    current=engine._state(planner.joint_names,q,pose)
    grid=None
    if whole or request.get('native_accept',False):
        from mobilerua.manipulation.b1k.common.manipulation_grid import moving_start_grid
        duration=6.8
        tm=planner.trajopt_solver.transition_model
        grid=moving_start_grid(current.position.detach().cpu().numpy(),
            current.velocity.detach().cpu().numpy(),tm.joint_limits.position.detach().cpu().numpy(),
            tm.max_acceleration.detach().cpu().numpy(),duration_seconds=duration,
            jerk_limits=tm.max_jerk.detach().cpu().numpy())
        if grid:
            planner=get_planner(profile,q,pose,joint_space=joint_goal,
                native_accept=True,trajectory_grid=grid,**acceptance_fields)
            current=engine._state(planner.joint_names,q,pose)
    timings['start_state_and_grid_seconds']=time.perf_counter()-started
    start_exclusion=(timed_call(timings,'collision_setup_seconds',binding.configure_collision,engine,planner,current,request)
        if hasattr(binding,'configure_collision') else None)
    start_self_recovery=(timed_call(timings,'self_recovery_setup_seconds',binding.configure_self_recovery,planner,current,request)
        if hasattr(binding,'configure_self_recovery') else None)
    started=time.perf_counter()
    if joint_goal:
        values=dict(zip(names,binding.joint_vector(names,q,pose)))
        supplied=request.get('joint_targets')
        if supplied is None:
            angles=np.asarray(request['goal_joints'],float)
            supplied=dict(zip(binding.arm_joints[arm],angles)) if angles.shape==(len(binding.arm_joints[arm]),) else dict(zip(names,angles))
            if angles.shape not in ((len(binding.arm_joints[arm]),),(len(names),)):raise ValueError('Invalid native joint goal dimensions')
        if not set(supplied)<=set(names):raise ValueError('Joint goal contains an inactive or unknown joint')
        if whole:
            for name in binding.locked_joints:
                if name in supplied and (not np.isfinite(supplied[name]) or abs(supplied[name]-values[name])>1e-6):
                    raise ValueError('Manipulation must hold locked joint: '+name)
        values.update(supplied)
        angles=np.asarray([values[n] for n in planner.joint_names],float)
        if not np.isfinite(angles).all():raise ValueError('Nonfinite native joint goal')
        goal=JointState.from_position(torch.as_tensor(angles,device='cuda',dtype=torch.float32)[None],
            joint_names=planner.joint_names)
        timings['goal_setup_seconds']=time.perf_counter()-started
        result=timed_call(timings,'solver_seconds',planner.plan_cspace,goal,current,
            max_attempts=max_attempts,enable_graph_attempt=max_attempts+1)
    else:
        target=np.asarray(request['target'],float)
        if target.shape!=(3,) or not np.isfinite(target).all():raise ValueError('Expected finite target[3]')
        current_tools=planner.compute_kinematics(current).tool_poses.to_dict()
        initial=current_tools[frame]
        quaternion=goal_quaternion(request,initial.quaternion.detach().cpu().numpy().reshape(-1,4)[0])
        position_projector=None
        if request.get('position_axes') is not None:
            axes=np.asarray(request['position_axes'],float)
            if axes.shape!=(3,) or not np.isin(axes,[0.,1.]).all() or not axes.any():
                raise ValueError('Expected a nonempty native position-axis mask')
            position_projector=torch.diag(torch.as_tensor(axes,device='cuda',dtype=torch.float32))
        criteria=linear_pose_criteria(initial.position,target,
            position_projector=position_projector,
            orientation_free=bool(request.get('orientation_free',False)))
        # Native IK requires a goal entry for every configured FK tool. Extra
        # diagnostic frames have zero pose weights so they remain unconstrained
        # while their FK is available to collision queries throughout the solve.
        tool_criteria={frame:criteria}
        goal_poses={frame:Pose.from_numpy(target,quaternion)}
        for name in planner.kinematics.tool_frames:
            if name==frame:continue
            tool_criteria[name]=ToolPoseCriteria.disabled()
            goal_poses[name]=current_tools[name]
        planner.update_tool_pose_criteria(tool_criteria)
        goal=GoalToolPose.from_poses(goal_poses,
            ordered_tool_frames=planner.kinematics.tool_frames,num_goalset=1)
        planner.config.always_run_trajopt=True
        timings['goal_setup_seconds']=time.perf_counter()-started
        result=timed_call(timings,'solver_seconds',planner.plan_pose,goal,current,
            max_attempts=max_attempts,enable_graph_attempt=max_attempts+1,outer_iterations=4)
    diagnostics={name:getattr(result,name).detach().cpu().tolist()
        for name in ('success','feasible','position_error','rotation_error','cspace_error')
        if getattr(result,name,None) is not None}
    from mobilerua.planning.b1k.common.curobo_acceptance import collision_policy
    common=dict(backend='curobo_v2_motion_planner',joint_names=names,
        collision_policy=collision_policy(cost_only),
        start_collision_exclusion=start_exclusion,start_self_collision_recovery=start_self_recovery,
        planning_scope=binding.planning_scope(whole),
        active_joint_names=list(binding.active_joints if whole else binding.arm_joints[arm]),
        locked_joint_positions=({n:float(v) for n,v in zip(names,binding.joint_vector(names,q,pose))
            if n in binding.locked_joints} if whole else {}),
        acceptance_authority='native_solver',extra_harness_trajectory_checks=False,
        measured_start_velocity=binding.joint_velocity_vector(names,q,pose).tolist(),
        joint_velocity_source=engine.config.get('joint_velocity_source','reported_proprio'),
        native_time_grid=grid,
        optimizer_self_clearance=getattr(planner,'optimizer_self_clearance',None),
        ik_candidate_ranking='native_pose_and_start_cspace',
        planning_attempts=planner.last_planning_attempts,
        planning_attempt_limit=max_attempts,
        native_optimization_interpolation_steps=planner.trajopt_solver.transition_model.interpolation_steps,
        native_always_run_trajopt=planner.config.always_run_trajopt,
        trajectory_source=getattr(result,'trajectory_source',None),
        solver_diagnostics=diagnostics,path='auto',
        orientation_free=bool(request.get('orientation_free',False)))
    if not joint_goal:
        common['path_preference']=dict(kind='straight_line',soft=True,
            intermediate_acceptance_constraint=False)
    candidate = None
    if request.get('review_proposal') or request.get('include_review_candidate'):
        from mobilerua.planning.b1k.common.curobo_candidate import review_candidate
        candidate = review_candidate(result, planner, names,
            dict(zip(names, binding.joint_vector(names, q, pose))))
        if candidate is not None:
            common['review_candidate'] = candidate
    if result is None or not bool(result.success.any()):
        from mobilerua.manipulation.b1k.common.manipulation_diagnostics import native_failure_diagnostics
        failure_diagnostics=timed_call(timings,'failure_diagnostics_seconds',native_failure_diagnostics,engine,planner,current,result,request)
        return finish_plan_timing(dict(common,status='unreachable',trajectory=[],
            reason='Native IK produced no trajectory' if result is None else 'No native trajectory converged',
            failure_stage='inverse_kinematics' if result is None else 'trajectory_optimization',
            failure_diagnostics=failure_diagnostics,
            compute_seconds=time.perf_counter()-began),timings,began)
    started=time.perf_counter()
    interpolated=result.get_interpolated_plan()
    positions=interpolated.position.detach().cpu().numpy()
    success=result.success.detach().cpu().numpy()
    arrays={}
    locked=common['locked_joint_positions']
    for key in ('position','velocity','acceleration'):
        values=positions if key=='position' else getattr(interpolated,key).detach().cpu().numpy()
        arrays[key],seed=binding.active_trajectory(values,
            interpolated.joint_names,names,success,
            locked_values=locked if key=='position' else {n:0. for n in locked})
    # Official TimeOpt samples uniformly at dt <= the requested control dt,
    # including the exact endpoint. Preserve its actual selected-seed timing.
    native_dt=float(interpolated.dt.detach().cpu().reshape(-1)[seed])
    from mobilerua.manipulation.b1k.common.arm_trajectory import terminal_motion_samples
    original_samples=len(arrays['position'])
    samples=terminal_motion_samples(arrays['position'],arrays['velocity'],arrays['acceleration'])
    arrays={key:value[:samples] for key,value in arrays.items()}
    reply=dict(common,status='planned',trajectory=arrays['position'].tolist(),
        velocity=arrays['velocity'].tolist(),acceleration=arrays['acceleration'].tolist(),
        native_trajectory_samples=original_samples,terminal_hold_samples_removed=original_samples-samples,
        native_duration_seconds=(original_samples-1)*native_dt,
        execution_duration_seconds=(samples-1)*native_dt,
        dt=native_dt,selected_seed=seed,interpolated_joint_names=interpolated.joint_names,
        traversability=dict(status='native_accepted',self_collision_enabled=not cost_only,world_collision_enabled=not cost_only,
            collision_policy=collision_policy(cost_only),
            physically_verified=False,extra_harness_constraints=False),
        compute_seconds=time.perf_counter()-began)
    timings['trajectory_export_seconds']=time.perf_counter()-started
    reply['compute_seconds']=time.perf_counter()-began
    return finish_plan_timing(reply,timings,began)
