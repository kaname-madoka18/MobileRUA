"""Ordered cuRobo waypoint plans with measured-state native trajectory tracking."""
import time
import hashlib

import numpy as np

from mobilerua.planning.b1k.curobo_robot import MANIPULATION_JOINTS, ARM_JOINTS, reach_active_joints, joint_vector, joint_velocity_vector
from mobilerua.manipulation.b1k.arm_trajectory import trajectory_target
from mobilerua.manipulation.b1k.common.arm_trajectory import trajectory_interval
from mobilerua.planning.b1k.common.curobo_acceptance import collision_policy


def arm_chunk_step(engine, request):
    began=time.perf_counter();arm=request['arm']
    whole=bool(request.get('whole_body',True));pad=bool(request.get('fingertip',False))
    profile=arm+('_reach' if whole else '_single')+('_pad' if pad else '')
    q=np.asarray(request['proprio'],float);locked=np.asarray(request['locked_proprio'],float)
    pose=np.asarray(request['pose'],float)
    points=np.asarray(request['waypoints_map'],float)
    ignore=bool(request.get('ignore_collisions',False))
    context=(request['command_id'],hashlib.sha256(points.tobytes()).hexdigest(),profile,ignore)
    cache=getattr(engine,'_arm_chunk_cache',None)
    if cache is None:engine._arm_chunk_cache=cache={}
    state=cache.setdefault(profile,dict(context=None,command=None,corrections=0))
    new_chunk=state['context']!=context
    correction=not new_chunk and state['command'].get('curobo_trajectory_done',False)
    if correction and state['corrections']>=2:
        return dict(status='blocked',reason='Native path not reached after two measured-state corrections',
            collision_policy=collision_policy(ignore_collisions=ignore),waypoint_index=request['waypoint_index'])
    names=list(reach_active_joints(arm) if whole else ARM_JOINTS[arm])
    if new_chunk or correction:
        planned=engine.arm_waypoint_plan(request)
        if planned['status']!='planned':
            return dict(planned,action_chunk=True,waypoint_index=request['waypoint_index'])
        indices=[planned['joint_names'].index(n) for n in names]
        command=dict(curobo_trajectory=np.asarray(planned['trajectory'])[:,indices],
            curobo_velocity=np.asarray(planned['velocity'])[:,indices],
            curobo_trajectory_dt=planned['dt'])
        state.update(context=context,command=command,
            corrections=state['corrections']+1 if correction else 0,
            native_plan={**{key:planned[key] for key in ('status','collision_policy',
                'official_waypoint_api','whole_path_optimized','waypoint_count','path_tolerance',
                'final_tolerance','artifact_path') if key in planned},
                'samples':len(planned['trajectory']),'dt':planned['dt']})
    command=state['command'];count=int(request.get('interval_steps',5))
    step=int(request.get('step',command.get('curobo_clock_step',0)+count))
    measured=joint_vector(names,q,pose,engine.base_attitude)
    trajectory_target(command,measured,step,
        default_trajectory_dt=engine.manipulation_dt,maximum_gap_steps=count)
    active=trajectory_interval(command,count)
    cursors=command['curobo_interval_start']+command['curobo_interval_advance']*np.arange(1,count+1)/count
    cursors=np.minimum(len(command['curobo_trajectory'])-1,cursors)
    lo=cursors.astype(int);hi=np.minimum(lo+1,len(command['curobo_trajectory'])-1)
    velocity=command['curobo_velocity'][lo]+(command['curobo_velocity'][hi]-command['curobo_velocity'][lo])*(cursors-lo)[:,None]
    velocity*=float(command.get('curobo_clock_rate',1.))
    export=list(MANIPULATION_JOINTS if whole else ARM_JOINTS[arm])
    positions=np.tile(joint_vector(export,locked,pose,engine.base_attitude),(count+1,1))
    velocities=np.zeros_like(positions)
    measured_velocity=joint_velocity_vector(names,q,pose,engine.base_attitude)
    for index,name in enumerate(names):
        col=export.index(name)
        positions[0,col]=measured[index];velocities[0,col]=measured_velocity[index]
        positions[1:,col]=active[:,index];velocities[1:,col]=velocity[:,index]
    return dict(status='planned',trajectory=positions.tolist(),velocity=velocities.tolist(),
        dt=engine.manipulation_dt,joint_names=export,action_chunk=True,
        collision_policy=collision_policy(ignore_collisions=ignore),closed_loop='native_trajectory_measured_state_tracking',
        waypoint_index=request['waypoint_index'],native_plan=state['native_plan'],
        endpoint_corrections=state['corrections'],native_cursor=float(command['curobo_cursor']),
        native_interval_advance=float(command['curobo_interval_advance']),
        tracking_lag_rad=float(command['curobo_tracking_lag']),
        native_trajectory_done=bool(command['curobo_trajectory_done']),
        compute_seconds=time.perf_counter()-began)
