"""Validate the new 8DOF FK, V1 grasp IK, V2 navigation and effort intent on CUDA."""
from mobilerua.config.b1k.paths import ROOT
import argparse
import json
import os
from pathlib import Path
import sys
import subprocess
from types import SimpleNamespace
import time
import traceback

import numpy as np
from scipy.spatial.transform import Rotation

from mobilerua.evaluation.b1k.validation_sources import validation_source_sha256
from mobilerua.planning.b1k.curobo_client import CuRoboClient
from mobilerua.robots.r1_pro.kinematics import URDFKinematics
from mobilerua.robots.r1_pro.paths import robot_urdf
from mobilerua.planning.navigation.curobo_navigation import CuRoboNavigation
from mobilerua.planning.navigation.common.heading_control import rollout_twist
from mobilerua.planning.navigation.common.navigation_reference import shift_pose
from mobilerua.robots.r1_pro.control.initialization import GRASP_PREP_Q
from mobilerua.robots.r1_pro.geometry.grasp_kinematics_local import LocalRobotState, run_external_ik, close_persistent_ik_workers, eef_pose


def rgbd_occupancy_smoke(directory):
    """Exercise lazy V53/skimage and Warp branches on analytic public-format RGB-D."""
    version=f'python{sys.version_info.major}.{sys.version_info.minor}'
    site=Path(os.environ['MOBILERUA_IK_PYTHON']).parent.parent/'lib'/version/'site-packages'
    sys.path.append(str(site))
    os.environ.update(ROBOT_COMPILE_TMP=str(directory/'compile'),
        WARP_CACHE_PATH=str(directory/'warp_cache'))
    from PIL import Image
    from mobilerua.robots.r1_pro.geometry.rgbd_grasp_lite import reconstruct_v52_scene_from_session
    from mobilerua.robots.r1_pro.geometry.rgbd_warp_occupancy import build_warp_local_occupancy
    directory.mkdir(parents=True,exist_ok=False)
    rgb=np.full((96,96,3),180,np.uint8)
    depth=np.full((96,96),.5,np.float32)
    Image.fromarray(rgb).save(directory/'rgb.png');np.save(directory/'depth.npy',depth)
    mesh,_,_,metadata=reconstruct_v52_scene_from_session(dict(init_dir=str(directory)),
        camera_pos=[0.,0.,0.],camera_quat_xyzw=[0.,0.,0.,1.],
        focal_length=.425,horizontal_aperture=1.)
    assert len(mesh.faces)>0 and np.isfinite(mesh.vertices).all(),metadata
    occupancy=build_warp_local_occupancy(mesh,hit=[0.,0.,-.5],
        query_offsets=[np.array([[-.02,-.02,-.02],[.02,.02,.02]])],
        axial_z_m=np.array([0.]),anchor_radius_m=0.,voxel_m=.003)
    assert occupancy.occupancy.size and occupancy.occupancy.any(),occupancy.metadata
    return dict(reconstruction=metadata,occupancy=occupancy.metadata,
        grid_shape=list(occupancy.occupancy.shape),occupied=int(occupancy.occupancy.sum()))


def navigation_guidance_smoke(client,q):
    """Native body route + live follower + native MPC, with kinematic feedback at 30Hz."""
    route=client.call('body_plan',proprio=q.tolist(),pose=[0.,0.,0.],goal_pose=[3.,0.,0.],
        torso_target=q[57:61].tolist(),arms_target=np.r_[q[3:11],q[30:38]].tolist(),
        max_candidates=1,max_attempts=2)
    assert route['status']=='planned',route
    control=CuRoboNavigation(client)
    control._route=np.asarray(route['poses'],float)
    control._route_times=np.arange(len(control._route))*float(route['trajectory_sample_dt'])
    control._body_route=np.asarray(route['body_postures'],float)
    control._goal=np.array([3.,0.])
    world=SimpleNamespace(command={'goal_yaw':0.},simulation_hz=30.,current_step=0)
    pose=np.zeros(3);trace=[]
    for step in range(90):
        guidance=control._track_native_route(world,pose,q,control._goal,0.,None,time.perf_counter())
        target=np.r_[guidance['lookahead_path'][-1],guidance['target_yaw_rad']]
        reply=client.call('base_step',proprio=q.tolist(),pose=pose.tolist(),target_pose=target.tolist(),
            body_target=guidance['body_target'],route_poses=guidance['mpc_route'],
            torso_target=q[57:61].tolist(),arms_target=np.r_[q[3:11],q[30:38]].tolist(),
            max_speed=.4,simulation_time=step/30.,command_id='body_guidance',include_native_trajectory=step==0)
        assert reply['status']=='moving',reply
        if step==0:
            assert abs(reply['native_trajectory']['dt']-1./24.)<1e-8,reply['native_trajectory']['dt']
        velocity=np.asarray(reply['velocity']);pose=rollout_twist(pose,velocity,1/30.)[-1]
        q[:3]=velocity;world.current_step+=1
        trace.append(dict(step=step,pose=pose.tolist(),velocity=velocity.tolist(),target_pose=target.tolist()))
    assert pose[0]>.25,('Body-route navigation regressed to creeping',pose.tolist())
    return dict(scope='Native CUDA with kinematic feedback; no simulator score',
        seconds=3.,distance_m=float(pose[0]),route_sample_dt=route['trajectory_sample_dt'],trace=trace)


def policy_rgbd_occupancy_smoke(directory,gpu):
    # The V2 validation interpreter uses NumPy2. The policy uses SDK NumPy1;
    # exercise its private binary dependencies in that actual interpreter.
    result=subprocess.run([os.environ['SIM_PYTHON'],__file__,'--gpu',str(gpu),
        '--output',str(directory),'--rgbd-smoke-only'],
        env=dict(os.environ,PYTHONPATH=str(ROOT)),capture_output=True,text=True,timeout=240.)
    directory.with_suffix('.log').write_text(result.stdout+result.stderr)
    if result.returncode:
        raise RuntimeError('Policy RGB-D smoke failed: '+result.stderr[-3000:])
    return json.loads((directory/'rgbd_smoke.json').read_text())


def turn_guidance_smoke(client,q):
    """Use the native anchored turn curve, including its original timing."""
    offset=np.array([-.07903,0.]);goal=np.r_[offset,1.5]
    target=shift_pose(goal,-offset)
    route=client.call('body_plan',proprio=q.tolist(),pose=[0.,0.,0.],goal_pose=target.tolist(),
        torso_target=q[57:61].tolist(),arms_target=np.r_[q[3:11],q[30:38]].tolist(),max_candidates=1,max_attempts=2)
    assert route['status']=='planned',route
    poses=np.asarray(route['poses']);references=shift_pose(poses,offset);bodies=np.asarray(route['body_postures'])
    times=np.arange(len(poses))*float(route['trajectory_sample_dt'])
    pose=np.zeros(3);index=0;trace=[]
    for step in range(180):
        reference=shift_pose(pose,offset)
        if abs(reference[2]-goal[2])<.04 and np.linalg.norm(reference[:2]-goal[:2])<.05:break
        index=CuRoboNavigation._body_progress(references,bodies,index,reference,q)
        aim=CuRoboNavigation._time_lookahead(times,index)
        reply=client.call('base_step',proprio=q.tolist(),pose=pose.tolist(),target_pose=poses[aim].tolist(),
            body_target=bodies[aim].tolist(),route_poses=poses[index:aim+1].tolist(),route_sample_dt=route['trajectory_sample_dt'],
            torso_target=q[57:61].tolist(),arms_target=np.r_[q[3:11],q[30:38]].tolist(),
            max_speed=.05,simulation_time=1000.+step/30.,command_id='turn_guidance')
        assert reply['status']=='moving',reply
        velocity=np.asarray(reply['velocity']);pose=rollout_twist(pose,velocity,1/30.)[-1];q[:3]=velocity
        trace.append(dict(step=step,pose=pose.tolist(),velocity=velocity.tolist()))
    assert pose[2]>.3,('Native turn did not advance',pose.tolist())
    return dict(scope='Native CUDA with kinematic feedback; no simulator score',
        seconds=len(trace)/30.,final_pose=pose.tolist(),trace=trace)


def navigation_scene_cost_only_smoke(client,q):
    """Native scene metrics may report overlap without vetoing a valid command."""
    occupied=np.array([[0,0,4]],np.int64)
    client.call('update_world',occupied_keys=occupied,map_revision='scene_cost_only_overlap',
        pose=[0.,0.,0.],held_objects=[])
    strict=client.call('check',proprio=q.tolist(),poses=[[0.,0.,0.]])
    assert strict['status']=='blocked' and strict['diagnostics']['world_collision_cost_max']>0,strict
    accepted=client.call('check',proprio=q.tolist(),poses=[[0.,0.,0.]],scene_collision_cost_only=True)
    assert accepted['status']=='clear' and accepted['diagnostics']['world_collision_cost_max']>0,accepted
    assert not accepted['world_collision_rejection'] and accepted['self_collision_enabled'],accepted
    route=client.call('base_plan',proprio=q.tolist(),pose=[0.,0.,0.],goal_pose=[.2,0.,0.],
        scene_collision_cost_only=True,start_collision_exclusion=dict(active=False),
        allow_goal_adjustment=False,max_candidates=1,max_attempts=2)
    assert route['status']=='planned',route
    invalid=q.copy();invalid[26]=.052
    rejected=client.call('check',proprio=invalid.tolist(),poses=[[0.,0.,0.]],scene_collision_cost_only=True)
    assert rejected['status']=='blocked' and not rejected['diagnostics']['joint_bounds_valid'],rejected
    retreat=client.call('check',proprio=q.tolist(),poses=[[0.,0.,0.]],collision_cost_only=True)
    assert retreat['status']=='clear' and retreat['diagnostics']['world_collision_cost_max']>0,retreat
    assert not retreat['world_collision_rejection'] and not retreat['self_collision_rejection'],retreat
    retreat_invalid=client.call('check',proprio=invalid.tolist(),poses=[[0.,0.,0.]],collision_cost_only=True)
    assert retreat_invalid['status']=='blocked' and not retreat_invalid['diagnostics']['joint_bounds_valid'],retreat_invalid
    moving=client.call('base_step',proprio=q.tolist(),pose=[0.,0.,0.],target_pose=[.2,0.,0.],
        scene_collision_cost_only=True,start_collision_exclusion=dict(active=False),
        simulation_time=2000.,command_id='scene_cost_only')
    assert moving['status']=='moving',moving
    policy=moving['traversability']['collision_policy']
    assert not policy['world_collision_rejection'] and policy['self_collision_rejection'],policy
    client.call('update_world',occupied_keys=np.empty((0,3),np.int64),map_revision='empty_after_scene_test',
        pose=[0.,0.,0.],held_objects=[])
    return dict(strict_overlap=strict,scene_only_acceptance=accepted,global_route=route,
        invalid_joint_state=rejected,native_command=moving,
        retreat_acceptance=retreat,retreat_invalid_joint_state=retreat_invalid)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu',type=int,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--rgbd-smoke-only',action='store_true')
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    if args.rgbd_smoke_only:
        result=rgbd_occupancy_smoke(args.output/'scene')
        (args.output/'rgbd_smoke.json').write_text(json.dumps(result,indent=2,default=float)+'\n')
        return 0
    report=dict(passed=False,robot_profile='r1pro_8dof_hf250',checks={},
        source_sha256=validation_source_sha256(__file__))
    client=None
    try:
        cfg=dict(curobo_python=os.environ['CUROBO_PYTHON'],
            curobo_cache_dir=str(args.output/'cache'),self_mask_gpu_physical_index=args.gpu,
            controller_update_hz=30.,curobo_mpc_update_hz=.5,curobo_trust_native=True,
            curobo_startup_timeout_seconds=600.,curobo_request_timeout_seconds=180.)
        client=CuRoboClient(cfg,args.output/'worker',robot_urdf())
        q=np.zeros(65);q[26:28]=q[53:55]=.05
        q[57:61]=[1.025,-1.45,-.47,0.]
        q[3:11]=q[30:38]=GRASP_PREP_Q
        kin=URDFKinematics(robot_urdf());pose=np.zeros(3)
        client.call('update_world',occupied_keys=np.empty((0,3),np.int64),map_revision='empty',pose=pose.tolist(),held_objects=[])
        fk=client.call('fk',proprio=q.tolist(),pose=pose.tolist())
        for arm,sl in [('left',slice(3,11)),('right',slice(30,38))]:
            expected=kin.eef_fk(arm,q[57:61],q[sl]);actual=fk[arm+'_eef_link']
            rotation=Rotation.from_quat(np.asarray(actual['quaternion_wxyz']).reshape(-1,4)[0],scalar_first=True).as_matrix()
            np.testing.assert_allclose(np.asarray(actual['position']).reshape(-1,3)[0],expected[:3,3],atol=2e-5)
            np.testing.assert_allclose(rotation,expected[:3,:3],atol=2e-5)
        report['checks']['v2_fk_matches_submitted_8dof_urdf']=True
        check=client.call('check',proprio=q.tolist(),poses=[pose.tolist()])
        report['grasp_prep_native_navigation_check']=check
        assert check['status']=='clear',check
        for value,expected in ((.0505,'clear'),(.0511,'blocked')):
            measured=q.copy();measured[26]=value
            result=client.call('check',proprio=measured.tolist(),poses=[pose.tolist()])
            assert result['status']==expected,result
            assert not result['diagnostics']['raw_joint_bounds_valid'],result
            np.testing.assert_equal(measured[26],value)
        report['checks']['navigation_approved_measurement_tolerance']=dict(
            tolerance=1e-3,within_tolerance_accepted=True,beyond_tolerance_rejected=True,measurements_unchanged=True)
        route=client.call('base_plan',proprio=q.tolist(),pose=pose.tolist(),goal_pose=[.3,0.,0.],
            max_attempts=2,allow_goal_adjustment=False)
        assert route['status']=='planned',route
        report['checks']['native_navigation_new_body']=dict(status=route['status'],waypoints=len(route['poses']))
        report['checks']['body_route_timed_guidance_30hz']=navigation_guidance_smoke(client,q.copy())
        report['checks']['anchored_turn_native_curve_30hz']=turn_guidance_smoke(client,q.copy())
        report['checks']['navigation_scene_cost_only']=navigation_scene_cost_only_smoke(client,q.copy())
        report['checks']['rgbd_v53_warp_occupancy']=policy_rgbd_occupancy_smoke(args.output/'rgbd_smoke',args.gpu)
        # Run the target grasp IK in its own versioned environment on this task's UUID.
        os.environ['BEHAVIOR_PYTHON']=os.environ['MOBILERUA_IK_PYTHON']
        os.environ['IK_FILTER_CUDA_VISIBLE_DEVICES']=os.environ['CUDA_VISIBLE_DEVICES']
        state=LocalRobotState.from_capture(dict(base_pose={'pos':[0,0,0],'quat':[0,0,0,1]},
            trunk_qpos=q[57:61],arm_left_qpos=q[3:11],arm_right_qpos=q[30:38],
            gripper_left_qpos=q[26:28],gripper_right_qpos=q[53:55]),arm_dof=8)
        for arm in ('left','right'):
            position,quaternion=eef_pose(state,arm,q[3:11] if arm=='left' else q[30:38])
            left,right,metadata=run_external_ik(state,[dict(eef_pos=position.tolist(),quat=quaternion.tolist())],
                pos_tol_m=.01,ori_tol_deg=3.,active_arms=(arm,))
            result=(left if arm=='left' else right)[0]
            assert result.get('ok'),result
            report['checks']['upstream_ik_'+arm]=dict(result=result,metadata=metadata)
        report['passed']=True
    except Exception as error:
        report.update(error=repr(error),traceback=traceback.format_exc())
        traceback.print_exc()
    finally:
        close_persistent_ik_workers()
        if client is not None:client.close()
        (args.output/'validation.json').write_text(json.dumps(report,indent=2,default=float)+'\n')
    print(json.dumps(dict(passed=report['passed'],error=report.get('error'))),flush=True)
    return 0 if report['passed'] else 1


if __name__=='__main__':raise SystemExit(main())
