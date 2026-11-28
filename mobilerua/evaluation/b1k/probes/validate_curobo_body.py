"""Real GPU whole-body planning/execution checks, without a simulator reset."""
from mobilerua.config.b1k.paths import ROOT
import argparse
import json
from pathlib import Path
import sys
import time
import traceback

import numpy as np

sys.path.insert(0,str(ROOT))
from mobilerua.config.b1k.paths import curobo_python, cache_root
from mobilerua.planning.b1k.curobo_client import CuRoboClient
from mobilerua.planning.b1k.curobo_robot import body_vector, with_body, BASE_JOINTS
from mobilerua.planning.navigation.common.heading_control import rollout_twist
from mobilerua.perception.mapping.common.torch_voxel_map import cuda_device_for_physical
from mobilerua.evaluation.b1k.validation_sources import validation_source_sha256


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--gpu',type=int,required=True)
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    device = cuda_device_for_physical(args.gpu)
    cfg=dict(curobo_python=curobo_python(),
        curobo_cache_dir=str(cache_root()/'curobo'),
        self_mask_gpu_physical_index=args.gpu,controller_update_hz=6.,curobo_mpc_update_hz=.5,
        controller_async=True,pause_while_waiting_controller=True,navigation_protection_radius_m=.4,
        curobo_startup_timeout_seconds=300.,curobo_request_timeout_seconds=240.)
    urdf=ROOT/'mobilerua/robots/r1_pro/assets/profile/assets/models/r1pro/urdf/r1pro_8dof_hf250.urdf'
    q=np.zeros(65);q[26:28]=q[53:55]=.05;empty=np.empty((0,3),np.int64)
    report=dict(passed=False,physical_gpu=args.gpu,checks={},
        source_sha256=validation_source_sha256(__file__))
    client=None
    try:
        client=CuRoboClient(cfg,args.output/'worker',urdf)
        report['worker']=client.report
        def update(keys,revision,held=(),**extra):
            return client.call('update_world',occupied_keys=keys,map_revision=revision,pose=[0.,0.,0.],held_objects=list(held),**extra)
        update(empty,'empty')
        route=client.call('body_plan',proprio=q.tolist(),pose=[0.,0.,0.],goal_pose=[.4,0.,0.],max_attempts=2)
        assert route['status']=='planned',route
        bodies=np.asarray(route['body_postures']);poses=np.asarray(route['poses'])
        assert bodies.shape==(len(poses),20) and route['traversability']['status']=='clear'
        assert tuple(route['active_joint_names'])==BASE_JOINTS,route['active_joint_names']
        np.testing.assert_allclose(bodies,np.broadcast_to(body_vector(q),(len(poses),20)),atol=1e-6)
        report['checks']['native_3dof_navigation_fixed_body']=dict(waypoints=len(poses),
            active_joint_names=route['active_joint_names'],seconds=route['compute_seconds'])
        print('Native body plan passed',flush=True)
        # A ceiling occupies the destination, so the rigid-body endpoint is
        # invalid. Folding the torso used to fit; navigation must now refuse
        # that escape while the full collision model still sees the ceiling.
        xx,yy,zz=np.meshgrid(np.arange(8,19),np.arange(-6,7),np.arange(25,39),indexing='ij')
        roof=np.column_stack((xx.ravel(),yy.ravel(),zz.ravel()))
        update(roof,'ceiling')
        base=client.call('base_plan',proprio=q.tolist(),pose=[0.,0.,0.],goal_pose=[.65,0.,0.],
            allow_goal_adjustment=False,max_attempts=1,start_collision_exclusion=dict(active=False))
        assert base['status']=='blocked',base
        route=client.call('body_plan',proprio=q.tolist(),pose=[0.,0.,0.],goal_pose=[.65,0.,0.],max_attempts=3,
            start_collision_exclusion=dict(active=False))
        assert route['status'] in ('blocked','unreachable','planning_failed'),route
        assert not route['poses'],route
        report['checks']['torso_only_ceiling_escape_rejected']=dict(rigid_status=base['status'],
            fixed_torso_status=route['status'],attempts=route['attempts'])
        print('Fixed torso rejects ceiling passed',flush=True)
        # Navigation's native MPC moves only the chassis. Even an obsolete
        # body_target must not move arms or torso; feedback drift and a world
        # refresh must retain the navigation-start body anchor.
        update(empty,'body-mpc');pose=np.zeros(3);start=body_vector(q)
        desired=start.copy();desired[7]=-.5;desired[:4]=[.1,-.1,.1,0.]
        torso_anchor=q[57:61].copy();arms_anchor=start[4:].copy()
        trace=[]
        for tick in range(24):
            if tick==10:
                q[57:61]+=.002;q[3:11]+=.002;q[30:38]-=.002
            reply=client.call('base_step',proprio=q.tolist(),pose=pose.tolist(),target_pose=[.3,0.,0.],
                body_target=desired.tolist(),torso_target=torso_anchor.tolist(),arms_target=arms_anchor.tolist(),
                max_speed=.16,simulation_time=tick/6.,command_id='body-mpc')
            assert reply['status']=='moving' and reply['body_target'] is not None,reply
            target=np.asarray(reply['body_target']);velocity=np.asarray(reply['velocity'])
            assert np.max(abs(target-body_vector(q)))<=.100001
            np.testing.assert_allclose(target,start,atol=1e-7)
            if tick==12:update(empty,'body-mpc-map-refresh')
            pose=rollout_twist(pose,velocity,1/6)[-1];q=with_body(q,target);q[:3]=velocity
            trace.append(dict(pose=pose.tolist(),body=target.tolist(),optimization_performed=reply['optimization_performed']))
        np.testing.assert_allclose(body_vector(q),start,atol=1e-7)
        assert pose[0]>.02,dict(reason='chassis did not move',final_pose=pose.tolist())
        report['checks']['native_mpc_moves_chassis_fixed_body']=dict(final_pose=pose.tolist(),
            body_change_rad=float(np.max(abs(body_vector(q)-start))),trace=trace)
        print('Coupled MPC passed',flush=True)
        q[:3]=0.;pose=np.zeros(3)
        held=[dict(arm='left',center=[0.,0.,.08],radius=.035)]
        update(empty,'carrying',held)
        carry=client.call('body_plan',proprio=q.tolist(),pose=pose.tolist(),goal_pose=[.3,0.,.1],max_attempts=2)
        assert carry['status']=='planned',carry
        carry_body=np.asarray(carry['body_postures'])
        np.testing.assert_allclose(carry_body,np.broadcast_to(body_vector(q),carry_body.shape),atol=1e-5)
        assert carry['held_pose_constraint']=='fixed_relative_to_chassis'
        report['checks']['held_grasp_and_torso_remain_fixed']=True
        unstable=q.copy();unstable[57:61]=[1.,0.,-1.,0.]
        unstable_check=client.call('check',proprio=unstable.tolist(),poses=[[0.,0.,0.]])
        # The submitted 250kg base stabilizes the former 47.63kg fixture.
        assert unstable_check['status']=='clear',unstable_check
        update(empty,'tilted-support',held,base_attitude=[0.,0.,.8])
        tilted_check=client.call('check',proprio=unstable.tolist(),poses=[[0.,0.,0.]])
        assert tilted_check['status']=='blocked' and tilted_check['diagnostics']['support_margin_min_m']<0,tilted_check
        update(empty,'floor-constraint',held)
        floor=q.copy();floor[57:61]=[1.7,.8,-.5,0.]
        floor[3:11]=floor[30:38]=0.
        floor_check=client.call('check',proprio=floor.tolist(),poses=[[0.,0.,0.]])
        assert floor_check['status']=='blocked' and not all(floor_check['diagnostics']['upper_body_floor_clear']),floor_check
        report['checks']['support_and_floor_constraints']=dict(heavy_base_historical_pose=unstable_check,support=tilted_check,floor=floor_check)
        from types import SimpleNamespace
        from mobilerua.perception.b1k.held_envelope import observed_envelopes
        toy_kin=SimpleNamespace(eef_fk=lambda *a:np.array([[1,0,0,0],[0,1,0,0],[0,0,1,1],[0,0,0,1]],float))
        toy_depth=np.ones((64,64),np.float32)
        fitted=observed_envelopes(toy_depth,np.array([[200.,0,32],[0,200.,32],[0,0,1]]),np.eye(4),
            np.zeros((64,64),bool),toy_kin,q,[True,False],device=device)
        assert 1<len(fitted)<=32 and all(v['source']=='observed_depth_grasp_component' and v['radius']<.15 for v in fitted),fitted
        report['checks']['held_envelope_fitted_from_rgbd_on_gpu']=fitted
        # Keep an explicit strict baseline. Public navigation now shares a
        # captured start-voxel feasibility policy with its MPC/live checks.
        wall=np.array([[x,y,z] for x in range(-2,3) for y in range(-2,3) for z in range(2,9)])
        update(wall,'blocked-start')
        blocked=client.call('body_plan',proprio=q.tolist(),pose=pose.tolist(),goal_pose=[.3,0.,0.],max_attempts=1,
            start_collision_exclusion=dict(active=False))
        assert blocked['status']=='blocked' and not blocked['poses']
        report['checks']['colliding_start_remains_stopped']=True
        update(empty,'removed')
        assert client.call('check',proprio=q.tolist(),poses=[pose.tolist()])['status']=='clear'
        report['checks']['removed_obstacle_clears_recovery_condition']=True
        contact=np.array([[6,y,z] for y in range(-12,13) for z in range(2,7)])
        update(contact,'shallow-chassis-contact',held)
        assert client.call('check',proprio=q.tolist(),poses=[pose.tolist()])['status']=='blocked'
        deeper=client.call('check',proprio=q.tolist(),poses=[pose.tolist(),[.02,0.,0.]],allow_start_contact=True)
        assert deeper['status']=='blocked',deeper
        trace=[]
        for tick in range(18):
            strict=client.call('check',proprio=q.tolist(),poses=[pose.tolist()])
            if strict['status']=='clear':break
            retreat=client.call('recovery_step',proprio=q.tolist(),pose=pose.tolist(),goal_pose=[-.3,0.,0.])
            assert retreat['status']=='moving',retreat
            assert retreat['traversability']['contact_recovery']['accepted'],retreat
            pose=rollout_twist(pose,retreat['velocity'],1/6)[-1]
            trace.append(dict(pose=pose.tolist(),recovery=retreat['traversability']['contact_recovery']))
        assert strict['status']=='clear' and trace,dict(strict=strict,trace=trace)
        report['checks']['checked_contact_retreat_reaches_clear_configuration']=trace
        report['checks']['deeper_contact_is_rejected']=True
        report['passed']=True
    except BaseException as error:
        report['error']=repr(error);report['traceback']=traceback.format_exc();traceback.print_exc()
    finally:
        if client is not None:client.close()
        (args.output/'validation.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ('source_sha256','checks')},indent=2),flush=True)
    return 0 if report['passed'] else 1


if __name__=='__main__':raise SystemExit(main())
