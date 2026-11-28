"""Real native GPU checks for the additional 40cm chassis-centred disk."""
from mobilerua.config.b1k.paths import ROOT
import argparse
import json
from pathlib import Path
import sys
import traceback

import numpy as np

sys.path.insert(0,str(ROOT))
from mobilerua.config.b1k.paths import curobo_python, cache_root
from mobilerua.planning.b1k.curobo_client import CuRoboClient
from mobilerua.planning.b1k.curobo_protection import chassis_center
from mobilerua.planning.navigation.common.heading_control import rollout_twist
from mobilerua.planning.navigation.common.navigation_reference import shift_pose
from mobilerua.evaluation.b1k.validation_sources import validation_source_sha256


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--gpu',type=int,required=True)
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    cfg=dict(curobo_python=curobo_python(),
        curobo_cache_dir=str(cache_root()/'curobo'),
        self_mask_gpu_physical_index=args.gpu,controller_update_hz=6.,curobo_mpc_update_hz=1.,
        controller_async=True,pause_while_waiting_controller=True,
        curobo_startup_timeout_seconds=300.,curobo_request_timeout_seconds=180.)
    urdf=ROOT/'mobilerua/robots/r1_pro/assets/profile/assets/models/r1pro/urdf/r1pro_8dof_hf250.urdf'
    offset=chassis_center(urdf);q=np.zeros(65);q[26:28]=q[53:55]=.05
    yy,zz=np.meshgrid(np.arange(-20,21),np.arange(2,8))
    wall=np.column_stack((np.full(yy.size,12),yy.ravel(),zz.ravel())).astype(np.int64)
    empty=np.empty((0,3),np.int64)
    report=dict(passed=False,physical_gpu=args.gpu,protection_radius_m=.4,
        center_offset_base_xy_m=offset.tolist(),checks={},
        source_sha256=validation_source_sha256(__file__))
    clients=[]
    try:
        original=CuRoboClient(cfg,args.output/'original',urdf);clients.append(original)
        protected=CuRoboClient({**cfg,'navigation_protection_radius_m':.4},args.output/'protected',urdf)
        clients.append(protected)
        original_spheres=original.report['robot_spheres']
        protected_spheres=protected.report['robot_spheres']
        assert original_spheres>0 and protected_spheres==original_spheres+1,(
            original_spheres,protected_spheres)
        report['checks']['protection_adds_one_sphere']=dict(
            original=original_spheres,protected=protected_spheres)
        assert protected.report['world_collision_enabled'] and protected.report['self_collision_enabled']
        for client in clients:
            client.call('update_world',occupied_keys=empty,map_revision=0,pose=[0.,0.,0.],held_objects=[])
            assert client.call('check',proprio=q.tolist(),poses=[[0.,0.,0.]])['status']=='clear'
            client.call('update_world',occupied_keys=wall,map_revision=1,pose=[0.,0.,0.],held_objects=[])
        # The wall begins at x=.60. Chassis centres x=.15/.25 leave 45/35cm;
        # the ordinary physical model fits at .25, while the 40cm disk cannot.
        reference=np.array([[.15,0.,0.],[.25,0.,0.]])
        poses=shift_pose(reference,-offset)
        before=original.call('check',proprio=q.tolist(),poses=poses.tolist())
        after=protected.call('check',proprio=q.tolist(),poses=poses.tolist())
        assert before['valid']==[True,True],before
        assert after['valid']==[True,False],after
        report['checks']['40cm_total_radius_not_an_extra_40cm_body_padding']=dict(before=before,after=after)
        # Rotation must not shift the disk away from the chassis reference.
        circle=protected.call('check',proprio=q.tolist(),poses=shift_pose(
            np.column_stack((np.full(8,.25),np.zeros(8),np.arange(8)*np.pi/4)),-offset).tolist())
        assert not any(circle['valid']),circle
        report['checks']['disk_center_is_yaw_invariant']=True
        # A real native global route must resolve the blocked endpoint and
        # independently pass the same physical+disk collision checker.
        plan=protected.call('base_plan',proprio=q.tolist(),pose=[0.,0.,0.],goal_pose=poses[1].tolist())
        assert plan['status']=='planned' and plan['goal_adjustment'] is not None,plan
        assert plan['traversability']['status']=='clear'
        assert plan['world']['navigation_protection_radius_m']==.4
        report['checks']['global_planner_uses_disk']=dict(goal_adjustment=plan['goal_adjustment'],
            world=plan['world'],waypoints=len(plan['poses']))
        # Run the local optimizer into the wall: execution must keep the disk
        # outside it, while still allowing motion in the available space.
        pose=np.zeros(3);speeds=[];minimum=float('inf');blocked=False
        for step in range(48):
            reply=protected.call('base_step',proprio=q.tolist(),pose=pose.tolist(),
                target_pose=[.5,0.,0.],max_speed=.16,simulation_time=step/6.,command_id='disk-stop')
            if reply['status']=='blocked':blocked=True;break
            velocity=np.asarray(reply['velocity']);speeds.append(float(np.linalg.norm(velocity[:2])))
            pose=rollout_twist(pose,velocity,1/6)[-1];q[:3]=velocity
            center=shift_pose(pose,offset);minimum=min(minimum,float(.6-center[0]))
            assert minimum>=.4-1e-3,('MPC crossed the protected boundary',minimum,reply)
        assert max(speeds,default=0.)>.02,(speeds,pose)
        report['checks']['mpc_and_execution_guard_keep_40cm']=dict(minimum_clearance_m=minimum,
            peak_speed_mps=max(speeds),blocked=blocked,final_pose=pose.tolist())
        # Removing occupied geometry also removes its virtual protection cells.
        cleared=protected.call('update_world',occupied_keys=empty,map_revision=2,pose=pose.tolist(),held_objects=[])
        assert cleared['world']['protection_projection_cells']==0
        assert protected.call('check',proprio=q.tolist(),poses=poses.tolist())['status']=='clear'
        report['checks']['cleared_voxels_do_not_leave_protection_ghosts']=True
        report['passed']=True
    except BaseException as error:
        report['error']=repr(error);report['traceback']=traceback.format_exc();traceback.print_exc()
    finally:
        for client in clients:client.close()
        (args.output/'validation.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)
    return 0 if report['passed'] else 1


if __name__=='__main__':raise SystemExit(main())
