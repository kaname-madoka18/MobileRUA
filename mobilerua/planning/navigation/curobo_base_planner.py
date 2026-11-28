"""Native cuRobo SE(2) planning against observed historical geometry."""
from __future__ import annotations

import time
import numpy as np
from curobo.collision_checking import RobotCollisionChecker,RobotCollisionCheckerCfg
from curobo.motion_planner import MotionPlanner,MotionPlannerCfg

from mobilerua.planning.b1k.curobo_robot import BASE_JOINTS, BODY_JOINTS, active_trajectory, robot_config, body_vector, with_body, navigation_posture
from mobilerua.planning.b1k.common.curobo_world import ObservedVoxelWorld
from mobilerua.planning.navigation.common.heading_control import wrap_angle


class BaseMotionPlanner:
    def __init__(self,engine,*,whole_body=False,collision_cost_only=False,scene_collision_cost_only=False):
        self.engine=engine;self.world=None;self.planner=None;self.checker=None
        self.whole_body=bool(whole_body);self._held_key=None
        self.collision_cost_only=bool(collision_cost_only)
        self.scene_collision_cost_only=bool(scene_collision_cost_only)

    def _prepare(self,q,start,goal):
        held=tuple(sorted({v['arm'] for v in self.engine.held})) if self.whole_body else ()
        if held!=self._held_key:self.planner=None;self.checker=None;self._held_key=held
        # Cover both endpoints and the robot in one metric map. The short
        # rolling MPC window must never silently crop a global route's walls.
        extent=np.abs(goal[:2]-start[:2])+6.
        previous=(256,256,64) if self.world is None else self.world.input_shape
        shape=tuple(max(previous[i],int(np.ceil(x/.05/32))*32) for i,x in enumerate(extent))+(64,)
        if max(shape)>1024:raise ValueError('Navigation span exceeds the native ESDF limit')
        if self.world is None or self.world.input_shape!=shape:
            self.world=ObservedVoxelWorld(shape=shape,
                navigation_protection_radius_m=self.engine.protection_radius,
                navigation_protection_height_range_m=self.engine.protection_height_range,
                world_surface_tolerance_m=self.engine.world.surface_tolerance)
            from mobilerua.planning.b1k.common.curobo_start_exclusion import StartCollisionExclusion
            self.start_exclusion=StartCollisionExclusion(self.world,
                margin_voxels=int(self.engine.config.get('curobo_start_collision_exclusion_voxels',2)))
            self.planner=None;self.checker=None
        center=np.r_[(start[:2]+goal[:2])/2,0.]
        changed=self.world.update(self.engine.world.keys,self.engine.world.revision,center)
        maximum_dt=max(2.,float(np.linalg.norm(goal[:2]-start[:2]))/.1/24)
        if self.planner is not None:
            prior=self.planner.trajopt_solver.config
            required=prior.spline_layout.dense_horizon(maximum_dt,prior.interpolation_dt)
            if required>prior.interpolation_buffer_size:
                self.planner.destroy()
                self.planner=None;self.checker=None
        if self.planner is None:
            import yaml
            from curobo.content import get_task_configs_path
            transition=yaml.safe_load((get_task_configs_path()/'trajopt/transition_bspline_trajopt.yml').read_text())
            transition['transition_model_cfg']['n_knots']=64
            from mobilerua.planning.b1k.curobo_navigation_cost import NavigationCostManagerCfg, forward_optimizer
            optimizer=forward_optimizer(yaml.safe_load((get_task_configs_path()/'trajopt/lbfgs_bspline_trajopt.yml').read_text()),
                weight=self.engine.config.get('curobo_navigation_forward_weight',1000.))
            cfg=MotionPlannerCfg.create(robot=robot_config(self.engine.urdf,self.engine.spheres,
                profile='navigation' if self.whole_body else 'base',proprio=q,base_pose=start,
                held_arms=held),scene_model=self.world.scene,
                metrics_rollout=self._metrics_profile(),
                trajopt_transition_model=transition,
                trajopt_optimizer_configs=[optimizer],cost_manager_config_instance_type=NavigationCostManagerCfg,
                self_collision_check=True,optimizer_collision_activation_distance=.01,
                position_tolerance=.05,orientation_tolerance=.04,num_ik_seeds=8,
                num_trajopt_seeds=4,interpolation_dt=self.engine.navigation_dt,
                # The pinned V2 CUDA graph faults after a base-world change.
                use_cuda_graph=False,interpolation_buffer_size=4000)
            # The arm default (0.2 s/knot) is too short for a 0.16 m/s base
            # and makes otherwise clear detours fail velocity constraints.
            cfg.trajopt_solver_config.maximum_trajectory_dt=maximum_dt
            cfg.trajopt_solver_config.interpolation_buffer_size=max(
                cfg.trajopt_solver_config.interpolation_buffer_size,
                cfg.trajopt_solver_config.minimum_interpolation_buffer_size)
            from mobilerua.planning.b1k.common.curobo_exclusion_scene import TargetCollisionScene
            scene=TargetCollisionScene(cfg.scene_collision_cfg,None)
            self.planner=MotionPlanner(cfg,scene_collision_checker=scene)
            if self.whole_body:
                from curobo.types import ToolPoseCriteria
                self.planner.update_tool_pose_criteria({'torso_link4':ToolPoseCriteria.track_orientation([1.,1.,0.],1.)})
            full=robot_config(self.engine.urdf,self.engine.spheres)
            full['robot_cfg']['kinematics']['tool_frames']=self.engine._check_frames
            self.checker=RobotCollisionChecker(RobotCollisionCheckerCfg.load_from_config(
                robot_config=full,scene_collision_checker=scene,
                collision_activation_distance=0.,self_collision_activation_distance=0.))
        elif changed:
            self.planner.scene_collision_checker.load_collision_model(self.world.scene)
        self.engine._set_attachments(self.checker.kinematics)
        self.planner.trajopt_solver.config.maximum_trajectory_dt=maximum_dt
        self.engine._update_locked(self.planner,'base_path',q,start)

    def _metrics_profile(self):
        from mobilerua.planning.b1k.common.curobo_acceptance import metrics_profile
        return metrics_profile(self.collision_cost_only,directory=self.engine.directory/'acceptance',
            scene_collision_cost_only=self.scene_collision_cost_only)

    def plan(self,request):
        began=time.perf_counter();engine=self.engine
        q=np.asarray(request['proprio'],float);start=np.asarray(request['pose'],float)
        goal=np.asarray(request['goal_pose'],float).copy()
        if goal.shape!=(3,) or not np.isfinite(goal).all():raise ValueError('Expected finite goal_pose[3]')
        goal[2]=start[2]+wrap_angle(goal[2]-start[2])
        frozen=request.get('start_collision_exclusion')
        if frozen is None:frozen=engine.navigation_start(request)['start_collision_exclusion']
        measured_q=q
        q=navigation_posture(q,request.get('torso_target'),request.get('arms_target'))
        self._prepare(q,start,goal)
        self.start_exclusion.apply(self.planner.scene_collision_checker,frozen,start)
        self.checker.collision_constraint.config.scene_collision_checker=self.planner.scene_collision_checker.constraint
        prepared=time.perf_counter()
        initial=(dict(status='clear',collision_rejection=False,collision_verdict='not_checked') if self.collision_cost_only
            else engine.check(np.stack((measured_q,q)),[start,start],world=self.world,checker=self.checker,
                scene_collision_cost_only=self.scene_collision_cost_only))
        if initial['status']!='clear':
            return dict(status='blocked',backend='curobo_v2_motion_planner',poses=[],attempts=[],failure_stage='start',
                reason='Current measured configuration is in collision; retain goal and await a clear observation',
                traversability=initial,start_collision_exclusion=frozen,compute_seconds=time.perf_counter()-began)
        checked=(dict(status='clear',collision_rejection=False,collision_verdict='not_checked') if self.collision_cost_only
            else engine.check(q,[goal],world=self.world,checker=self.checker,
                scene_collision_cost_only=self.scene_collision_cost_only))
        candidates=goal[None]
        # Body pose at the destination is a decision variable in plan_pose.
        adjusted=checked['status']!='clear' and not self.whole_body
        if adjusted and request.get('allow_goal_adjustment',True) is False:
            return dict(status='blocked',backend='curobo_v2_motion_planner',poses=[],attempts=[],
                reason='Destination needs a different body configuration',traversability=checked,
                start_collision_exclusion=frozen,compute_seconds=time.perf_counter()-began)
        if adjusted:
            axis=np.arange(-20,21)*.05
            xy=np.stack(np.meshgrid(axis,axis),-1).reshape(-1,2)
            distance=np.linalg.norm(xy,axis=1)
            xy=xy[distance<=1.+1e-9];distance=distance[distance<=1.+1e-9]
            xy=xy[np.argsort(distance,kind='stable')]+goal[:2]
            candidates=np.column_stack((xy,np.full(len(xy),goal[2])))
            clear=engine.check(q,candidates,world=self.world,checker=self.checker,
                scene_collision_cost_only=self.scene_collision_cost_only)
            candidates=candidates[np.asarray(clear['valid'],bool)]
        attempts=[];review_curve=None
        # Retry nearby endpoints in increasing distance order. A native
        # failure remains a planning failure; never fall back to grid A*.
        candidate_limit=int(request.get('max_candidates',8))
        attempt_limit=int(request.get('max_attempts',5))
        for target in candidates[:candidate_limit]:
            solve_started=time.perf_counter()
            goal_state=engine._state(self.planner.joint_names,q,target)
            goal_state.velocity.zero_()
            if self.whole_body:
                tool_goal=engine.navigation_goal(q,start,target)
                result=self.planner.plan_pose(tool_goal,
                    engine._state(self.planner.joint_names,q,start),max_attempts=attempt_limit)
            else:
                result=self.planner.plan_cspace(goal_state,
                    engine._state(self.planner.joint_names,q,start),max_attempts=attempt_limit)
            passed=result is not None and bool(result.success.any())
            from mobilerua.planning.b1k.curobo_navigation_cost import forward_report
            attempts.append(dict(target=target.tolist(),native_success=passed,
                native_attempts=self.planner.last_planning_attempts,
                planning_attempt_limit=attempt_limit,
                forward_motion_preference=forward_report(self.planner.trajopt_solver),
                native_solve_seconds=time.perf_counter()-solve_started))
            if not passed and result is not None:
                attempts[-1]['diagnostics']={name:getattr(result,name).detach().cpu().tolist()
                    for name in ('feasible','position_error','rotation_error','cspace_error') if getattr(result,name,None) is not None}
            if not passed:
                if request.get('include_review_candidate'):
                    from mobilerua.planning.b1k.common.curobo_candidate import review_candidate
                    candidate=review_candidate(result,self.planner,list(BASE_JOINTS),dict(zip(BASE_JOINTS,start)))
                    if candidate is not None and (review_curve is None or
                            candidate['execution_eligible']and not review_curve['execution_eligible']):
                        review_curve=candidate
                continue
            interpolated=result.get_interpolated_plan()
            raw=interpolated.position.detach().cpu().numpy()
            success=result.success.detach().cpu().numpy();best=None;rejected=[]
            for choice in np.flatnonzero(success.reshape(-1)):
                selected_success=np.zeros_like(success,dtype=bool);selected_success.reshape(-1)[choice]=True
                poses,seed=active_trajectory(raw,interpolated.joint_names,BASE_JOINTS,selected_success)
                bodies=None
                if self.whole_body:
                    available=[n for n in BODY_JOINTS if n in interpolated.joint_names]
                    selected,_=active_trajectory(raw,interpolated.joint_names,available,selected_success)
                    bodies=np.broadcast_to(body_vector(q),(len(poses),20)).copy()
                    bodies[:,[BODY_JOINTS.index(n) for n in available]]=selected
                measured=q if bodies is None else with_body(q,bodies)
                checked=(dict(status='clear',valid=[True]*len(poses),backend='curobo_v2',
                    acceptance_authority='native_solver',extra_harness_constraints=False,physically_verified=False)
                    if self.collision_cost_only or engine.config.get('curobo_trust_native',False) else
                    engine.check(measured,poses,world=self.world,checker=self.checker,
                        scene_collision_cost_only=self.scene_collision_cost_only))
                if checked['status']!='clear':rejected.append(checked);continue
                score=0. if bodies is None else float(np.mean(np.sum((bodies-body_vector(q))**2,axis=1)))
                if best is None or score<best[0]:best=(score,poses,bodies,seed,checked)
            if best is None:
                attempts[-1]['execution_rejections']=rejected
                continue
            _,poses,bodies,seed,checked=best
            adjustment=(dict(requested_goal=goal[:2].tolist(),resolved_goal=target[:2].tolist(),
                distance_m=float(np.linalg.norm(target[:2]-goal[:2])),search_radius_m=1.,
                collision_authority='curobo_v2',final_yaw_unchanged=True) if adjusted else None)
            return dict(status='planned',backend='curobo_v2_motion_planner',poses=poses.tolist(),
                collision_cost_only=self.collision_cost_only,collision_rejection=not self.collision_cost_only,
                world_collision_rejection=not (self.collision_cost_only or self.scene_collision_cost_only),
                trajectory_sample_dt=float(interpolated.dt.reshape(-1)[0]),
                resolved_goal_pose=target.tolist(),goal_adjustment=adjustment,selected_seed=seed,
                traversability=checked,world=self.world.report,attempts=attempts,
                start_collision_exclusion=frozen,optimizer_collision_activation_distance_m=.01,
                planning_mode='whole_body' if self.whole_body else 'base',
                body_postures=None if bodies is None else bodies.tolist(),
                body_joint_names=list(BODY_JOINTS) if bodies is not None else [],
                active_joint_names=list(self.planner.joint_names),torso_target=q[57:61].tolist(),
                arms_target=np.r_[q[3:11],q[30:38]].tolist(),
                held_pose_constraint='fixed_relative_to_chassis' if self._held_key else None,
                model_prepare_seconds=prepared-began,compute_seconds=time.perf_counter()-began)
        return dict(status='unreachable' if not len(candidates) else 'planning_failed',
            backend='curobo_v2_motion_planner',poses=[],attempts=attempts,
            **({}if review_curve is None else dict(review_candidate=review_curve)),
            reason='No full-body-valid endpoint within 1m' if not len(candidates) else 'Native trajectory constraints did not converge',
            start_collision_exclusion=frozen,optimizer_collision_activation_distance_m=.01,
            model_prepare_seconds=prepared-began,compute_seconds=time.perf_counter()-began)
