"""Persistent cuRobo V2 solvers, loaded only in the isolated NVIDIA worker."""
from __future__ import annotations

import math
import gc
import json
import os
import time
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from mobilerua.config.b1k.paths import ROOT, dependency_path

from curobo.collision_checking import RobotCollisionChecker, RobotCollisionCheckerCfg
from curobo.model_predictive_control import ModelPredictiveControl, ModelPredictiveControlCfg
from curobo.motion_planner import MotionPlanner, MotionPlannerCfg
from curobo.types import GoalToolPose, JointState, Pose

from mobilerua.planning.b1k.curobo_robot import ALL_JOINTS, ARM_JOINTS, BASE_JOINTS, BODY_JOINTS, body_vector, with_body, active_trajectory, joint_values, joint_vector, joint_velocity_vector, prepare_robot, robot_config, navigation_posture
from mobilerua.planning.b1k.common.curobo_world import ObservedVoxelWorld
from mobilerua.planning.navigation.curobo_mpc_schedule import MPCSchedule, refresh_reason, bounded_velocity, local_mpc_goal, local_mpc_route, optimize_mpc_sequence
from mobilerua.planning.b1k.curobo_protection import protection_radius, chassis_height_range
from mobilerua.planning.navigation.common.heading_control import rollout_twist, wrap_angle
from mobilerua.planning.b1k.common.curobo_contact_recovery import world_contact_only, reducing_world_contact, native_position_bounds_valid
from mobilerua.robots.r1_pro.base_limits import navigation_limits, BASE_COMMAND_MARGIN
from mobilerua.robots.r1_pro.contract import NAVIGATION_JOINT_POSITION_TOLERANCE
from mobilerua.planning.b1k.common.curobo_solver_cache import SolverCache, planning_request


class CuRoboEngine:
    def __init__(self, config, directory, urdf_path):
        self.config, self.directory = config, Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        import yaml
        self.manipulation_dynamics = yaml.safe_load((ROOT /
            'configs/b1k/planner/manipulation_dynamics.yaml').read_text())
        self.protection_radius=protection_radius(config.get('navigation_protection_radius_m',0.))
        self.maximum_linear_speed,self.maximum_yaw_rate=navigation_limits(config)
        self.protection_height_range=tuple(config.get('navigation_protection_height_range_m',chassis_height_range(urdf_path)))
        self.urdf, self.spheres = prepare_robot(urdf_path, self.directory/'robot',
            navigation_protection_radius_m=self.protection_radius,
            maximum_linear_speed=self.maximum_linear_speed,maximum_yaw_rate=self.maximum_yaw_rate)
        self.world = ObservedVoxelWorld(shape=tuple(config.get('curobo_world_shape', (128,128,64))),
            navigation_protection_radius_m=self.protection_radius,
            navigation_protection_height_range_m=self.protection_height_range,
            world_surface_tolerance_m=config.get('curobo_world_surface_tolerance_m',0.))
        self.control_dt = 1./float(config.get('controller_update_hz',6.))
        # Preserve the navigation spline's original six-Hz knot spacing when
        # upstream manipulation raises the observation/action loop to30Hz.
        self.navigation_dt = 1./float(config.get('navigation_control_hz',6.))
        # Manipulation outputs the native spline at the simulator's control
        # cadence; navigation retains its independent MPC/decision frequency.
        self.manipulation_dt = 1./30.
        self._mpc_schedule=MPCSchedule(config.get('curobo_mpc_update_hz',.5))
        self.mpc_max_reuse_seconds=float(config.get('curobo_mpc_max_reuse_seconds',.5))
        if not math.isfinite(self.mpc_max_reuse_seconds) or self.mpc_max_reuse_seconds<self.control_dt-1e-9:
            raise ValueError('MPC reuse window must cover at least one feedback period')
        self._mpc_execution=None
        self.hold_seconds = (max(self.control_dt,float(config.get('controller_max_action_age_steps',30))/30.)
            if config.get('controller_async',False) and not config.get('pause_while_waiting_controller',False)
            else self.control_dt)
        self.base_attitude=np.zeros(3)
        full = robot_config(self.urdf, self.spheres)
        tree=ET.parse(self.urdf).getroot()
        self._joint_links={j.get('name'):(j.find('parent').get('link'),j.find('child').get('link'))
            for j in tree.findall('joint') if j.get('type')!='fixed'}
        frames=full['robot_cfg']['kinematics']['tool_frames']
        inertials=[]
        for link in tree.findall('link'):
            inertial=link.find('inertial')
            if inertial is None:continue
            origin=inertial.find('origin')
            local=np.fromstring(origin.get('xyz','0 0 0'),sep=' ') if origin is not None else np.zeros(3)
            inertials.append((link.get('name'),float(inertial.find('mass').get('value')),local))
        self._mass_links=[n for n,m,c in inertials]
        self._masses=torch.tensor([m for n,m,c in inertials],device='cuda',dtype=torch.float32)
        self._masses/=self._masses.sum()
        self._local_com=torch.tensor(np.array([c for n,m,c in inertials]),device='cuda',dtype=torch.float32)
        from mobilerua.robots.r1_pro.kinematics import URDFKinematics
        kin=URDFKinematics(urdf_path)
        self.public_kin=kin
        support=np.array([kin.fk(f'steer_motor_link{i}',{})[:2,3] for i in (1,2,3)])
        edges=np.roll(support,-1,axis=0)-support
        normals=np.column_stack((-edges[:,1],edges[:,0]));normals/=np.linalg.norm(normals,axis=1)[:,None]
        normals*=np.sign(np.sum((support.mean(0)-support)*normals,axis=1))[:,None]
        self._support_points=torch.tensor(support,device='cuda',dtype=torch.float32)
        self._support_normals=torch.tensor(normals,device='cuda',dtype=torch.float32)
        self._mass_indices=None;self._floor_exempt=None
        full['robot_cfg']['kinematics']['tool_frames']=list(dict.fromkeys([
            *frames,'left_finger_pad','right_finger_pad',*self._mass_links,
            *(name for pair in self._joint_links.values() for name in pair)]))
        self._check_frames=full['robot_cfg']['kinematics']['tool_frames']
        self.checker = RobotCollisionChecker(RobotCollisionCheckerCfg.load_from_config(
            robot_config=full, scene_model=self.world.scene,
            collision_activation_distance=0., self_collision_activation_distance=0.))
        from mobilerua.planning.b1k.curobo_target_exclusion import TargetCollisionExclusion
        self.target_collision_exclusion = TargetCollisionExclusion()
        if config.get('curobo_ik_cuda_graph', False):
            self.target_collision_exclusion.prepare_graph_inputs(self.world.device, torch.float32)
        from mobilerua.planning.b1k.common.curobo_start_exclusion import StartCollisionExclusion
        self.start_collision_exclusion = StartCollisionExclusion(self.world,
            margin_voxels=int(config.get('curobo_start_collision_exclusion_voxels', 2)))
        self.navigation_start_exclusion = StartCollisionExclusion(self.world,
            margin_voxels=int(config.get('curobo_start_collision_exclusion_voxels', 2)))
        self._navigation_checker = None
        self._arm_checkers = {}
        self.mpc = None
        self.base_planner = None
        self.body_planner = None
        self._mpc_cache={};self._mpc_mode=None
        # Retain the two most recent single-arm profiles. Other profiles keep
        # the separate one-large limit; active requests remain pinned.
        self.planners = SolverCache(int(config.get('curobo_planner_cache_entries', 2)),
            release=self._release_planner, collect=self._collect_planners,
            maximum_large_entries=int(config.get('curobo_large_planner_cache_entries', 1)))
        self._locked_keys = {}
        self._locked_indices = {}
        self._mpc_yaw=None
        self._mpc_last_pose=None
        self._mpc_needs_reset=False
        self.held = []
        self.mapper = None
        self.report = dict(backend='curobo_v2', device='cuda:0', collision_padding_m=0.,
            world_surface_tolerance_m=self.world.surface_tolerance,
            worker_pid=os.getpid(),
            gpu_name=torch.cuda.get_device_name(0),torch_version=torch.__version__,cuda_version=torch.version.cuda,
            robot_spheres=sum(len(v) for v in self.spheres['collision_spheres'].values()),
            collision_sphere_cover=self.spheres.get('collision_sphere_cover'),
            manipulation_interpolation_hz=1./self.manipulation_dt,
            planner_cache_maximum_entries=self.planners.maximum_entries,
            planner_cache_large_maximum_entries=self.planners.maximum_large_entries,
            manipulation_dynamics=self.manipulation_dynamics,
            navigation_protection_radius_m=self.protection_radius,
            navigation_protection_height_range_m=list(self.protection_height_range),
            navigation_body_avoidance=False,navigation_active_dofs=3,
            navigation_forward_preference_weight=float(config.get('curobo_navigation_forward_weight',1000.)),
            navigation_body_posture='half_height_home_or_current_body_locked',collision_recovery_retains_goal=True,
            navigation_protection_reference='base_footprint_center',
            self_collision_enabled=True, world_collision_enabled=True, position_tolerance_m=.05)

    def _state(self, names, q, pose):
        value = torch.as_tensor(joint_vector(names,q,pose,self.base_attitude), device='cuda', dtype=torch.float32).unsqueeze(0)
        state = JointState.from_position(value, joint_names=list(names))
        state.velocity = torch.as_tensor(joint_velocity_vector(names,q,pose,self.base_attitude),
            device='cuda',dtype=torch.float32).unsqueeze(0)
        # Public proprioception contains qdot, but no measured acceleration.
        state.acceleration = torch.zeros_like(value)
        return state

    def _set_attachments(self, kinematics):
        params = kinematics.config.kinematics_config
        signature=tuple((v['arm'],tuple(v['center']),float(v['radius'])) for v in self.held)
        if getattr(params,'_harness_attachment_signature',None)==signature:return
        # The native API accepts all spheres of a link at once. Each per-sphere
        # call performs a CUDA nonzero/synchronization, even for unchanged data.
        values={}
        for arm in ('left','right'):
            name = 'attached_object_'+arm+'_eef_link'
            objects = [v for v in self.held if v.get('arm') == arm]
            if len(objects) > params.get_number_of_spheres(name):raise ValueError('Too many held-object spheres')
            value=np.asarray([[*obj['center'],obj['radius']] for obj in objects],float).reshape(-1,4)
            if not np.isfinite(value).all() or (value[:,3]<=0).any():raise ValueError('Invalid observed held-object envelope')
            values[name]=value
        for name,value in values.items():
            params.disable_link_spheres(name)
            if len(value):params.update_link_spheres(name,torch.as_tensor(value,device='cuda',dtype=torch.float32))
        params._harness_attachment_signature=signature

    def update(self, request):
        began=time.perf_counter()
        self.base_attitude=np.asarray(request.get('base_attitude',[0.,0.,0.]),float)
        self.held = request.get('held_objects',[])
        changed = self.world.update(request.get('occupied_keys',[]),request['map_revision'],request['pose'])
        # Target-radius immunity is retired. Historical diagnostic utilities
        # may still read this report, but production requests cannot enable it.
        self.target_collision_exclusion.update(None)
        esdf_done=time.perf_counter()
        if changed:
            self.checker.update_world(self.world.scene)
            if self._navigation_checker is not None:self._navigation_checker.update_world(self.world.scene)
            for checker in self._arm_checkers.values():checker.update_world(self.world.scene)
            for mpc in self._mpc_cache.values():mpc.scene_collision_checker.load_collision_model(self.world.scene)
        if changed:
            for planner in self.planners.values():
                planner.scene_collision_checker.load_collision_model(self.world.scene)
        self._set_attachments(self.checker.kinematics)
        return {'status':'ready', 'world':self.world.report, **self.report,
            'world_update':dict(esdf_changed=changed,esdf_seconds=esdf_done-began,
                solver_upload_seconds=time.perf_counter()-esdf_done,total_seconds=time.perf_counter()-began),
            'target_collision_exclusion':self.target_collision_exclusion.report}

    def _update_locked(self, solver, profile, q, pose):
        params=solver.kinematics.config.kinematics_config
        state=params.lock_jointstate
        names=[] if state is None else state.joint_names
        values=joint_values(q,pose,self.base_attitude)
        values.update({f'steer_motor_joint{i}':0. for i in (1,2,3)})
        key=tuple(values[n] for n in names)
        owner=(id(solver),profile)
        if self._locked_keys.get(owner)!=key:
            # Re-bake only the locked joint's local transform. Native CUDA FK
            # supplies parent/child poses; model topology, sphere buffers and
            # CUDA-graph addresses stay fixed. No URDF parsing in control ticks.
            full_state=self.checker.kinematics.compute_kinematics(
                self._state(self.checker.kinematics.joint_names,q,pose))
            tools=full_state.tool_poses
            matrices=Pose(position=tools.position[0,0],quaternion=tools.quaternion[0,0],
                normalize_rotation=False).get_matrix()
            if owner not in self._locked_indices:
                parents,children,indices=[],[],[]
                for name in names:
                    a,b=self._joint_links[name]
                    parents.append(tools.tool_frames.index(a));children.append(tools.tool_frames.index(b))
                    indices.append(params.link_name_to_idx_map[b])
                self._locked_indices[owner]=tuple(torch.as_tensor(x,device='cuda',dtype=torch.long)
                    for x in (parents,children,indices))
            parents,children,indices=self._locked_indices[owner]
            # Keep these tiny rigid-transform products out of TF32. A rounded
            # parent inverse can otherwise shift locked spheres by ~1mm.
            a,b=matrices[parents].double(),matrices[children].double()
            rotation=a[:,:3,:3].transpose(-1,-2)
            local=torch.empty((len(names),3,4),device='cuda',dtype=torch.float32)
            local[:,:,:3]=rotation@b[:,:3,:3]
            local[:,:,3]=(rotation@(b[:,:3,3]-a[:,:3,3])[...,None])[...,0]
            params.fixed_transforms[indices]=local
            if state is not None:state.position.copy_(torch.as_tensor(key,device='cuda',dtype=torch.float32).reshape_as(state.position))
            if params._dynamics_model is not None:
                # V2 caches inertias collapsed across locked joints. The
                # public update refreshes them in place after their transforms
                # change, including models already held by native TimeOpt.
                solver.kinematics.update_kinematics_config(params)
            self._locked_keys[owner]=key
        self._set_attachments(solver.kinematics)

    def _select_mpc(self,whole_body, *, collision_cost_only=False,scene_collision_cost_only=False):
        held=tuple(sorted({v['arm'] for v in self.held})) if whole_body else ()
        # Retain future knots after the next scheduled solve. With 12 knots
        # at 6Hz and 0.5Hz optimization the whole seed expired every time,
        # forcing an 80-iteration cold start rather than a 20-iteration warm one.
        knots=max(12,int(math.ceil(self._mpc_schedule.period/self.navigation_dt))+4)
        mode=('navigation' if whole_body else 'base',held,knots)
        if collision_cost_only:mode+=('collision_cost_only',)
        elif scene_collision_cost_only:mode+=('scene_collision_cost_only',)
        if mode!=self._mpc_mode:
            self.mpc=self._mpc_cache.get(mode);self._mpc_mode=mode
            self._mpc_execution=None;self._mpc_needs_reset=True;self._mpc_schedule.reset()
        return mode,held

    def _get_mpc(self, q, pose, *, whole_body=False, collision_cost_only=False,scene_collision_cost_only=False):
        mode,held=self._select_mpc(whole_body,collision_cost_only=collision_cost_only,
            scene_collision_cost_only=scene_collision_cost_only)
        if self.mpc is None:
            import yaml
            from curobo.content import get_task_configs_path
            optimizer=yaml.safe_load((get_task_configs_path()/'mpc/lbfgs_mpc.yml').read_text())
            optimizer['optimizer'].update(inner_iters=4,num_iters=20)
            from mobilerua.planning.b1k.curobo_navigation_cost import NavigationCostManagerCfg, forward_optimizer
            optimizer=forward_optimizer(optimizer,weight=(0. if collision_cost_only else
                self.config.get('curobo_navigation_forward_weight',1000.)))
            from mobilerua.planning.b1k.common.curobo_acceptance import metrics_profile
            cfg = ModelPredictiveControlCfg.create(
                robot=robot_config(self.urdf,self.spheres,profile=mode[0],proprio=q,base_pose=pose,base_attitude=self.base_attitude,held_arms=held),
                optimizer_configs=[optimizer],
                cost_manager_config_instance_type=NavigationCostManagerCfg,
                metrics_rollout=metrics_profile(collision_cost_only,directory=self.directory/'acceptance',
                    scene_collision_cost_only=scene_collision_cost_only),
                # This pinned V2 spline kernel interprets optimization_dt
                # as the INTERPOLATED sample dt (and multiplies it by four
                # for a knot). Passing the 1/6s feedback period stretched
                # every trajectory/horizon by 4x and suppressed base speed.
                scene_model=self.world.scene, optimization_dt=self.navigation_dt/4., interpolation_steps=4,
                position_tolerance=.05, orientation_tolerance=.04,
                optimizer_collision_activation_distance=.01, self_collision_check=True,
                squared_l2_regularization_weight=[.01,1.,.1,0.,0.],
                # At 1Hz there is budget for a converged solve. The former
                # 20/8 iteration budget often left the zero-motion seed in
                # place, especially with the corrected, shorter horizon.
                warm_start_optimization_num_iters=int(self.config.get('curobo_mpc_warm_iters',80)),
                cold_start_optimization_num_iters=int(self.config.get('curobo_mpc_cold_iters',80)),
                # The pinned V2 optimizer's CUDA graph faults on a cold pure
                # rotation problem. Keep eager CUDA execution for base MPC;
                # arm trajectory planning retains its validated CUDA graphs.
                use_cuda_graph=False, num_control_points=mode[2])
            from mobilerua.planning.b1k.common.curobo_exclusion_scene import TargetCollisionScene
            scene=TargetCollisionScene(cfg.scene_collision_cfg,None)
            self.mpc = ModelPredictiveControl(cfg,scene_collision_checker=scene)
            self.mpc.setup(self._state(self.mpc.joint_names,q,pose))
            if whole_body:
                from curobo.types import ToolPoseCriteria
                self.mpc.update_tool_pose_criteria({'torso_link4':ToolPoseCriteria.track_orientation([1.,1.,0.],1.)})
                if self.config.get('curobo_trust_native',False):
                    # The chassis already has a tool-pose goal. Pulling its
                    # virtual joints to that goal at every knot a second time
                    # makes the native MPC violate its velocity constraints.
                    # Joint-position tracking is for the auxiliary arm fold.
                    weights=torch.tensor([0. if n in BASE_JOINTS else 1. for n in self.mpc.joint_names],
                        device='cuda',dtype=torch.float32)
                    for rollout in self.mpc.get_all_rollout_instances(include_optimizer_rollouts=True):
                        for cost in rollout.get_cost_component_by_name('cspace'):
                            if cost is not None:cost.config.cspace_target_dof_weight.copy_(weights)
            self._mpc_cache[mode]=self.mpc
            self._mpc_last_pose=np.asarray(pose,float).copy()
        self._update_locked(self.mpc,'base',q,pose)
        return self.mpc

    def _release_planner(self, key, planner):
        # Inactive reach planners may reference the shared single-arm IK
        # helper. Their next lookup always rebinds that helper before use.
        for other in self.planners.values():
            if getattr(other, 'posture_seed_planner', None) is planner:
                other.posture_seed_planner = None
        if hasattr(planner, 'posture_seed_planner'):
            planner.posture_seed_planner = None
        for exclusion in (self.start_collision_exclusion, self.navigation_start_exclusion):
            exclusion._bindings.pop(id(planner.scene_collision_checker), None)
        planner.destroy()
        for table in (self._locked_keys, self._locked_indices):
            for owner in list(table):
                if owner[0] == id(planner):
                    table.pop(owner)

    @staticmethod
    def _collect_planners():
        torch.cuda.synchronize()
        gc.collect()
        torch.cuda.empty_cache()

    def release_route_planners(self):
        """Release finished global-search models, preserving the live world/MPC."""
        def memory():
            return dict(allocated_mib=torch.cuda.memory_allocated()/1048576,
                reserved_mib=torch.cuda.memory_reserved()/1048576)
        before=memory();released=[];shapes={}
        for name in ('base_planner','body_planner','_review_base_planner','_review_body_planner',
                     '_contact_base_planner','_contact_body_planner'):
            owner=getattr(self,name,None)
            if owner is None or (owner.planner is None and owner.checker is None):continue
            planner=owner.planner
            if planner is not None:
                owner.start_exclusion._bindings.pop(id(planner.scene_collision_checker),None)
                self._release_planner(name,planner)
            # Keep the global ESDF and its maximum extent. Rebuilding it in a
            # smaller window could change the next query's observed geometry.
            owner.planner=owner.checker=None
            shapes[name]=list(owner.world.input_shape)
            owner=planner=None
            released.append(name)
        self._collect_planners()
        return dict(released_profiles=released,retained_world_shapes=shapes,
            memory_before=before,memory_after=memory())

    def _get_planner(self, arm, q, pose, *, joint_space=False,native_accept=False,
                     trajectory_grid=None,collision_cost_only=False,
                     cartesian_waypoints=False,num_knots=None,ignore_collisions=False):
        began=time.perf_counter()
        pose_profile=(native_accept and not joint_space and arm in (
            'left_reach','right_reach','left_reach_pad','right_reach_pad',
            'left_single','right_single','left_single_pad','right_single_pad'))
        key=arm+(':joint_goal' if joint_space else '')+(':native' if native_accept else '')
        if collision_cost_only:key+=':collision_cost_only'
        if ignore_collisions:key+=':ignore_collisions'
        if cartesian_waypoints:key+=f':waypoints{num_knots}'
        if trajectory_grid:
            key += f":grid{trajectory_grid['num_knots']}:{trajectory_grid['sample_dt']}"
        cache_hit=key in self.planners
        compact = arm in ('left_single', 'right_single', 'left_single_pad', 'right_single_pad')
        self.planners.acquire(key, large=not compact)
        if key not in self.planners:
            transition_config = 'trajopt/transition_bspline_trajopt.yml'
            optimizer_config = 'trajopt/lbfgs_bspline_trajopt.yml'
            if native_accept and not cartesian_waypoints:
                import yaml
                transition_config = yaml.safe_load((dependency_path(
                    'vendor/curobo/curobo/content/configs/task') / transition_config).read_text())
                # Four samples per spline span can miss a brief self-contact
                # that the native 30 Hz export then correctly rejects. Refine
                # the optimization itself, preserving every acceptance check.
                # Braking grids already sample at <=25 ms; retain their knot
                # duration because moving_start_grid derives it with factor 4.
                if not trajectory_grid:
                    transition_config['transition_model_cfg']['interpolation_steps'] = 16
                optimizer_config = yaml.safe_load((dependency_path('vendor/curobo/curobo/content/configs/task') / optimizer_config).read_text())
                # Braking near a hard stop must outweigh acceleration smoothing.
                # This changes the optimization objective only; native metrics
                # retain their original limits, weights and acceptance rules.
                optimizer_config['rollout']['cost_cfg']['cspace_cfg']['weight'][0] = 1_000_000.
                if trajectory_grid:
                    transition_config['transition_model_cfg']['n_knots'] = trajectory_grid['num_knots']
                    cspace = optimizer_config['rollout']['cost_cfg']['cspace_cfg']
                    cspace['weight'] = [1_000_000.] * 5
                    cspace['retime_weights'] = False
            selected=arm.split('_')[0]
            model=robot_config(self.urdf,self.spheres,profile=arm,proprio=q,base_pose=pose,base_attitude=self.base_attitude)
            from curobo._src.types.robot import RobotCfg
            model['robot_cfg']['load_dynamics'] = self.manipulation_dynamics['load_dynamics']
            model = RobotCfg.create(model)
            if model.dynamics is not None:
                model.dynamics.gravity = list(self.manipulation_dynamics['gravity'])
            from mobilerua.planning.b1k.common.curobo_acceptance import metrics_profile, without_collisions
            ik_configs = ['ik/lbfgs_ik.yml']
            if ignore_collisions:
                import yaml
                tasks = dependency_path('vendor/curobo/curobo/content/configs/task')
                def collision_free_config(value):
                    if isinstance(value,str):value=yaml.safe_load((tasks/value).read_text())
                    return without_collisions(value)
                optimizer_config = collision_free_config(optimizer_config)
                ik_configs = [collision_free_config(value) for value in ik_configs]
            cfg = MotionPlannerCfg.create(
                robot=model,
                metrics_rollout=metrics_profile(collision_cost_only,directory=self.directory/'acceptance',
                    ignore_collisions=ignore_collisions),
                scene_model=self.world.scene, optimizer_collision_activation_distance=0.,
                self_collision_check=not ignore_collisions,ik_optimizer_configs=ik_configs,
                position_tolerance=.005 if cartesian_waypoints else .008,
                orientation_tolerance=.05 if cartesian_waypoints else .08,
                # Repeated joint-space solves with changed locked transforms
                # fault in this pinned V2/Blackwell CUDA graph. Keep that
                # goal topology separate and eager.
                num_ik_seeds=32 if pose_profile or cartesian_waypoints else 16,
                num_trajopt_seeds=4 if pose_profile or cartesian_waypoints else 2,
                use_cuda_graph=not (joint_space or native_accept),
                interpolation_dt=self.manipulation_dt if native_accept else self.control_dt,
                trajopt_optimizer_configs=[optimizer_config],
                trajopt_transition_model=transition_config,
                interpolation_buffer_size=2400 if native_accept else 1000,
                **({'num_knots':num_knots} if cartesian_waypoints else {}))
            if (self.config.get('curobo_ik_cuda_graph', False) and native_accept
                    and not joint_space
                    and (not cartesian_waypoints or self.config.get('curobo_waypoint_ik_cuda_graph', True))
                    and arm in ('left_reach', 'right_reach', 'left_reach_pad', 'right_reach_pad',
                        'left_single', 'right_single', 'left_single_pad', 'right_single_pad')):
                # Capture only native IK dispatch, including the fixed-width
                # waypoint seed solves. Joint-space topology stays eager.
                # curobo_waypoint_ik_cuda_graph=false restores the old scope.
                # The trajectory optimizer and its acceptance stay eager.
                cfg.ik_solver_config.core_cfg.use_cuda_graph = True
            # Use official solver configuration; no patched factory parameters.
            # Manipulation base and the nonacting arm are already locked.
            if not cartesian_waypoints:
                cfg.trajopt_solver_config.minimum_trajectory_dt=(
                    trajectory_grid['sample_dt'] if trajectory_grid else .002)
                cfg.trajopt_solver_config.maximum_trajectory_dt=(
                    trajectory_grid['sample_dt'] if trajectory_grid else .8 if native_accept else .2)
            cfg.trajopt_solver_config.interpolation_buffer_size=max(
                cfg.trajopt_solver_config.interpolation_buffer_size,
                cfg.trajopt_solver_config.minimum_interpolation_buffer_size)
            if native_accept:
                from mobilerua.planning.b1k.common.curobo_exclusion_scene import TargetCollisionScene
                scene=TargetCollisionScene(cfg.scene_collision_cfg,None)
                planner=MotionPlanner(cfg,scene_collision_checker=scene)
                if '_single' in arm:
                    scene.world_sphere_mask=self._arm_sphere_mask(planner.kinematics,selected)
                scene.load_collision_model(self.world.scene)
                self.planners[key]=planner
            else:self.planners[key] = MotionPlanner(cfg)
            if native_accept and not cartesian_waypoints and not ignore_collisions:
                from mobilerua.planning.b1k.curobo_clearance import configure_optimizer_clearance
                self.planners[key].optimizer_self_clearance=configure_optimizer_clearance(self.planners[key])
        planner = self.planners[key]
        prepared=time.perf_counter()
        self._update_locked(planner,key,q,pose)
        self.last_planner_timing=dict(key=key,cache_hit=cache_hit,cache_size=len(self.planners),
            cache_limit=self.planners.maximum_entries,cache_evictions=self.planners.evictions,
            create_seconds=0. if cache_hit else prepared-began,
            locked_update_seconds=time.perf_counter()-prepared,
            total_seconds=time.perf_counter()-began)
        return planner

    def navigation_base_goal(self,start,target):
        from mobilerua.robots.r1_pro.base_frame import locked_navigation_matrix
        tf=locked_navigation_matrix(start,target,self.base_attitude)
        return Pose.from_numpy(tf[:3,3],Rotation.from_matrix(tf[:3,:3]).as_quat(scalar_first=True))

    def navigation_goal(self,q,start,target):
        base=self.navigation_base_goal(start,target)
        full=self.checker.kinematics.compute_kinematics(self._state(self.checker.kinematics.joint_names,q,start))
        torso=full.tool_poses.to_dict()['torso_link4']
        rotation=Rotation.from_euler('z',target[2]-start[2])*Rotation.from_quat(
            torso.quaternion.detach().cpu().numpy().reshape(-1,4)[0],scalar_first=True)
        torso_goal=Pose.from_numpy(torso.position.detach().cpu().numpy().reshape(-1,3)[0],rotation.as_quat(scalar_first=True))
        return GoalToolPose.from_poses({'base_link':base,'torso_link4':torso_goal},
            ordered_tool_frames=['base_link','torso_link4'],num_goalset=1)

    def _arm_sphere_mask(self, kinematics, arm):
        from mobilerua.planning.b1k.curobo_robot import arm_collision_links
        params=kinematics.config.kinematics_config
        mask=torch.zeros(kinematics.total_spheres,device='cuda',dtype=torch.bool)
        for name in arm_collision_links(self.spheres,arm):
            mask[params.get_sphere_index_from_link_name(name)]=True
        return mask

    def _arm_checker(self, arm, q, pose):
        if arm not in self._arm_checkers:
            from mobilerua.planning.b1k.curobo_robot import scope_self_collision
            model=robot_config(self.urdf,self.spheres,proprio=q,base_pose=pose,base_attitude=self.base_attitude)
            kin=model['robot_cfg']['kinematics']
            kin['tool_frames']=self._check_frames
            scope_self_collision(kin,arm)
            self._arm_checkers[arm]=RobotCollisionChecker(RobotCollisionCheckerCfg.load_from_config(
                robot_config=model,scene_model=self.world.scene,
                collision_activation_distance=0.,self_collision_activation_distance=0.))
        checker=self._arm_checkers[arm]
        self._update_locked(checker,'diagnostic_'+arm,q,pose)
        return checker

    def navigation_start(self,request):
        """Capture measured start boxes once, before asynchronous route planning."""
        q=np.asarray(request['proprio'],float);pose=np.asarray(request['pose'],float)
        state=self.checker.kinematics.compute_kinematics(self._state(self.checker.kinematics.joint_names,q,pose))
        frozen=self.navigation_start_exclusion.capture(state.robot_spheres)
        return dict(status='ready',start_collision_exclusion=dict(frozen,
            map_epoch=request.get('map_epoch'),constraint_scope='native_navigation_plan_mpc_and_live_checks'))

    def _navigation_collision_checker(self,frozen,pose):
        if self._navigation_checker is None:
            from curobo._src.geom.collision.collision_scene import SceneCollisionCfg
            from mobilerua.planning.b1k.common.curobo_exclusion_scene import TargetCollisionScene
            scene=TargetCollisionScene(SceneCollisionCfg(scene_model=self.world.scene),None)
            model=robot_config(self.urdf,self.spheres)
            model['robot_cfg']['kinematics']['tool_frames']=self._check_frames
            self._navigation_checker=RobotCollisionChecker(RobotCollisionCheckerCfg.load_from_config(
                robot_config=model,scene_collision_checker=scene,
                collision_activation_distance=0.,self_collision_activation_distance=0.))
        checker=self._navigation_checker
        self._set_attachments(checker.kinematics)
        self.navigation_start_exclusion.apply(checker.scene_model,frozen,pose)
        # RobotCollisionChecker queries continuous penetration distance even
        # for constraints. Bind only that query to the filtered native scene;
        # optimizer distance/gradient queries retain the full scene adapter.
        checker.collision_constraint.config.scene_collision_checker=checker.scene_model.constraint
        return checker

    def check(self, q, poses, targets=None, *, world=None,checker=None,allow_start_contact=False,native_only=None,
              diagnostic_full_collision=False,collision_arm=None,start_collision_exclusion=None,
              scene_collision_cost_only=False,collision_cost_only=False):
        """Check native bounds and the collision constraints enabled for this command."""
        poses = np.asarray(poses,float).reshape(-1,3)
        posture = np.asarray(q,float)
        postures = np.repeat(posture[None],len(poses),axis=0) if posture.ndim == 1 else posture
        if len(postures) != len(poses):raise ValueError('Postures and poses must have identical horizons')
        if start_collision_exclusion is not None and checker is None and not diagnostic_full_collision:
            checker=self._navigation_collision_checker(start_collision_exclusion,poses[0])
        if collision_arm is not None:
            checker=self._arm_checker(collision_arm,postures[0],poses[0])
        checker=self.checker if checker is None else checker
        names=checker.kinematics.joint_names
        vector = np.stack([joint_vector(names,p,b,self.base_attitude) for p,b in zip(postures,poses)])
        js = torch.as_tensor(vector,device='cuda',dtype=torch.float32)[None]
        # Reuse the native checker's FK for support/floor tests and diagnostics.
        # validate() computes the same state internally and then discards it.
        checker.setup_batch_tensors(1,len(poses))
        state=checker.get_kinematics(js)
        bounds=checker.get_bound(js)
        limits=checker.cspace_cost.config.joint_limits.position
        if native_only is None:native_only=bool(self.config.get('curobo_trust_native',False))
        tolerance=NAVIGATION_JOINT_POSITION_TOLERANCE if native_only and collision_arm is None else 0.
        raw_joint_bounds_valid=native_position_bounds_valid(js,limits)
        joint_bounds_valid=native_position_bounds_valid(js,limits,tolerance=tolerance)
        violations=torch.maximum(limits[0]-js,js-limits[1]).clamp_min(0.)
        self_cost=checker.get_self_collision(state.robot_spheres)
        world_cost=checker.get_collision_constraint(state)
        if collision_arm is not None:
            mask=self._arm_sphere_mask(checker.kinematics,collision_arm)
            world_cost=torch.where(mask,world_cost,torch.zeros_like(world_cost))
        # Preserve native geometry and raw costs. Only navigation measurement
        # acceptance uses the explicitly approved joint-position tolerance.
        valid=joint_bounds_valid.reshape(-1)
        if not collision_cost_only:
            costs=[v.sum(dim=-1,keepdim=True) for v in
                   ((self_cost,) if scene_collision_cost_only else (self_cost,world_cost))]
            valid=valid & (torch.sum(torch.cat(costs,dim=-1),dim=-1)==0.).reshape(-1)
        if native_only:
            diagnostic=({
                'diagnostic_only':True,'target_exclusion_applied':False,
                'world_collision_cost':world_cost.reshape(len(poses),-1).max(-1).values.detach().cpu().tolist(),
                'self_collision_cost':self_cost.reshape(len(poses),-1).max(-1).values.detach().cpu().tolist(),
                'joint_bound_cost':bounds.reshape(len(poses),-1).max(-1).values.detach().cpu().tolist(),
            } if diagnostic_full_collision else {})
            recovery=None
            if allow_start_contact and not collision_cost_only and not bool(valid.all()) and len(poses)>1:
                recovery=reducing_world_contact(poses,world_cost.detach().cpu().numpy(),
                    bool(joint_bounds_valid.all()&(self_cost<=0.).all()))
                if recovery['accepted']:valid[:]=True
            return dict(status='clear' if bool(valid.all()) else 'blocked',
                valid=valid.detach().cpu().tolist(),backend='curobo_v2',physically_verified=False,
                self_collision_enabled=True,world_collision_enabled=True,
                world_collision_rejection=not (collision_cost_only or scene_collision_cost_only),
                self_collision_rejection=not collision_cost_only,
                collision_authority='native_constraints',extra_harness_constraints=False,
                collision_scope='whole_robot' if collision_arm is None else collision_arm+'_arm',
                target_collision_exclusion=({'active':False,'diagnostic_bypass':True} if diagnostic_full_collision
                    else self.target_collision_exclusion.report),
                **diagnostic,
                contact_recovery=recovery,navigation_protection_radius_m=self.protection_radius,
                start_collision_exclusion=start_collision_exclusion,
                navigation_protection_surface_tolerance_m=0.,world_surface_tolerance_m=self.world.surface_tolerance,
                diagnostics=dict(joint_bound_cost_max=float(bounds.max()),joint_bounds_valid=bool(joint_bounds_valid.all()),
                    raw_joint_bounds_valid=bool(raw_joint_bounds_valid.all()),
                    joint_position_tolerance=tolerance,maximum_joint_position_violation=float(violations.max()),
                    joint_limit_authority='native_limits_with_explicit_measurement_tolerance' if tolerance else 'native_limits',
                    self_collision_cost_max=float(self_cost.max()),world_collision_cost_max=float(world_cost.max())))
        spheres = state.robot_spheres
        enabled = spheres[...,3] > 0
        # The observed floor is intentionally excluded. Bound XY and top Z;
        # wheel/body spheres may extend below z=0 in the public approximation.
        world=self.world if world is None else world
        low = torch.as_tensor(world.lower,device='cuda')
        high = low+torch.as_tensor(world.shape,device='cuda')*world.resolution
        centers,radius = spheres[...,:3],spheres[...,3,None]
        contained = ((centers[...,:2]-radius >= low[:2]) & (centers[...,:2]+radius < high[:2])).all(-1)
        contained &= centers[...,2]+radius[...,0] < high[2]
        contained = (contained | ~enabled).all(-1).reshape(-1)
        valid=valid & contained
        # Articulated plans may otherwise lean beyond the wheel support or
        # put an arm through the floor excluded from the occupancy map.
        tools=state.tool_poses
        if self._mass_indices is None:
            self._mass_indices=[tools.tool_frames.index(n) for n in self._mass_links]
        positions=tools.position[...,self._mass_indices,:]
        quaternions=tools.quaternion[...,self._mass_indices,:]
        matrices=Pose(position=positions.reshape(-1,3),quaternion=quaternions.reshape(-1,4),
            normalize_rotation=False).get_matrix().reshape(*positions.shape[:-1],4,4)
        com=((matrices[...,:3,:3]@self._local_com[...,None])[...,0]+positions)
        com=(com*self._masses[...,None]).sum(-2).reshape(-1,3)
        pose_tensor=torch.as_tensor(poses,device='cuda',dtype=torch.float32)
        delta=com[:,:2]-pose_tensor[:,:2];c,s=pose_tensor[:,2].cos(),pose_tensor[:,2].sin()
        local=torch.stack((c*delta[:,0]+s*delta[:,1],-s*delta[:,0]+c*delta[:,1]),-1)
        support_margin=((local[:,None]-self._support_points)*self._support_normals).sum(-1).min(-1).values
        if self._floor_exempt is None:
            self._floor_exempt=torch.zeros(spheres.shape[-2],device='cuda',dtype=torch.bool)
            params=self.checker.kinematics.config.kinematics_config
            for link in self.spheres['collision_spheres']:
                if link=='base_link' or link.startswith(('wheel_motor_link','steer_motor_link','navigation_protection')):
                    self._floor_exempt[params.get_sphere_index_from_link_name(link)]=True
        floor_clear=((centers[...,2]-radius[...,0]>=0.)|~enabled|self._floor_exempt).all(-1).reshape(-1)
        valid &= support_margin>=0.
        if not collision_cost_only:
            valid &= floor_clear
        recovery=None
        if allow_start_contact and not collision_cost_only and not bool(valid.all()) and len(poses)>1:
            # Explicit short retreat only: existing world penetration must
            # decrease for every sphere, without introducing any new contact.
            # Joint bounds, self collision, floor and support remain strict.
            hard=joint_bounds_valid.all()&(self_cost<=0.).all()&contained.all()&(support_margin>=0.).all()&floor_clear.all()
            recovery=reducing_world_contact(poses,world_cost.detach().cpu().numpy(),bool(hard))
            if recovery['accepted']:valid[:]=True
        diagnostics={}
        if collision_cost_only or not bool(valid.all()):
            diagnostics=dict(joint_bound_cost_max=float(bounds.max()),joint_bounds_valid=bool(joint_bounds_valid.all()),
                self_collision_cost_max=float(self_cost.max()),
                world_collision_cost_max=float(world_cost.max()),
                local_bounds_valid=contained.detach().cpu().tolist())
            diagnostics.update(support_margin_min_m=float(support_margin.min()),upper_body_floor_clear=floor_clear.detach().cpu().tolist())
        return dict(status='clear' if bool(valid.all()) else 'blocked',
            valid=valid.detach().cpu().tolist(),physically_verified=False,
            backend='curobo_v2',self_collision_enabled=True,world_collision_enabled=True,
            world_collision_rejection=not (collision_cost_only or scene_collision_cost_only),
            self_collision_rejection=not collision_cost_only,
            collision_padding_m=0.,navigation_protection_radius_m=self.protection_radius,
            world_surface_tolerance_m=world.surface_tolerance,
            navigation_protection_surface_tolerance_m=0.,
            world_revision=world.revision,samples=len(poses),
            reason=None if bool(valid.all()) else (
                'cuRobo joint, support or local-map-boundary constraint' if collision_cost_only
                else 'cuRobo joint, self, world or local-map-boundary constraint'),
            diagnostics=diagnostics,contact_recovery=recovery,target_collision_exclusion=self.target_collision_exclusion.report)

    def recovery_step(self,request):
        q=np.asarray(request['proprio'],float);pose=np.asarray(request['pose'],float)
        target_q=navigation_posture(q,request.get('torso_target'),request.get('arms_target'))
        def check_retreat(velocity,duration):
            path=rollout_twist(pose,velocity,duration,translation_step=.005,angular_step=.02)
            count=max(len(path),2,1+int(np.ceil(np.max(abs(target_q-q))/.01)))
            times=np.linspace(0.,duration,count)
            path=np.asarray([pose if t==0. else rollout_twist(pose,velocity,t)[-1] for t in times])
            postures=q[None]+np.minimum(times/self.control_dt,1.)[:,None]*(target_q-q)[None]
            return path,self.check(postures,path,allow_start_contact=True,
                start_collision_exclusion=request.get('start_collision_exclusion'))
        current=self.check(q,[pose],start_collision_exclusion=request.get('start_collision_exclusion'),
            scene_collision_cost_only=bool(request.get('scene_collision_cost_only',False)))
        if current['status']=='clear':return dict(status='clear',velocity=[0.,0.,0.],traversability=current)
        if not world_contact_only(current):
            return dict(status='blocked',velocity=[0.,0.,0.],traversability=current,
                reason='A base retreat cannot correct an active non-world constraint')
        candidates=[];speed=.08
        target=np.asarray(request.get('goal_pose',pose),float)
        for angle in np.arange(16)*2*math.pi/16:
            velocity=np.array([speed*math.cos(angle),speed*math.sin(angle),0.])
            poses,checked=check_retreat(velocity,.5)
            if checked['status']!='clear':continue
            recovery=checked['contact_recovery']
            improvement=recovery['initial_world_cost']-recovery['final_world_cost']
            score=improvement-.001*np.linalg.norm(poses[-1,:2]-target[:2])
            candidates.append((score,velocity,checked))
        if not candidates:
            return dict(status='blocked',velocity=[0.,0.,0.],traversability=current,
                reason='No short motion reduces existing contact without new or deeper collision')
        _,velocity,checked=max(candidates,key=lambda item:item[0])
        # Check the command's actual 6Hz hold as well as the longer retreat.
        execution,checked=check_retreat(velocity,self.control_dt)
        return dict(status='moving' if checked['status']=='clear' else 'blocked',
            velocity=velocity.tolist() if checked['status']=='clear' else [0.,0.,0.],
            mode='contact_retreat',traversability=checked,trajectory=execution.tolist(),
            goal_retained=True,mpc_update_hz=self._mpc_schedule.update_hz)

    def _navigation_diagnostic(self,request,q,pose,execution,velocity,postures,poses,checked,retry):
        if not self.config.get('curobo_navigation_diagnostics',False):return None
        directory=self.directory/'navigation_diagnostics';directory.mkdir(exist_ok=True)
        path=directory/(str(time.time_ns())+'.npz')
        arrays={key:np.asarray(value) for key,value in execution.items() if isinstance(value,np.ndarray)}
        metadata=dict(request=request,checked=checked,retry=retry,world=self.world.report,
            execution={key:value for key,value in execution.items() if key not in arrays})
        np.savez_compressed(path,occupied_keys=self.world.keys.detach().cpu().numpy(),
            proprio=q,pose=pose,velocity=velocity,postures=postures,poses=poses,
            metadata=json.dumps(metadata,default=lambda value:value.tolist() if isinstance(value,np.ndarray) else str(value)),
            **{'execution_'+key:value for key,value in arrays.items()})
        return str(path)

    def base_step(self, request, *, _sweep_retry=False, _native_retry=False):
        began = time.perf_counter()
        q, pose = np.asarray(request['proprio'],float), np.asarray(request['pose'],float)
        planning_q=navigation_posture(q,request.get('torso_target'),request.get('arms_target'))
        whole_body=request.get('body_target') is not None
        cost_only=bool(request.get('collision_cost_only',False))
        scene_cost_only=bool(request.get('scene_collision_cost_only',False))
        # Select/cache the proper DOFs before deciding whether a prior MPC
        # solution is reusable. A base-only seed cannot drive a body command.
        self._select_mpc(whole_body,collision_cost_only=cost_only,scene_collision_cost_only=scene_cost_only)
        measured_pose=pose.copy()
        unwrapped=(pose[2] if self._mpc_yaw is None else self._mpc_yaw+wrap_angle(pose[2]-self._mpc_yaw))
        self._mpc_yaw=unwrapped;pose=pose.copy();pose[2]=unwrapped
        target = np.asarray(request['target_pose'],float).copy()
        target[2] = pose[2]+wrap_angle(target[2]-pose[2])
        requested_target=target.copy()
        trust_native=bool(self.config.get('curobo_trust_native',False))
        route_seed=None
        if trust_native:
            usable=min(float(self.config.get('curobo_mpc_goal_lookahead_seconds',1.5)),
                self.navigation_dt*max(1,self._mpc_mode[2]-4))
            target=local_mpc_goal(pose,target,linear_speed=float(request.get('max_speed',self.maximum_linear_speed)),
                angular_speed=self.maximum_yaw_rate,lookahead_seconds=usable)
            if request.get('route_poses') is not None:
                route_seed=local_mpc_route(pose,request['route_poses'],
                    linear_speed=float(request.get('max_speed',self.maximum_linear_speed)),
                    angular_speed=self.maximum_yaw_rate,lookahead_seconds=usable,
                    num_control_points=self._mpc_mode[2],sample_dt=request.get('route_sample_dt'))
                # XY and yaw must describe the same native SE(2) prefix.
                # Combining its XY with a held-heading preference can ask
                # for a different pose: at a turning stage the optimizer
                # can then return a feasible stationary solution forever.
                target=route_seed[-1].copy()
        clock=request.get('simulation_time')
        clock=None if clock is None else float(clock)
        command=request.get('command_id')
        age=self._mpc_schedule.age(clock)
        reset=(self._mpc_needs_reset or self._mpc_last_pose is None
            or np.linalg.norm(pose[:2]-self._mpc_last_pose[:2])>.15
            or abs(wrap_angle(pose[2]-self._mpc_last_pose[2]))>.3)
        refresh=refresh_reason(self._mpc_execution,age,target,control_dt=self.control_dt,
            max_reuse_seconds=self.mpc_max_reuse_seconds,body_target=request.get('body_target'))
        if (trust_native and self._mpc_execution is not None
                and self._mpc_execution.get('world_revision')!=self.world.revision):
            # A native acceptance belongs to the world it was solved in.
            # Refresh on new geometry, retaining measured velocity/warm seed.
            refresh='native_world_changed'
        if _sweep_retry:refresh='cached_sweep_rejected'
        optimize=(reset or refresh is not None or self._mpc_schedule.due(clock,command))
        optimize_seconds=0.
        if optimize:
            mpc=self._get_mpc(planning_q,pose,whole_body=whole_body,collision_cost_only=cost_only,
                scene_collision_cost_only=scene_cost_only)
            from mobilerua.planning.navigation.common.forward_motion_preference import forward_motion_scale, native_direction_scale
            from mobilerua.planning.b1k.curobo_navigation_cost import configure_forward
            distance=request.get('forward_motion_distance_m',float(np.linalg.norm(requested_target[:2]-pose[:2])))
            direction_scale=1. if route_seed is None else native_direction_scale(route_seed)
            configure_forward(mpc,direction_scale*forward_motion_scale(distance,arrival_distance=.05,full_distance=.5))
            self.navigation_start_exclusion.apply(mpc.scene_collision_checker,
                request.get('start_collision_exclusion') or dict(active=False),pose)
            current=self._state(mpc.joint_names,q,pose)
            goal=GoalToolPose.from_poses({'base_link':self.navigation_base_goal(pose,target)},
                ordered_tool_frames=['base_link'],num_goalset=1)
            if whole_body:goal=self.navigation_goal(planning_q,pose,target)
            # reset_robot/update_seed_trajectory immediately evaluate the
            # seed and cache its cost/gradient. Publish this problem's state
            # and goal first; an old zero-cost goal otherwise wins the new
            # solve's best-action tracker and produces a stationary command.
            mpc.update_current_state(current)
            mpc.update_goal_tool_poses(goal,run_ik=False)
            if whole_body:
                desired=with_body(q,request['body_target'])
                desired[57:61]=planning_q[57:61]
                if self.held:
                    for item in self.held:
                        sl=slice(3,11) if item['arm']=='left' else slice(30,38)
                        desired[sl]=q[sl]
                goal_state=self._state(mpc.joint_names,desired,target)
                goal_state.velocity.zero_()
                mpc.update_goal_state(goal_state)
                mpc.enable_joint_position_tracking()
            else:
                goal_state=self._state(mpc.joint_names,q,target)
                goal_state.velocity.zero_()
            # Native warm-start advances one knot per solve. At 1Hz, six
            # feedback periods have elapsed: advance the remaining knots via
            # the public seed API, retaining the original prediction spacing.
            elapsed_knots=max(1,int(round(age/self.navigation_dt)))
            if self._mpc_schedule.command!=command or elapsed_knots>=mpc.action_horizon:
                reset=True
            if reset:
                mpc.reset_robot(current)
                # Seed the native solver toward its new local trajectory
                # target. The default stationary seed can remain nearly still
                # for short goals, despite spending 80 cold-start iterations.
                mpc.update_seed_trajectory_from_goal_state(goal_state)
                if route_seed is not None:
                    # Preserve any auxiliary native goal seed. Only the three
                    # base columns come from the global route, in joint-name
                    # order. Native LBFGS requires contiguous action storage.
                    seed=mpc.trajectory_execution_manager.get_action_buffer().clone().contiguous()
                    base_indices=[mpc.joint_names.index(n) for n in BASE_JOINTS]
                    seed[:,:,base_indices]=torch.as_tensor(route_seed,
                        device=seed.device,dtype=seed.dtype)[None]
                    mpc.update_seed_trajectory(seed)
            elif self._mpc_execution is not None:
                buffer=mpc.trajectory_execution_manager.get_action_buffer()
                extra=elapsed_knots-1
                advance=lambda count:torch.cat((buffer[:,count:],
                    buffer[:,-1:].expand(-1,count,-1)),dim=1)
                mpc.trajectory_execution_manager.update_action_buffer(advance(extra))
                # The solve will shift the manager once more. Evaluate the
                # matching fully advanced seed with the fresh goal/state;
                # a cached evaluation of the pre-shift seed is one knot late.
                mpc.optimizer.reinitialize(advance(elapsed_knots))
            self._mpc_needs_reset=False
            started=time.perf_counter()
            result,iteration_budget=optimize_mpc_sequence(mpc,current,feasibility_retry=_native_retry)
            optimize_seconds=time.perf_counter()-started
            if result.action_sequence is None:
                self._mpc_execution=None;self._mpc_needs_reset=True
                return dict(status='blocked',velocity=[0.,0.,0.],reason='cuRobo MPC returned no executable action',
                    compute_seconds=time.perf_counter()-began,optimization_seconds=optimize_seconds)
            if trust_native and (result.success is None or not bool(result.success.all())):
                # A rejected sequence is not a warm start. Otherwise the next
                # solve reuses the failed buffer against a stopped robot and
                # can violate derivative bounds on every subsequent retry.
                self._mpc_execution=None;self._mpc_needs_reset=True
                costs=mpc.trajectory_execution_manager.get_current_metrics().costs_and_constraints.constraints
                cost_max={name:float(value.max()) for name,value in zip(costs.names,costs.values)}
                if not _native_retry and not _sweep_retry:
                    # Retry once inside the paused query, from the unchanged
                    # measured state. Release motion only on native success;
                    # a second failure retains the normal immediate stop.
                    retry=self.base_step(request,_native_retry=True)
                    retry['native_feasibility_retry']=dict(initial_costs=cost_max,
                        initial_iteration_budget=iteration_budget,
                        retry_iteration_budget=retry.get('optimization_iteration_budget'),
                        recovered=retry['status']=='moving',measured_state_preserved=True)
                    retry['compute_seconds']=time.perf_counter()-began
                    return retry
                return dict(status='blocked',velocity=[0.,0.,0.],reason='Native MPC constraints were not feasible',
                    compute_seconds=time.perf_counter()-began,optimization_seconds=optimize_seconds,
                    native_constraint_cost_max=cost_max,
                    optimization_iteration_budget=iteration_budget,
                    native_route_seed=None if route_seed is None else route_seed.tolist(),
                    requested_target_pose=requested_target.tolist(),mpc_target_pose=target.tolist(),
                    pose=measured_pose.tolist(),measured_velocity=q[:3].tolist(),
                    acceptance_authority='native_solver',extra_harness_trajectory_checks=False)
            execution=result.robot_state_sequence.joint_state
            names=execution.joint_names or mpc.joint_names
            if len(names)!=execution.position.shape[-1]:
                raise ValueError('cuRobo MPC command DOFs do not match its joint names')
            indices=[names.index(n) for n in BASE_JOINTS]
            self._mpc_execution=dict(
                position=execution.position[0][:,indices].detach().cpu().numpy(),
                velocity=execution.velocity[0][:,indices].detach().cpu().numpy(),
                dt=float(execution.dt.reshape(-1)[0]),names=list(names),target=target.copy(),
                world_revision=self.world.revision,
                iteration_budget=iteration_budget,
                route_seed=None if route_seed is None or not reset else route_seed.tolist(),
                preview_index=3*mpc.config.interpolation_steps)
            if whole_body:
                body=np.broadcast_to(body_vector(planning_q),(execution.position.shape[-2],20)).copy()
                for i,name in enumerate(BODY_JOINTS):
                    if name in names:body[:,i]=execution.position[0,:,names.index(name)].detach().cpu().numpy()
                self._mpc_execution['body_position']=body
                self._mpc_execution['body_goal']=np.asarray(request['body_target'],float).copy()
            self._mpc_schedule.solved(clock,command)
            age=0.
        self._mpc_last_pose=pose.copy()
        # The first spline window mostly enforces the measured zero initial
        # velocity. Its tiny derivative cannot overcome the simulated base's
        # low-speed response. Preview the native velocity by two knot periods
        # and independently check the exact constant twist that will execute.
        execution=self._mpc_execution
        interpolation_steps=self.mpc.config.interpolation_steps
        command_index=min(3*interpolation_steps+age/execution['dt'],
            len(execution['position'])-1)
        lo=int(command_index);hi=min(lo+1,len(execution['position'])-1);fraction=command_index-lo
        next_pose=(1-fraction)*execution['position'][lo]+fraction*execution['position'][hi]
        native_velocity=(1-fraction)*execution['velocity'][lo]+fraction*execution['velocity'][hi]
        c,s=math.cos(pose[2]),math.sin(pose[2])
        # The simulator consumes velocity targets. Use cuRobo's physical
        # derivatives rather than differencing a spline command's position.
        # Close the tracking loop on the SAME native trajectory sample. Pure
        # feed-forward integrates small errors over a 2s reuse window and may
        # stop just outside the arrival tolerance until the next solve.
        correction=next_pose-pose
        correction[2]=wrap_angle(correction[2])
        magnitude=np.linalg.norm(correction[:2])
        if magnitude>.08:correction[:2]*=.08/magnitude
        correction[2]=np.clip(correction[2],-.15,.15)
        tracked_velocity=native_velocity+correction
        velocity = np.r_[np.array([[c,s],[-s,c]])@tracked_velocity[:2],tracked_velocity[2]]
        limit = float(request.get('max_speed',self.maximum_linear_speed))*(1.-BASE_COMMAND_MARGIN)
        speed = np.linalg.norm(velocity[:2])
        if speed > limit:velocity[:2] *= limit/speed
        angular_limit=self.maximum_yaw_rate*(1.-BASE_COMMAND_MARGIN)
        velocity[2] = np.clip(velocity[2],-angular_limit,angular_limit)
        requested_velocity=velocity.copy()
        velocity=bounded_velocity(velocity,q[:3],self.control_dt,
            maximum_linear_speed=self.maximum_linear_speed*(1.-BASE_COMMAND_MARGIN),maximum_yaw_rate=angular_limit,
            linear_acceleration=float(self.config.get('curobo_base_acceleration_m_s2',.35)),
            angular_acceleration=float(self.config.get('curobo_base_acceleration_rad_s2',.8)))
        # This is the exact native body twist held by the existing executor.
        # Independently recheck it with the full, measured robot model.
        hold = float(request.get('hold_seconds',self.hold_seconds))
        poses = rollout_twist(pose,velocity,hold,translation_step=.01,angular_step=.02)
        times=np.linspace(0.,hold,len(poses))
        body_target=None
        measured=q
        if whole_body:
            bodies=execution['body_position']
            body_target=(1-fraction)*bodies[lo]+fraction*bodies[hi]
            current_body=body_vector(q)
            if not trust_native:
                rates=np.r_[np.full(4,.3),np.full(16,.6)]
                body_target=current_body+np.clip(body_target-current_body,-rates*self.control_dt,rates*self.control_dt)
            body_target[:4]=planning_q[57:61]
            if request.get('arms_target') is not None:
                body_target[4:]=np.r_[planning_q[3:11],planning_q[30:38]]
            # Sample the exact coupled twist and joint interpolation sent by
            # this RPC, including t=0. The final controller checks it again
            # after its own bounds/rate limits.
            count=max(len(poses),1+int(np.ceil(np.max(abs(body_target-current_body))/.01)))
            times=np.linspace(0.,hold,count)
            poses=np.asarray([pose if t==0. else rollout_twist(pose,velocity,t)[-1] for t in times])
            measured=with_body(q,current_body[None]+np.minimum(times/self.control_dt,1.)[:,None]*(body_target-current_body)[None])
        elif request.get('torso_target') is not None or request.get('arms_target') is not None:
            times=np.linspace(0.,hold,max(len(poses),2,
                1+int(np.ceil(np.max(abs(body_vector(planning_q)-body_vector(q)))/.01))))
            poses=np.asarray([pose if t==0. else rollout_twist(pose,velocity,t)[-1] for t in times])
            measured=q[None]+np.minimum(times/self.control_dt,1.)[:,None]*(planning_q-q)[None]
        from mobilerua.planning.b1k.common.curobo_acceptance import collision_policy
        checked = (dict(status='clear',valid=[True]*len(poses),backend='curobo_v2',
            acceptance_authority='native_solver',extra_harness_constraints=False,
            self_collision_enabled=not cost_only,world_collision_enabled=not cost_only,
            collision_policy=collision_policy(cost_only,scene_cost_only=scene_cost_only),physically_verified=False)
            if trust_native or cost_only else self.check(measured,poses,scene_collision_cost_only=scene_cost_only))
        diagnostic=None
        projection=None
        if checked['status']!='clear':
            diagnostic=self._navigation_diagnostic(request,q,pose,execution,velocity,measured,poses,checked,_sweep_retry)
            if not optimize and not _sweep_retry and checked.get('valid',[False])[0]:
                # Rejecting a reused short command is not proof that the
                # global route is unusable. Re-solve once from measured qdot
                # in the current world, and check the new exact sweep before
                # allowing it to reach the executor. Keep the warm seed.
                retry=self.base_step(request,_sweep_retry=True)
                retry['local_sweep_retry']=dict(initial_check=checked,
                    initial_solution_age_seconds=age,initial_diagnostic=diagnostic,
                    recovered=retry['status']=='moving')
                retry['compute_seconds']=time.perf_counter()-began
                return retry
            if checked.get('valid',[False])[0]:
                # Preview plus independent speed/joint limits can make an
                # otherwise useful MPC body fold too slow for the base twist.
                # Coordinate the actual hold: keep the native body target and
                # try bounded base decelerations, checking every exact sweep.
                # This changes commands, never collision costs or thresholds.
                rejected=checked;original=velocity.copy();attempts=[];seen=[]
                body_moves=(body_target is not None and np.max(abs(body_target-body_vector(q)))>.002)
                choices=[(scale,bounded_velocity(original*scale,q[:3],self.control_dt,
                    maximum_linear_speed=self.maximum_linear_speed*(1.-BASE_COMMAND_MARGIN),maximum_yaw_rate=angular_limit,
                    linear_acceleration=float(self.config.get('curobo_base_acceleration_m_s2',.35)),
                    angular_acceleration=float(self.config.get('curobo_base_acceleration_rad_s2',.8))))
                    for scale in (.75,.5,.25,0.)]
                # A safety stop may hold the chassis while a checked arm fold
                # creates clearance; a motionless hold must escalate normally.
                if body_moves:choices.append((0.,np.zeros(3)))
                for scale,candidate in choices:
                    if any(np.allclose(candidate,v,atol=1e-9,rtol=0.) for v in seen):continue
                    seen.append(candidate)
                    if np.linalg.norm(candidate[:2])<.005 and abs(candidate[2])<.02 and not body_moves:continue
                    candidate_poses=np.asarray([pose if t==0. else rollout_twist(pose,candidate,t)[-1] for t in times])
                    candidate_check=self.check(measured,candidate_poses)
                    attempts.append(dict(scale=scale,velocity=candidate.tolist(),status=candidate_check['status']))
                    if candidate_check['status']=='clear':
                        projection=dict(original_velocity=original.tolist(),selected_scale=scale,
                            original_check=rejected,attempts=attempts,
                            body_target_preserved=body_target is not None)
                        velocity=candidate;poses=candidate_poses;checked=candidate_check
                        break
        if checked['status'] != 'clear':
            velocity[:] = 0.;self._mpc_execution=None;self._mpc_needs_reset=True
            body_target=None
        reply=dict(status='moving' if checked['status']=='clear' else 'blocked',velocity=velocity.tolist(),
            trajectory=poses.tolist(),traversability=checked,world=self.world.report,
            rejected_sweep_diagnostic=diagnostic,
            command_projection=projection,
            pose=measured_pose.tolist(),target_pose=requested_target.tolist(),
            torso_target=planning_q[57:61].tolist(),
            arms_target=np.r_[planning_q[3:11],planning_q[30:38]].tolist(),
            native_next_pose=next_pose.tolist(),native_joint_names=execution['names'],
            native_velocity=native_velocity.tolist(),native_command_index=command_index,
            trajectory_tracking_correction=correction.tolist(),
            warm_start_reset=bool(reset),optimization_performed=bool(optimize),
            optimization_reason=('state_reset' if reset else refresh or 'nominal_schedule') if optimize else None,
            optimization_seconds=optimize_seconds,mpc_update_hz=self._mpc_schedule.update_hz,
            optimization_iteration_budget=execution['iteration_budget'],
            native_route_seed=execution['route_seed'],
            mpc_max_reuse_seconds=self.mpc_max_reuse_seconds,
            requested_velocity=requested_velocity.tolist(),measured_velocity=q[:3].tolist(),
            maximum_linear_speed_m_s=self.maximum_linear_speed,maximum_yaw_rate_rad_s=self.maximum_yaw_rate,
            command_velocity_margin_relative=BASE_COMMAND_MARGIN,
            mpc_horizon_knots=self.mpc.action_horizon,
            mpc_solution_age_seconds=age,mpc_target_pose=execution['target'].tolist(),
            compute_seconds=time.perf_counter()-began,backend='curobo_v2_mpc')
        from mobilerua.planning.b1k.curobo_navigation_cost import forward_report
        reply['forward_motion_preference']=forward_report(self.mpc)
        if not whole_body and request.get('arms_target') is not None:
            reply['body_target']=body_vector(planning_q).tolist() if reply['status']=='moving' else None
        if whole_body:
            reply.update(planning_mode='whole_body',body_target=None if body_target is None else body_target.tolist(),
                held_pose_constraint='fixed_relative_to_chassis' if self.held else None)
        if request.get('include_native_trajectory'):
            reply['native_trajectory']=dict(position=execution['position'].tolist(),
                velocity=execution['velocity'].tolist(),dt=execution['dt'])
        return reply

    @planning_request
    def arm_waypoint_plan(self, request):
        from mobilerua.planning.b1k.curobo_waypoints import plan_arm_waypoints
        return plan_arm_waypoints(self,request)

    @planning_request
    def arm_plan(self, request):
        from mobilerua.planning.b1k.curobo_manipulation import native_arm_plan
        if not request.get('native_accept',False) and 'whole_body' not in request:
            request=dict(request,whole_body=False)
        return native_arm_plan(self,request)

    def handle(self, request):
        operation = request['operation']
        if operation=='warmup_models':
            q=np.zeros(65);q[26:28]=q[53:55]=.05
            scene_cost_only=bool(self.config.get('navigation_physical_contact_stop',False))
            self._get_mpc(q,np.zeros(3),scene_collision_cost_only=scene_cost_only)
            if self.config.get('navigation_planner_backend')=='curobo_motion_planner':
                self.handle(dict(operation='base_plan',proprio=q,pose=np.zeros(3),goal_pose=[.2,0.,0.],
                    scene_collision_cost_only=scene_cost_only))
            self._mpc_needs_reset=True
            return dict(status='ready',mpc_cached=True,**self.report)
        if operation=='reset_session':
            if self.mapper is not None:
                self.mapper.reset()
                self.mapper.epoch.session_reset()
            self._mpc_yaw=None;self._mpc_needs_reset=True
            self._mpc_execution=None;self._mpc_schedule.reset()
            self._locked_keys.clear()
            result=self.update(dict(held_objects=[],occupied_keys=np.empty((0,3),np.int64),
                map_revision=['session',request.get('session_id'),time.time_ns()],pose=[0.,0.,0.]))
            return dict(result,models_retained=True,mpc_cached=self.mpc is not None,
                arm_planners_cached=list(self.planners))
        if operation in ('mapper_apply','mapper_begin_epoch'):
            if self.mapper is None:
                from mobilerua.perception.mapping.curobo_mapper import CuRoboMapper
                self.mapper=CuRoboMapper(self.config)
            result=(self.mapper.begin_epoch(request) if operation=='mapper_begin_epoch'
                    else self.mapper.apply(request))
            return dict(result,**self.mapper.epoch.metadata(),snapshot=self.mapper.snapshot())
        if operation == 'update_world':return self.update(request)
        if operation == 'navigation_start':return self.navigation_start(request)
        if operation == 'release_route_planners':return self.release_route_planners()
        if operation == 'check':return self.check(request['proprio'],request['poses'],
            allow_start_contact=bool(request.get('allow_start_contact',False)),
            scene_collision_cost_only=bool(request.get('scene_collision_cost_only',False)),
            collision_cost_only=bool(request.get('collision_cost_only',False)),
            start_collision_exclusion=request.get('start_collision_exclusion'))
        if operation == 'check_full':return self.check(request['proprio'],request['poses'],
            native_only=True,diagnostic_full_collision=True,collision_arm=request.get('collision_arm'))
        if operation == 'recovery_step':return self.recovery_step(request)
        if operation == 'set_mpc_frequency':
            self._mpc_schedule=MPCSchedule(request['update_hz'])
            self.config['curobo_mpc_update_hz']=self._mpc_schedule.update_hz
            self._mpc_needs_reset=True
            return dict(status='ready',mpc_update_hz=self._mpc_schedule.update_hz)
        if operation == 'diagnostic_snapshot':
            return dict(occupied_keys=self.world.keys.detach().cpu().numpy(),held_objects=self.held,
                world_revision=self.world.revision,mpc_update_hz=self._mpc_schedule.update_hz)
        if operation == 'base_step':return self.base_step(request)
        if operation == 'arm_chunk_step':
            from mobilerua.planning.b1k.curobo_action_chunk import arm_chunk_step
            return arm_chunk_step(self,request)
        if operation == 'arm_waypoint_plan':return self.arm_waypoint_plan(request)
        if operation == 'base_plan':
            if request.get('scene_collision_cost_only') and not request.get('collision_cost_only'):
                from mobilerua.planning.navigation.curobo_base_planner import BaseMotionPlanner
                if getattr(self,'_contact_base_planner',None) is None:
                    self._contact_base_planner=BaseMotionPlanner(self,scene_collision_cost_only=True)
                return self._contact_base_planner.plan(request)
            if request.get('collision_cost_only'):
                from mobilerua.planning.navigation.curobo_base_planner import BaseMotionPlanner
                if getattr(self,'_review_base_planner',None) is None:
                    self._review_base_planner=BaseMotionPlanner(self,collision_cost_only=True)
                return self._review_base_planner.plan(request)
            if self.base_planner is None:
                from mobilerua.planning.navigation.curobo_base_planner import BaseMotionPlanner
                self.base_planner=BaseMotionPlanner(self)
            return self.base_planner.plan(request)
        if operation == 'body_plan':
            if request.get('scene_collision_cost_only') and not request.get('collision_cost_only'):
                from mobilerua.planning.navigation.curobo_base_planner import BaseMotionPlanner
                if getattr(self,'_contact_body_planner',None) is None:
                    self._contact_body_planner=BaseMotionPlanner(self,whole_body=True,scene_collision_cost_only=True)
                return self._contact_body_planner.plan(request)
            if request.get('collision_cost_only'):
                from mobilerua.planning.navigation.curobo_base_planner import BaseMotionPlanner
                if getattr(self,'_review_body_planner',None) is None:
                    self._review_body_planner=BaseMotionPlanner(self,whole_body=True,collision_cost_only=True)
                return self._review_body_planner.plan(request)
            if self.body_planner is None:
                from mobilerua.planning.navigation.curobo_base_planner import BaseMotionPlanner
                self.body_planner=BaseMotionPlanner(self,whole_body=True)
            return self.body_planner.plan(request)
        if operation == 'arm_plan':return self.arm_plan(request)
        if operation == 'model_parity':
            q,pose=np.asarray(request['proprio'],float),np.asarray(request['pose'],float)
            mpc=self._get_mpc(q,pose)
            full=self.checker.kinematics.compute_kinematics(self._state(self.checker.kinematics.joint_names,q,pose))
            locked=mpc.compute_kinematics(self._state(mpc.joint_names,q,pose))
            a=self.checker.kinematics.config.kinematics_config
            b=mpc.kinematics.config.kinematics_config
            errors=[]
            for name in self.spheres['collision_spheres']:
                ia,ib=a.get_sphere_index_from_link_name(name),b.get_sphere_index_from_link_name(name)
                errors.append((full.robot_spheres[:,:,ia]-locked.robot_spheres[:,:,ib]).abs().max())
            return dict(maximum_sphere_error=float(torch.stack(errors).max()),backend='curobo_cuda_fk_locked_transforms')
        if operation == 'fk':
            q = self._state(self.checker.kinematics.joint_names,request['proprio'],request['pose'])
            state = self.checker.kinematics.compute_kinematics(q)
            return {name:dict(position=pose.position.detach().cpu().numpy().tolist(),
                quaternion_wxyz=pose.quaternion.detach().cpu().numpy().tolist())
                for name,pose in state.tool_poses.to_dict().items()}
        raise ValueError('Unsupported cuRobo operation: '+str(operation))
