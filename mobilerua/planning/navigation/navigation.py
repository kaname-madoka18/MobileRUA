"""Visual localization, metric 3-D mapping, footprint A*, and swept-volume checks."""
from __future__ import annotations
from mobilerua.robots.r1_pro.base_frame import map_from_base, planar_pose
import json, math, time, hashlib
from collections import deque
from mobilerua.perception.mapping.navigation_async import SingleFlightMapping, freeze_observation
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from mobilerua.perception.mapping.common.spatial import OccupancyMap, MapConfig
from mobilerua.perception.mapping.common.voxel_map import VoxelMap
from mobilerua.planning.navigation.clearance import TraversabilityChecker
from mobilerua.runtime.b1k.support.common import save, append
from mobilerua.transport.b1k.perception_transport import PerceptionFileClient
from mobilerua.perception.b1k.common.self_masking import expand_self_mask, expand_visible_self_mask, write_grounding_image
from mobilerua.perception.b1k.gripper_exclusion import gripper_centers_base
from mobilerua.perception.b1k.common.gripper_exclusion import gripper_depth_mask, GRIPPER_EXCLUSION_RADIUS_M
from mobilerua.runtime.b1k.timing import validate_clocks
from mobilerua.planning.navigation.navigation_reference import footprint_center
from mobilerua.planning.navigation.common.navigation_reference import navigation_pose, shift_pose, base_velocity, navigation_path_to_base, matrix

from mobilerua.config.b1k.paths import ROOT

class Scene:
    def __init__(self): self.objects={}
    def observe(self,label,point,step,**evidence):
        self.objects[label]={'id':label,'point':np.asarray(point).tolist(),'step':int(step),'currently_confirmed':True,**evidence}
    def query(self,label): return self.objects.get(label)
    def json(self): return {'source':'VGGT 3D observed geometry','objects':self.objects}

class Navigator:
    def __init__(self,kin,directory):
        self.kin,self.directory=kin,Path(directory)
        cfg=json.loads((self.directory/'run_config.json').read_text())
        if cfg.get('primitive_agent'):cfg.setdefault('curobo_trust_native',cfg.get('motion_backend')=='curobo')
        self.motion_backend=cfg.get('motion_backend','legacy')
        if self.motion_backend not in ('legacy','curobo'):
            raise ValueError('Unsupported motion backend')
        if cfg.get('navigation_body_fixed_radius_m',.40)==0. and self.motion_backend!='curobo':
            raise ValueError('Zero legacy inflation requires the cuRobo collision authority')
        self.record_step_logs=bool(cfg.get('record_step_logs',True))
        from mobilerua.perception.localization.b1k.torso_slam_gate import TorsoSLAMGate
        self.torso_slam_gate=(TorsoSLAMGate(kin) if cfg.get('torso_slam_gate_enabled',cfg.get('primitive_agent',False)) else None)
        self.record_map_snapshots=bool(cfg.get('record_map_snapshots',not cfg.get('human_in_loop',False)))
        self.record_self_mask_archives=bool(cfg.get('record_self_mask_archives',not cfg.get('human_in_loop',False)))
        self.capture_period_steps = validate_clocks(cfg)['vggt']
        self.geometry_source=cfg.get('navigation_geometry_source','vggt')
        self.localization_backend=cfg.get('localization_backend','vggt')
        if self.localization_backend not in ('vggt','orbslam3_rgbd'):
            raise ValueError('Unsupported localization backend')
        if self.localization_backend=='orbslam3_rgbd' and self.geometry_source!='gt_depth':
            raise ValueError('ORB-SLAM3 RGB-D requires paired sensor depth and camera intrinsics')
        self.local_head_geometry_source=cfg.get('local_head_geometry_source','vggt')
        if self.geometry_source not in ('vggt','gt_depth'):raise ValueError('Unsupported navigation geometry source')
        if self.geometry_source=='gt_depth' and not cfg.get('navigation_async',False):
            raise ValueError('Sensor depth mapping requires the capture-frozen async path')
        self.clearance_enabled=bool(cfg.get('three_dimensional_clearance_enabled',True))
        self.navigation_unknown_policy=cfg.get('navigation_unknown_policy','strict')
        if self.navigation_unknown_policy not in ('strict','known_occupied_only'):
            raise ValueError('Unsupported navigation_unknown_policy')
        self.ignore_unknown=self.navigation_unknown_policy=='known_occupied_only'
        self.navigation_self_filter=cfg.get('navigation_self_filter','endpoint_only')
        self.navigation_self_mask_dilation_pixels=cfg.get('navigation_self_mask_dilation_pixels',0)
        self.gripper_exclusion_radius_m=cfg.get('navigation_gripper_exclusion_radius_m',GRIPPER_EXCLUSION_RADIUS_M)
        if (isinstance(self.gripper_exclusion_radius_m,bool) or not np.isfinite(self.gripper_exclusion_radius_m)
                or self.gripper_exclusion_radius_m<=0):
            raise ValueError('Gripper exclusion radius must be finite and positive')
        self.gripper_exclusion_device=None
        if cfg.get('voxel_fusion_backend') in ('torch','curobo') and cfg.get('self_mask_gpu_physical_index') is not None:
            from mobilerua.perception.mapping.common.torch_voxel_map import cuda_device_for_physical
            self.gripper_exclusion_device=cuda_device_for_physical(cfg['self_mask_gpu_physical_index'])
        self.grounding_self_mask_white=bool(cfg.get('grounding_self_mask_white',False))
        if self.grounding_self_mask_white and self.navigation_self_filter!='visual_raycast':
            raise ValueError('Grounding whitening requires capture visual raycast masks')
        expand_self_mask(np.zeros((1,1),bool),self.navigation_self_mask_dilation_pixels)
        if self.navigation_self_filter not in ('endpoint_only','visual_raycast'):
            raise ValueError('Unsupported navigation_self_filter')
        self.self_masker=None;self.capture_self_mask=None;self.capture_self_mask_metadata=None
        if self.navigation_self_filter=='visual_raycast':
            from mobilerua.perception.b1k.self_visibility import PublicRobotSelfMask
            self.self_masker=PublicRobotSelfMask(kin,
                backend=cfg.get('navigation_self_mask_backend','numba'),
                gpu_index=cfg.get('self_mask_gpu_physical_index'))
        self.navigation_reference=cfg.get('navigation_reference',
            'base_footprint_center' if cfg.get('navigation_projection_mode')=='height_circles' else 'base_link')
        if self.navigation_reference not in ('base_link','base_footprint_center'):
            raise ValueError('Unsupported navigation reference')
        self.reference_offset_xy=np.zeros(2)
        if self.navigation_reference=='base_footprint_center':
            if self.self_masker is None:raise ValueError('Navigation centre requires public robot visual geometry')
            self.reference_offset_xy=footprint_center(kin,self.self_masker._geometry)
        self.navigation_tracker=cfg.get('navigation_tracker','legacy')
        if self.navigation_tracker not in ('legacy','stable_holonomic'):
            raise ValueError('Unsupported navigation_tracker')
        from mobilerua.planning.navigation.path_tracking import StablePathTracker
        self.simulation_hz=float(cfg.get('simulation_hz',30.))
        control_dt=1./cfg.get('controller_update_hz',30.)
        hold_seconds=(max(control_dt,cfg.get('controller_max_action_age_steps',30)/self.simulation_hz)
                      if cfg.get('controller_async',False) else control_dt)
        self.path_tracker=StablePathTracker(control_dt=control_dt,
            heading_mode=cfg.get('navigation_heading_mode','auto'),action_hold_seconds=hold_seconds,
            reference_offset_xy=self.reference_offset_xy)
        self._tracker_step=None
        self.floor_client=PerceptionFileClient(self.directory,timeout=cfg.get('floor_timeout_seconds',90))
        if self.localization_backend=='orbslam3_rgbd':
            from mobilerua.perception.localization.b1k.orbslam3_odometry import ORBRGBDOdometry
            self.odo=ORBRGBDOdometry(cfg,self.directory/'orbslam3')
        else:
            raise ValueError('VGGT localization backend is not included; configure orbslam3_rgbd')
        self.projection_mode=cfg.get('navigation_projection_mode','legacy_full_height')
        if self.projection_mode not in ('legacy_full_height','base_only','height_circles'):
            raise ValueError('Unsupported navigation_projection_mode')
        if self.projection_mode=='base_only' and self.clearance_enabled:
            raise ValueError('Base-only projection belongs to the explicit no-3D navigation mode')
        self.bev_collision_height=(.04,.45) if self.projection_mode=='base_only' else (.04,1.40)
        self.terminal_retry_immediate=bool(cfg.get('navigation_terminal_retry_immediate',False))
        layered=self.projection_mode=='height_circles'
        self.voxel_fusion_backend=cfg.get('voxel_fusion_backend','numpy')
        self.postprocess_backend=cfg.get('navigation_postprocess_backend',
            'torch' if layered and self.voxel_fusion_backend in ('torch','curobo') else 'numpy')
        if self.postprocess_backend not in ('numpy','torch'):
            raise ValueError('Unsupported navigation_postprocess_backend')
        self.semantic_only_bev=(self.motion_backend=='curobo' and self.postprocess_backend=='torch'
            and not cfg.get('dual_bev_enabled',False))
        resolution=.05 if layered else .10
        self.grid=OccupancyMap(MapConfig(resolution=resolution,cells=1280 if layered else 640,
                               robot_radius=.40,self_mask_radius=.48),ignore_unknown=self.ignore_unknown,
                               strict_start_connections=self.projection_mode in ('base_only','height_circles'),
                               configuration_space=layered,
                               allow_unknown_frontiers=bool(cfg.get('navigation_unknown_frontier_fallback',False)))
        if layered:
            if self.clearance_enabled:raise ValueError('Height-circle BEV is the navigation collision authority; disable legacy 3D sweep')
            from mobilerua.perception.mapping.layered_bev import BodyHeightCircles
            from mobilerua.perception.mapping.common.layered_bev import LayeredBEV, public_body_geometry
            if self.self_masker is None:raise ValueError('Height circles require public robot mesh geometry')
            self.raw_grid=OccupancyMap(MapConfig(resolution=.05,cells=1280,robot_radius=.40),ignore_unknown=self.ignore_unknown)
            body_geometry_metadata={}
            geometry=public_body_geometry(self.self_masker._geometry,self.self_masker.urdf_path,body_geometry_metadata)
            if self.postprocess_backend=='torch':
                if self.voxel_fusion_backend not in ('torch','curobo'):raise ValueError('GPU postprocessing requires CUDA voxel fusion snapshots')
                from mobilerua.perception.mapping.common.torch_voxel_map import cuda_device_for_physical
                from mobilerua.perception.mapping.torch_layered_bev import TorchBodyHeightCircles
                from mobilerua.perception.mapping.common.torch_layered_bev import TorchLayeredBEV
                physical=cfg.get('self_mask_gpu_physical_index')
                if physical is None:raise ValueError('GPU postprocessing requires the allocated physical GPU index')
                device=cuda_device_for_physical(physical)
                self.body_circles=None if self.semantic_only_bev else TorchBodyHeightCircles(kin,geometry,resolution=.05,
                    margin=cfg.get('navigation_body_margin_m',.01),
                    max_radius=cfg.get('navigation_body_max_radius_m',.40),device=device,
                    fixed_radius=cfg.get('navigation_body_fixed_radius_m',.40),center_offset_xy=self.reference_offset_xy)
                self.layered_bev=TorchLayeredBEV(device=device,
                    minimum_component_voxels=cfg.get('navigation_minimum_component_voxels',8))
            else:
                self.body_circles=BodyHeightCircles(kin,geometry,resolution=.05,
                    margin=cfg.get('navigation_body_margin_m',.01),
                    max_radius=cfg.get('navigation_body_max_radius_m',.40),
                    fixed_radius=cfg.get('navigation_body_fixed_radius_m',.40),center_offset_xy=self.reference_offset_xy)
                self.layered_bev=LayeredBEV(minimum_component_voxels=cfg.get('navigation_minimum_component_voxels',8))
            save(self.directory/'body_geometry.json',body_geometry_metadata)
            self._body_projection_key=None
        self.planner_backend=cfg.get('navigation_planner_backend',
            'cuda' if layered and self.postprocess_backend=='torch' else 'python')
        if self.planner_backend not in ('cuda','python','curobo_motion_planner'):
            raise ValueError('Unsupported navigation_planner_backend')
        if self.planner_backend=='curobo_motion_planner' and self.motion_backend!='curobo':
            raise ValueError('Native base MotionPlanner requires the cuRobo motion backend')
        if self.planner_backend=='cuda':
            if not layered or self.postprocess_backend!='torch':
                raise ValueError('CUDA planning requires the GPU height-circle navigation map')
            from mobilerua.planning.navigation.common.cuda_grid_planner import CudaGridPlanner
            self.grid.gpu_planner=CudaGridPlanner(device=self.layered_bev.device,
                time_limit_seconds=cfg.get('navigation_planning_timeout_seconds',5.))
        self.voxel_fusion_backend=cfg.get('voxel_fusion_backend','numpy')
        if self.voxel_fusion_backend not in ('numpy','torch','curobo'):
            raise ValueError('Unsupported voxel_fusion_backend')
        if self.voxel_fusion_backend in ('torch','curobo'):
            if not (self.localization_backend=='orbslam3_rgbd' and cfg.get('orbslam3_tracking_mailbox')):
                raise ValueError('Torch fusion requires the live ORB RGB-D tracking stream')
            if cfg.get('grounding_enabled',True):
                raise ValueError('Async Torch fusion currently requires GroundingPI disabled')
            from mobilerua.perception.mapping.common.torch_voxel_map import FrozenVoxelMap
            self.voxels=FrozenVoxelMap(resolution=cfg.get('voxel_resolution_m',.05),min_confidence=.5)
        else:
            self.voxels=VoxelMap(resolution=cfg.get('voxel_resolution_m',.05),min_confidence=.5)
        self.checker=TraversabilityChecker(kin,ignore_unknown=self.ignore_unknown)
        self.scene=Scene();self.pose=np.zeros(3);self.k=None
        self.last_update=-self.capture_period_steps;self.current_step=0;self.reference_step=0;self.last_persist=-60
        self.last_command=-1e10;self.command=None;self.path=[];self.event='initial_observation'
        self.tracking_status='initializing';self.movement_history=[];self.last_obs=None
        self.map_version=0;self.check_version=None;self.last_check=None;self.posture_actions=[]
        self.map_epoch=0;self.geometry_revision=0
        self.held_envelopes_enabled=bool(cfg.get('held_envelopes_enabled',True))
        self.held_objects=[];self.source_points=None;self.source_step=None;self.depth=None
        self.localization={};self._body_cache=None
        self._closed=False;self._operation_intrinsic=None;self._operation_intrinsic_step=None
        self.async_enabled=bool(cfg.get('navigation_async',False))
        self._async_mapping=(SingleFlightMapping(self.odo,self.floor_client,self.directory,
            result_filter=self._compute_capture_self_mask,
            floor_image_preparer=self._prepare_floor_grounding if self.grounding_self_mask_white else None,
            geometry_source=self.geometry_source)
            if self.async_enabled and not (self.localization_backend=='orbslam3_rgbd'
                and cfg.get('orbslam3_tracking_mailbox')) else None)
        self._velocity_history=deque(maxlen=max(30,int(cfg.get('navigation_async_history_steps',18000))))
        self._completed_captures=deque(maxlen=8)
        self.async_stats={'submitted':0,'skipped':0,'applied':0,'discarded':0,'errors':0}
        self._orb_tracking_stream=None
        self._dense_fusion=None;self._fusion_revision=0;self._fusion_geometry_revision=0
        self.fusion_max_age_steps=int(cfg.get('voxel_fusion_max_age_steps',60))
        if self.fusion_max_age_steps<self.capture_period_steps:
            raise ValueError('Fusion maximum age must allow the configured dense period')
        self.curobo_client=None;self.curobo_navigation=None
        if self.motion_backend=='curobo':
            if not layered or self.clearance_enabled:
                raise ValueError('cuRobo requires height-layer maps with the legacy 3D checker disabled')
            from mobilerua.planning.b1k.curobo_client import LazyCuRoboClient
            from mobilerua.planning.navigation.curobo_navigation import CuRoboNavigation, CuRoboClearance
            self.curobo_client=LazyCuRoboClient(cfg,self.directory/'curobo',kin.urdf_path)
            self.curobo_navigation=CuRoboNavigation(self.curobo_client)
            self.checker=CuRoboClearance(self.curobo_client,self)
        if self.voxel_fusion_backend=='curobo' and self.curobo_client is None:
            raise ValueError('cuRobo Mapper requires the native cuRobo worker')
        if self.voxel_fusion_backend in ('torch','curobo'):
            from mobilerua.perception.mapping.common.dense_fusion import AsyncDenseFusion
            from mobilerua.perception.mapping.common.torch_voxel_map import cuda_device_for_physical
            from mobilerua.perception.mapping.voxel_fusion import DenseVoxelFusion
            physical=cfg.get('self_mask_gpu_physical_index')
            if physical is None:raise ValueError('Torch fusion requires the allocated physical GPU index')
            projector=None
            if layered and self.postprocess_backend=='torch':
                from mobilerua.perception.mapping.map_projection import DenseMapProjection
                projector=DenseMapProjection(kin,geometry,self.grid.config,
                    device=cuda_device_for_physical(physical),resolution=self.voxels.resolution_xyz,
                    margin=cfg.get('navigation_body_margin_m',.01),
                    max_body_radius=cfg.get('navigation_body_max_radius_m',.40),
                    fixed_body_radius=cfg.get('navigation_body_fixed_radius_m',.40),
                    reference_offset_xy=self.reference_offset_xy,
                    minimum_component_voxels=cfg.get('navigation_minimum_component_voxels',8),
                    ignore_unknown=self.ignore_unknown,planner_backend=self.planner_backend,
                    semantic_only=self.semantic_only_bev)
            map_factory=None
            if self.voxel_fusion_backend=='curobo':
                from functools import partial
                from mobilerua.perception.mapping.common.curobo_voxel_map import CuRoboVoxelMap
                map_factory=partial(CuRoboVoxelMap,client=self.curobo_client)
            self._dense_fusion=AsyncDenseFusion(DenseVoxelFusion(kin,self.voxels.resolution_xyz,
                device=cuda_device_for_physical(physical),
                map_factory=map_factory,
                publish_device_geometry=layered and self.postprocess_backend=='torch',
                projector=projector,
                gripper_exclusion_radius_m=self.gripper_exclusion_radius_m,
                require_self_mask=self.navigation_self_filter=='visual_raycast'))
        if self.localization_backend=='orbslam3_rgbd' and cfg.get('orbslam3_tracking_mailbox'):
            # This thread gets RGB-D directly from the simulator's RAM mailbox,
            # independent of policy.act and dense map application latency.
            from mobilerua.perception.localization.b1k.orb_tracking_stream import ORBTrackingStream
            from mobilerua.runtime.b1k.timing import period_steps
            self._orb_tracking_stream=ORBTrackingStream(cfg['orbslam3_tracking_mailbox'],self.odo,kin,
                self._compute_capture_self_mask,period_steps=self.capture_period_steps,
                tracking_period_steps=period_steps(cfg.get('orbslam3_tracking_hz',10.)),
                on_close=None if self.self_masker is None else self.self_masker.close,
                torso_gate=None if self.torso_slam_gate is None else TorsoSLAMGate(kin),
                record_images=bool(cfg.get('grounding_enabled',True) or self.record_map_snapshots))


    def _compute_capture_self_mask(self, capture, result):
        """Worker-safe: immutable capture input, files only, no map mutation."""
        if getattr(self, 'navigation_self_filter', 'endpoint_only') != 'visual_raycast' or result.get('depth') is None:
            return result
        step = int(capture['capture_step'])
        q = np.asarray(capture['obs']['proprio']).copy()
        k = np.asarray(result['intrinsic']).copy()
        depth = np.asarray(result['depth'])
        camera = np.asarray(capture['base_from_camera']).copy()
        began = time.monotonic()
        try:
            model_metadata = result.get('metadata') or {}
            service = model_metadata.get('service') or {}
            preprocessing = service.get('preprocessing')
            sampling_mode = ('official_square_padding_518'
                             if preprocessing == 'official_square_padding_518' else 'center')
            options = {'base_from_camera': camera}
            if sampling_mode != 'center':
                options['sampling_mode'] = sampling_mode
            visibility = self.self_masker.compute(q, k, depth, **options)
            raw_mask = np.asarray(visibility['mask'], bool)
            robot_depth = np.asarray(visibility['robot_depth'], float)
            mask, dilation = expand_visible_self_mask(raw_mask,
                getattr(self,'navigation_self_mask_dilation_pixels',0),depth,robot_depth,
                device=self.gripper_exclusion_device)
            if mask.shape != depth.shape or robot_depth.shape != depth.shape:
                raise ValueError('self visibility arrays must match capture depth')
            # Replace pixel/depth growth with the two capture-frozen 3-D end
            # spheres. Distant background at the same image location survives.
            gripper_centers=gripper_centers_base(self.kin,q)
            gripper_mask,gripper_exclusion=gripper_depth_mask(depth,k,camera,gripper_centers,
                radius_m=self.gripper_exclusion_radius_m,device=self.gripper_exclusion_device,
                active_arms=np.asarray(capture['obs'].get('gripper_holding',[False,False]),bool))
            gripper_exclusion['added_pixels']=int((gripper_mask&~mask).sum())
            mask |= gripper_mask
            support_arrays = {}
            for key, shape in (('support_robot_depth', depth.shape), ('native_body_depth', (518, 518))):
                if key in visibility and visibility[key] is not None:
                    value = np.asarray(visibility[key], float)
                    if value.shape != shape:
                        raise ValueError('self visibility support array shape mismatch: ' + key)
                    support_arrays[key] = value
                elif sampling_mode != 'center':
                    raise ValueError('Official sampling self visibility evidence missing: ' + key)
            name = f'capture_{step:06d}'
            archive = None
            if getattr(self,'record_self_mask_archives',True):
                folder = self.directory / 'self_masks'
                folder.mkdir(exist_ok=True)
                archive = folder / (name + '.npz')
                if archive.exists():
                    raise ValueError('self mask capture archive already exists')
                pending = folder / (name + '.pending.npz')
                np.savez_compressed(pending, mask=mask, raw_mask=raw_mask, robot_depth=robot_depth,
                                    mask_depth=depth,gripper_centers_base=gripper_centers,proprio=q,
                                    intrinsic=k, base_from_camera=camera, **support_arrays)
                pending.replace(archive)
            metadata = dict({**visibility.get('metadata', {}), **dilation}, capture_id=name, step=step,
                gripper_exclusion=gripper_exclusion,mask_pixels=int(mask.sum()),
                mask_sha256=hashlib.sha256(mask.tobytes()).hexdigest(),
                masked_pixels=int(mask.sum()),
                archive=None if archive is None else str(archive.relative_to(self.directory)),
                archive_recorded=archive is not None,
                computation_seconds=time.monotonic()-began, source='same capture public visual raycast',
                sampling_mode=sampling_mode, model_preprocessing=preprocessing,
                sampling_selection=('matched actual VGGT service preprocessing' if sampling_mode != 'center'
                                    else ('native GT depth; center rays only' if getattr(self,'geometry_source','vggt')=='gt_depth'
                                          else 'missing or unrecognized preprocessing; center rays only')),
                archived_support_arrays=sorted(support_arrays) if archive is not None else [])
            holding=np.asarray(capture['obs'].get('gripper_holding',[False,False]),bool)
            frozen={v['arm'] for v in getattr(self,'held_objects',[]) if v.get('frozen_in_eef')}
            needed=holding&np.array([arm not in frozen for arm in ('left','right')])
            metadata['held_envelopes_enabled']=self.held_envelopes_enabled
            if self.held_envelopes_enabled and needed.any() and (capture.get('mapping_capture',True) or capture.get('payload_capture',False)):
                from mobilerua.perception.b1k.held_envelope import observed_envelopes
                background={}
                if getattr(self,'postprocess_backend',None)=='torch' and hasattr(self,'voxels'):
                    keys,states,_,_=self.voxels.geometry_tensors(device=self.gripper_exclusion_device)
                    background=dict(static_world_keys=keys[states==2],
                        map_from_base=capture.get('prediction_map_from_base'))
                estimator=getattr(self,'held_envelope_estimator',observed_envelopes)
                metadata['held_envelopes']=estimator(depth,k,camera,raw_mask,self.kin,q,needed,
                    device=self.gripper_exclusion_device or 'cpu',radius=self.gripper_exclusion_radius_m,**background)
            metadata['computation_seconds']=time.monotonic()-began
            if archive is not None:save(folder / (name + '.json'), metadata)
            return dict(result, self_visibility=dict(mask=mask.copy(), robot_depth=robot_depth,
                        metadata=metadata, archive=metadata['archive']))
        except Exception as error:
            append(self.directory / 'self_mask_errors.jsonl', {'step': step,
                'capture_id': f'capture_{step:06d}', 'error': f'{type(error).__name__}: {error}',
                'fusion_allowed': False})
            raise RuntimeError('Capture self raycast failed: ' + str(error)) from error

    def _prepare_floor_grounding(self, capture, image, intrinsic, service):
        """Bootstrap silhouette from this capture's VGGT K, before metric scale exists."""
        step=int(capture['capture_step']);obs=capture['obs']
        shape=obs['head_rgb'].shape[:2];q=np.asarray(obs['proprio']).copy()
        k=np.asarray(intrinsic).copy();camera=np.asarray(capture['base_from_camera']).copy()
        sampling=('official_square_padding_518' if (service or {}).get('preprocessing')==
                  'official_square_padding_518' else 'center')
        options={'base_from_camera':camera}
        if sampling!='center':options['sampling_mode']=sampling
        visibility=self.self_masker.compute(q,k,np.full(shape,np.nan),**options)
        robot_depth=np.asarray(visibility['robot_depth'],float)
        if robot_depth.shape!=shape:raise ValueError('Floor body silhouette shape mismatch')
        near=getattr(self.self_masker,'NEAR_CLIP_M',.03)
        raw=np.isfinite(robot_depth)&(robot_depth>near);arrays={}
        for key,expected in (('support_robot_depth',shape),('native_body_depth',(518,518))):
            if key in visibility and visibility[key] is not None:
                value=np.asarray(visibility[key],float)
                if value.shape!=expected:raise ValueError('Floor body support shape mismatch: '+key)
                arrays[key]=value
            elif sampling!='center':raise ValueError('Floor body support missing: '+key)
        if 'support_robot_depth' in arrays:
            support=arrays['support_robot_depth'];raw|=np.isfinite(support)&(support>near)
        mask,dilation=expand_self_mask(raw,getattr(self,'navigation_self_mask_dilation_pixels',0))
        name=f'capture_{step:06d}';archive=None
        if getattr(self,'record_self_mask_archives',True):
            folder=self.directory/'self_masks/floor';folder.mkdir(parents=True,exist_ok=True)
            archive=folder/(name+'.npz')
            if archive.exists():raise ValueError('Floor bootstrap mask archive already exists')
            pending=folder/(name+'.pending.npz')
            np.savez_compressed(pending,mask=mask,raw_mask=raw,robot_depth=robot_depth,
                proprio=q,intrinsic=k,base_from_camera=camera,**arrays)
            pending.replace(archive)
        prepared=self.directory/'observations'/f'{name}_floor_grounding.png'
        whitening=write_grounding_image(image,mask,prepared)
        metadata=dict(dilation,capture_id=name,step=step,source='same capture public visual projection bootstrap',
            metric_depth_used=False,intrinsic_source='current VGGT prediction',sampling_mode=sampling,
            archive=None if archive is None else str(archive.relative_to(self.directory)),archive_recorded=archive is not None,
            original_image=str(Path(image).relative_to(self.directory)),
            grounding_image=str(prepared.relative_to(self.directory)),whitening=whitening)
        if archive is not None:save(folder/(name+'.json'),metadata)
        return prepared,mask,metadata

    def _capsules(self,obs):
        q=np.asarray(obs['proprio'],float);key=q[3:57].tobytes()
        if self._body_cache is not None and self._body_cache[0]==key:return self._body_cache[1]
        from mobilerua.perception.mapping.voxel_fusion import robot_capsules
        caps=robot_capsules(self.kin,obs,
            gripper_exclusion_radius_m=getattr(self,'gripper_exclusion_radius_m',GRIPPER_EXCLUSION_RADIUS_M))
        self._body_cache=(key,caps);return caps

    def self_points(self,points,obs):
        p=np.asarray(points,float).reshape(-1,3);mask=np.zeros(len(p),bool)
        caps=self._capsules(obs)
        bound=max(max(np.linalg.norm(a[:2]),np.linalg.norm(b[:2]))+r for a,b,r in caps)
        near=np.flatnonzero(np.linalg.norm(p[:,:2],axis=1)<=bound)
        if not len(near):return mask
        local=p[near];hit=np.zeros(len(local),bool)
        for a,b,r in caps:
            ab=b-a;f=np.clip((local-a)@ab/max(1e-8,float(ab@ab)),0,1)
            hit|=np.sum((local-(a+f[:,None]*ab))**2,axis=1)<=r*r
        mask[near]=hit;return mask

    def _self_filter(self,obs,pose=None):
        t=map_from_base(self,obs,pose=self.pose if pose is None else pose)
        # Freeze the public proprioception and map transform for frustum-history evidence.
        frozen={'proprio':np.asarray(obs['proprio']).copy()}
        return lambda p:self.self_points((np.asarray(p)-t[:3,3])@t[:3,:3],frozen)

    def integrate(self,obs,steps=1):
        vx,vy,w=np.asarray(obs['proprio'][:3],float)
        for _ in range(int(steps)):
            a=self.pose[2];c,s=math.cos(a),math.sin(a)
            self.pose[:2]+=np.array([c*vx-s*vy,s*vx+c*vy])/30.
            self.pose[2]=math.atan2(math.sin(a+w/30.),math.cos(a+w/30.))

    def _head_for_operation(self,obs):
        if getattr(self,'local_head_geometry_source','vggt')=='gt_depth_current':
            from mobilerua.perception.localization.b1k.gt_depth import validate_gt_geometry
            depth,k,_=validate_gt_geometry(obs)
            obs.update(head_depth=depth,head_intrinsic=k,head_depth_source='GT_current',
                head_depth_age_steps=0,head_intrinsic_source='GT_current',
                head_intrinsic_capture_step=self.current_step)
            return
        shape=obs['head_rgb'].shape[:2];depth=np.zeros(shape,np.float32)
        if getattr(self,'async_enabled',False):
            # No current head depth is available asynchronously. Do not pay for
            # full-cloud reprojection that cannot authorize a head contact.
            obs['head_depth']=depth
            is_gt=getattr(self,'geometry_source','vggt')=='gt_depth'
            obs['head_depth_source']='GT_depth_async_navigation_only' if is_gt else 'VGGT_async_no_current_depth'
            obs['head_depth_age_steps']=None if self.source_step is None else self.current_step-self.source_step
            intrinsic=getattr(self,'_operation_intrinsic',None)
            if intrinsic is None:
                obs.pop('head_intrinsic',None)
                obs['head_intrinsic_source']='unavailable'
                obs['head_intrinsic_capture_step']=None
            else:
                obs['head_intrinsic']=intrinsic.copy()
                obs['head_intrinsic_source']='GT_last_valid_capture' if is_gt else 'VGGT_last_valid_capture'
                obs['head_intrinsic_capture_step']=self._operation_intrinsic_step
            return
        if self.source_points is not None and self.k is not None:
            cam=(self.source_points-self.camera[:3,3])@self.camera[:3,:3]
            good=(cam[:,2]>.10)&np.isfinite(cam).all(axis=1);cam=cam[good]
            pixels=cam@self.k.T
            uv=np.rint(pixels[:,:2]/pixels[:,2:3]).astype(int)
            good=(uv[:,0]>=0)&(uv[:,0]<shape[1])&(uv[:,1]>=0)&(uv[:,1]<shape[0])
            uv,z=uv[good],cam[good,2];flat=np.full(np.prod(shape),np.inf,np.float32)
            np.minimum.at(flat,uv[:,1]*shape[1]+uv[:,0],z)
            depth=flat.reshape(shape);depth[~np.isfinite(depth)]=0
        obs['head_depth']=depth
        if self.k is not None:obs['head_intrinsic']=self.k.copy()
        obs['head_depth_source']='VGGT_original' if self.source_step==self.current_step else 'VGGT_static_scene_reprojection'
        obs['head_depth_age_steps']=None if self.source_step is None else self.current_step-self.source_step

    def _bev(self):
        if getattr(self,'projection_mode',None)=='height_circles':
            return self._height_circle_bev()
        self.grid.grid[:]=0
        occupied=[];free=[]
        low,high=getattr(self,'bev_collision_height',(.04,1.40))
        free_low,free_high=(low,high) if getattr(self,'projection_mode','legacy_full_height')=='base_only' else (.18,1.30)
        dz=float(self.voxels.resolution_xyz[2])
        if hasattr(self.voxels,'geometry_arrays'):
            keys,states,zmin,zmax=self.voxels.geometry_arrays()
            bottom=keys[:,2]*dz;top=bottom+dz;z=bottom+dz/2
            observed_low=np.maximum(bottom,np.where(np.isfinite(zmin),zmin,bottom))
            observed_high=np.minimum(top,np.where(np.isfinite(zmax),zmax,top))
            occupied=keys[(states==2)&(observed_high>low)&(observed_low<high)]
            free=keys[(states==1)&(free_low<z)&(z<free_high)]
        else:
            for key,v in self.voxels.voxels.items():
                bottom=key[2]*dz;top=bottom+dz;z=(bottom+top)/2
                observed_low=max(bottom,v.get('surface_z_min',bottom))
                observed_high=min(top,v.get('surface_z_max',top))
                if v['state']==2 and observed_high>low and observed_low<high:occupied.append(key)
                elif v['state']==1 and free_low<z<free_high:free.append(key)
        for keys,value in [(free,1),(occupied,2)]:
            if len(keys):
                pts=self.voxels.centers(keys);cells=self.grid.cells(pts);cells=cells[self.grid.inside(cells)]
                self.grid.grid[cells[:,1],cells[:,0]]=value
        self.grid.mark_robot_footprint(self.navigation_pose)
        self.grid.updates+=1

    def _height_circle_bev(self):
        if self.last_obs is None:return
        if getattr(self,'semantic_only_bev',False):
            geometry=self.voxels.geometry_tensors(device=self.layered_bev.device)
            original=self.layered_bev.project_raw_map(geometry,self.voxels.resolution_xyz,self.grid,self.navigation_pose)
            self.raw_grid.grid[:]=original;self.raw_grid.updates+=1
            self.grid.grid[:]=original;self.grid.updates+=1
            self.bev_collision_height=(.04,1.4)
            return
        radii=self.body_circles.update(self.last_obs['proprio'])
        if getattr(self.layered_bev,'backend',None)=='torch':
            geometry=self.voxels.geometry_tensors(device=self.layered_bev.device)
            revision=(getattr(self,'_fusion_revision',0),self.voxels.total_stats['updates'],
                getattr(self,'geometry_revision',0))
            original,navigation=self.layered_bev.project_maps(geometry,self.voxels.resolution_xyz,
                self.grid,radii,revision,self.navigation_pose)
            self.raw_grid.grid[:]=original;self.raw_grid.updates+=1
            self.grid.grid[:]=navigation;self.grid.updates+=1
            self.bev_collision_height=(.04,max((k+1)*self.voxels.resolution_xyz[2] for k in radii))
            self._body_projection_key=self.body_circles._key
            return
        if hasattr(self.voxels,'geometry_arrays'):
            keys,states,zmin,zmax=self.voxels.geometry_arrays()
        else:
            items=list(self.voxels.voxels.items())
            keys=np.asarray([k for k,v in items],np.int64).reshape(-1,3)
            states=np.asarray([v['state'] for k,v in items],np.uint8)
            zmin=np.asarray([v.get('surface_z_min',np.nan) for k,v in items])
            zmax=np.asarray([v.get('surface_z_max',np.nan) for k,v in items])
        raw=self.raw_grid;raw.grid[:]=0
        dz=self.voxels.resolution_xyz[2]
        low,high=.04,max((k+1)*dz for k in radii)
        self.bev_collision_height=(low,high)
        bottom=keys[:,2]*dz;top=bottom+dz
        observed_low=np.maximum(bottom,np.where(np.isfinite(zmin),zmin,bottom))
        observed_high=np.minimum(top,np.where(np.isfinite(zmax),zmax,top))
        for selection,value in (((states==1)&(top>low)&(bottom<high),1),
                ((states==2)&(observed_high>low)&(observed_low<high),2)):
            cells=raw.cells(self.voxels.centers(keys[selection]));cells=cells[raw.inside(cells)]
            raw.grid[cells[:,1],cells[:,0]]=value
        raw.mark_robot_footprint(self.navigation_pose);raw.updates+=1
        blocked=self.layered_bev.project(keys,states,zmin,zmax,self.voxels.resolution_xyz,
            self.grid,radii,(getattr(self,'_fusion_revision',0),self.voxels.total_stats['updates'],
                            getattr(self,'geometry_revision',0)))
        # Original occupancy is visual evidence, not a second collision veto:
        # small removed noise and overhead voxels can remain visible in raw BEV.
        self.grid.grid[:]=np.where(raw.grid==1,1,0)
        self.grid.grid[blocked]=2
        self.grid.updates+=1
        self._body_projection_key=self.body_circles._key

    def refresh_body_bev(self,obs):
        if getattr(self,'projection_mode',None)!='height_circles':return
        if getattr(self,'semantic_only_bev',False):return
        self.body_circles.update(obs['proprio'])
        if self.body_circles._key!=self._body_projection_key:
            self.last_obs=obs;self._bev();self.map_version+=1

    def advance_motion(self,obs,step,motion_samples=None):
        """Replay each measured native interval when controller decisions skip frames."""
        step=int(step)
        if step<self.current_step:raise ValueError('Control steps must increase')
        if motion_samples is None:
            if self.current_step and step-self.current_step>1:
                raise ValueError('Missing per-control-step velocity history')
            samples=[(step,np.asarray(obs['proprio'][:3],float))] if self.current_step and step>self.current_step else []
        else:
            samples=[];previous=0
            for sample_step,velocity in motion_samples:
                if isinstance(sample_step,bool) or int(sample_step)!=sample_step:
                    raise ValueError('Velocity sample step must be an integer')
                sample_step=int(sample_step);velocity=np.asarray(velocity,float)
                if sample_step<=previous or sample_step>step or velocity.shape!=(3,) or not np.isfinite(velocity).all():
                    raise ValueError('Invalid per-control-step velocity history')
                previous=sample_step
                if sample_step>self.current_step:samples.append((sample_step,velocity))
            if [s for s,_ in samples]!=list(range(self.current_step+1,step+1)):
                raise ValueError('Missing per-control-step velocity history')
        # Validate the complete packet before changing pose or history.
        for sample_step,velocity in samples:
            if sample_step>1:
                self.integrate({'proprio':velocity},1)
                if getattr(self,'async_enabled',False):
                    self._velocity_history.append((sample_step,velocity.copy()))
        self.current_step=step

    def update(self,obs,step,force=False,motion_samples=None):
        if getattr(self,'_closed',False):raise RuntimeError('Navigator is closed; reset requires a new instance')
        step=int(step)
        self.advance_motion(obs,step,motion_samples)
        self.last_obs=obs
        q=np.asarray(obs['proprio']);self.base_camera=self.kin.camera_fk('head',q[57:61]);self.camera=map_from_base(self)@self.base_camera
        gate=getattr(self,'torso_slam_gate',None)
        if gate is not None:
            prior=gate.report.get('allowed')
            report=gate.update(q,step)
            if prior!=report['allowed']:
                self._async_log('torso_slam_gate',**report)
        if getattr(self,'async_enabled',False):
            self._update_async(obs,step)
            self.refresh_body_bev(obs)
            self._head_for_operation(obs)
            return
        if gate is not None and not gate.report['allowed']:
            self.localization.update(mapping_paused=True,torso_slam_gate=dict(gate.report))
            self._head_for_operation(obs)
            return
        # Fixed simulated-time cadence. Force requests never add duplicate/off-cadence samples.
        if step-self.last_update>=self.capture_period_steps:
            self.last_update=step
            folder=self.directory/'observations';folder.mkdir(exist_ok=True)
            image=folder/f'capture_{step:06d}_head.jpg'
            Image.fromarray(np.asarray(obs['head_rgb'],np.uint8)).save(image,quality=95)
            try:
                from mobilerua.planning.navigation.common.navigation_async import floor_hypothesis
                capture=dict(capture_step=step,obs=obs,base_from_camera=self.base_camera.copy())
                def floor_provider(intrinsic=None,service=None):
                    try:
                        options={}
                        if getattr(self,'grounding_self_mask_white',False):
                            prepared,body_mask,metadata=self._prepare_floor_grounding(capture,image,intrinsic,service)
                            options=dict(grounding_image=prepared,self_mask=body_mask,self_mask_metadata=metadata)
                        return floor_hypothesis(self.floor_client,image,obs,step,self.directory,**options)
                    except Exception as e:
                        append(self.directory/'scale_bootstrap.jsonl',{'step':step,'error':f'{type(e).__name__}: {e}'})
                        return None,None
                if getattr(self,'grounding_self_mask_white',False):
                    ground_options={'ground_provider_with_intrinsics':floor_provider}
                else:
                    ground_mask,ground_evidence=floor_provider()
                    ground_options=dict(ground_mask=ground_mask,ground_evidence=ground_evidence)
                result=self.odo.update(image,step,self.base_camera,map_from_base(self),**ground_options)
                result=self._compute_capture_self_mask(dict(capture_step=step,obs=obs,base_from_camera=self.base_camera.copy()),result)
                visibility=result.get('self_visibility')
                self.capture_self_mask=None if visibility is None else visibility['mask']
                self.capture_self_mask_metadata=None if visibility is None else visibility['metadata']
                t=result['map_from_base'];self.pose=planar_pose(t,obs)
                self.odo.map_from_base=map_from_base(self)
                self.localization=result['metadata']
                self.localization.update(adopted_map_from_base=map_from_base(self).tolist(),base_constraint='localized SE2 plus public virtual-base z/roll/pitch')
                self.k=np.asarray(result['intrinsic'])
                self.camera=map_from_base(self)@self.base_camera;self.depth=result['depth']
                self.confidence=result['confidence'];self.reference_step=step
                self.tracking_status=('ok' if self.depth is not None else
                    ('scale_unobservable' if self.localization.get('scale_evidence',{}).get('reason')=='scale_unobservable'
                     else 'metric_geometry_unreliable'))
                if self.depth is not None:
                    stats=self.voxels.update(self.depth,self.k,self.camera,capture_id=f'capture_{step:06d}',step=step,
                        confidence=self.confidence,self_filter=self._self_filter(obs),pixel_mask=self.capture_self_mask)
                    yy,xx=np.indices(self.depth.shape);d=self.depth.ravel();valid=np.isfinite(d)&(d>.1)&(d<8)&(self.confidence.ravel()>=self.voxels.min_confidence)
                    if self.capture_self_mask is not None:valid &= ~self.capture_self_mask.ravel()
                    pixels=np.column_stack([xx.ravel()[valid],yy.ravel()[valid],np.ones(int(valid.sum()))])
                    rays=pixels@np.linalg.inv(self.k).T
                    p=(rays/rays[:,2:3])*d[valid,None]
                    self.source_points=p@self.camera[:3,:3].T+self.camera[:3,3]
                    if self.capture_self_mask is None:
                        self.source_points=self.source_points[~self._self_filter(obs)(self.source_points)]
                    self.source_step=step
                    append(self.directory/'voxel_updates.jsonl',stats)
                    self.map_version+=1;self._bev()
                else:self.source_points=None
                append(self.directory/'visual_odometry.jsonl',self.localization)
            except Exception as e:
                self.tracking_status='service_error';self.source_points=None;self.depth=None
                append(self.directory/'mapping_rejections.jsonl',{'step':step,'error':f'{type(e).__name__}: {e}','fusion_allowed':False})
                # Odometer anchor stays paired with its last successful frame.
            self.movement_history.append([step,*self.pose.tolist()])
            self.movement_history=self.movement_history[-512:]
            self.persist()
        self._head_for_operation(obs)

    def close(self):
        """Bounded shutdown; model workers cannot hold process exit alive."""
        self._closed=True
        fusion=getattr(self,'_dense_fusion',None)
        if fusion is not None:fusion.close(timeout=5.)
        curobo=getattr(self,'curobo_client',None)
        if curobo is not None:curobo.close()
        stream=getattr(self,'_orb_tracking_stream',None)
        if stream is not None:
            stream.close()
            self._completed_captures.clear()
            return
        mapping=getattr(self,'_async_mapping',None)
        if mapping is not None:mapping.close()
        close=getattr(getattr(self,'self_masker',None),'close',None)
        if close is not None:
            future=None if mapping is None else mapping.future
            if future is not None and not future.done():
                # A capture owns the context until its depth pass completes.
                future.add_done_callback(lambda _: mapping._launch(close))
            else:close()
        if hasattr(self,'_completed_captures'):self._completed_captures.clear()

    def _async_log(self,event,**fields):
        append(self.directory/'navigation_async.jsonl',dict(event=event,step=self.current_step,**fields))

    def drain_completed_captures(self):
        """Control-thread, consume-once original captures for semantic application.

        Records contain frozen obs and original VGGT arrays in their capture
        coordinates, never current-camera reprojected depth. No worker accesses
        the returned records. Rejected geometry is not returned as a capture.
        """
        records=list(self._completed_captures);self._completed_captures.clear()
        return records

    def _update_async(self,obs,step):
        if getattr(self,'_orb_tracking_stream',None) is not None:
            self._update_orb_stream(step)
            return
        gate=getattr(self,'torso_slam_gate',None)
        if gate is not None and not gate.report['allowed']:
            self.localization.update(mapping_paused=True,torso_slam_gate=dict(gate.report))
            return
        completed=self._async_mapping.take()
        if completed is not None:
            application_started=time.monotonic()
            try:self._apply_async(completed)
            except Exception as e:
                self.async_stats['errors']+=1
                self.tracking_status='service_error';self.source_points=None;self.depth=None
                self._async_log('application_error',capture_step=completed['capture']['capture_step'],
                    applied_step=step,error=f'{type(e).__name__}: {e}',fusion_allowed=False)
            finally:
                self._async_log('application_timing',capture_step=completed['capture']['capture_step'],
                    applied_step=step,control_thread_seconds=time.monotonic()-application_started)
        if step-self.last_update>=self.capture_period_steps:
            self.last_update=step
            capture=dict(capture_step=step,obs=freeze_observation(obs,geometry_source=getattr(self,'geometry_source','vggt')),
                base_from_camera=self.base_camera.copy(),prediction_map_from_base=map_from_base(self),
                submitted=time.monotonic())
            event, replaced = self._async_mapping.offer(capture)
            if event == 'submitted':
                self.async_stats['submitted']+=1
            if replaced is not None:
                self.async_stats['skipped']+=1
            self._async_log(event,capture_step=step,replaced_capture_step=replaced,
                nominal_period_steps=self.capture_period_steps)
        def rebase_pending(pending):
            # Rebase the frozen velocity prediction after the just-applied correction,
            # before the worker receives it. Original images/FK remain immutable.
            delta=np.eye(4)
            for s,v in self._velocity_history:
                if s<=pending['capture_step']:continue
                a=math.atan2(delta[1,0],delta[0,0]);c,ss=math.cos(a),math.sin(a)
                delta[:2,3]+=np.array([c*v[0]-ss*v[1],ss*v[0]+c*v[1]])/30.
                yaw=a+v[2]/30.;delta[:2,:2]=[[math.cos(yaw),-math.sin(yaw)],[math.sin(yaw),math.cos(yaw)]]
            predicted=matrix(self.pose)@np.linalg.inv(delta)
            return dict(pending,prediction_map_from_base=map_from_base(self,pending['obs'],
                pose=[predicted[0,3],predicted[1,3],math.atan2(predicted[1,0],predicted[0,0])]))
        pending = self._async_mapping.start_pending(rebase_pending)
        if pending is not None:
            self.async_stats['submitted']+=1
            self._async_log('submitted_pending',capture_step=pending['capture_step'])
        # Pending alone is not a localization failure. Use the most recent map
        # and the same allowed per-step measured velocity integration.
        self.camera=map_from_base(self)@self.base_camera

    def _update_orb_stream(self,step):
        stream=self._orb_tracking_stream
        stream.start()
        gate=getattr(self,'torso_slam_gate',None)
        mapping_allowed=gate is None or gate.report['allowed']
        latest,completed=stream.take(step,mapping_allowed=mapping_allowed)
        fusion=getattr(self,'_dense_fusion',None)
        if mapping_allowed and fusion is not None and latest is not None and not latest.get('error') and latest['step']<=step:
            self._refresh_orb_map(latest['metadata'],latest['step'],reproject=False)
        if completed is not None:
            started=time.monotonic()
            try:
                if fusion is None:self._apply_async(completed)
                else:fusion.offer(completed)
            except Exception as error:
                self.async_stats['errors']+=1
                self.tracking_status='service_error'
                self._async_log('application_error',error=f'{type(error).__name__}: {error}',fusion_allowed=False)
            finally:
                self._async_log('application_timing',capture_step=completed['capture']['capture_step'],
                    applied_step=step,control_thread_seconds=time.monotonic()-started)
        if fusion is not None and mapping_allowed:
            ready=fusion.take()
            if ready is not None:
                started=time.monotonic()
                self._apply_fused_map(ready)
                self._async_log('snapshot_application_timing',capture_step=ready['capture']['capture_step'],
                    applied_step=step,control_thread_seconds=time.monotonic()-started)
        # Apply the freshest fast pose after dense fusion: an older capture must
        # not overwrite a newer localization fix. Replay only measured speeds.
        if latest is None:
            self.tracking_status='initializing'
        elif latest.get('error'):
            self.tracking_status='service_error'
            self.localization=dict(reason=latest['error'])
        elif latest['step']>step:
            # Simulator can advance while this controller request is queued.
            # The next request will have the required velocity interval.
            self.tracking_status='waiting_for_controller_catchup'
        elif int(latest['metadata'].get('map_epoch',self.map_epoch)) < self.map_epoch:
            self.tracking_status='obsolete_local_epoch'
            self.localization=dict(reason='obsolete_local_epoch',map_epoch=self.map_epoch,
                localization_ok=False,local_frame_valid=False)
        else:
            history=[(s,v) for s,v in self._velocity_history if s>latest['step']]
            contiguous=[s for s,_ in history]==list(range(latest['step']+1,step+1))
            metadata=latest['metadata']
            fresh=step-latest['step']<=max(15,3*stream.tracking_period_steps)
            self.tracking_status=('ok' if metadata.get('localization_ok') and contiguous and fresh else
                'orb_tracking_stale' if not fresh else metadata.get('reason','orb_tracking_lost'))
            if contiguous and metadata.get('localization_ok'):
                from mobilerua.perception.localization.b1k.orb_tracking_stream import integrate
                t=latest['map_from_base']
                self.pose=integrate(planar_pose(t,latest.get('obs')),history)
            self.localization=dict(metadata,capture_step=latest['step'],applied_step=step,
                tracking_stream=dict(stream.stats),tracking_hz=30./stream.tracking_period_steps,
                dense_mapping_hz=30./self.capture_period_steps)
            visibility=latest.get('self_visibility')
            if visibility is not None:
                self.capture_self_mask=visibility['mask']
                self.capture_self_mask_metadata=visibility['metadata']
        self.localization.update(mapping_paused=not mapping_allowed,
            torso_slam_gate=None if gate is None else dict(gate.report))
        if fusion is not None:
            self.localization['dense_fusion']=dict(backend='torch',stats=dict(fusion.stats),
                error=fusion.last_error,revision=self._fusion_revision,
                map_age_steps=None if self.source_step is None else step-self.source_step)
            if fusion.last_error:self.tracking_status='fusion_error'
            elif self.tracking_status=='ok' and not len(self.voxels.captures):
                self.tracking_status='waiting_for_initial_map'
            elif mapping_allowed and self.tracking_status=='ok' and (self.source_step is None or step-self.source_step>self.fusion_max_age_steps):
                self.tracking_status='dense_map_stale'
        self.camera=map_from_base(self)@self.base_camera

    def _apply_fused_map(self,ready):
        """Adopt immutable reader snapshots, including GPU geometry when enabled."""
        if int(ready.get('map_epoch', self.map_epoch)) != self.map_epoch:
            self._async_log('obsolete_local_epoch_snapshot_rejected',
                snapshot_epoch=ready.get('map_epoch'),map_epoch=self.map_epoch)
            return
        self.voxels.adopt(ready['snapshot'])
        self._fusion_revision=ready['revision']
        if ready['geometry_revision']!=self._fusion_geometry_revision:
            self.path=[];self.check_version=None;self.last_check=None
            self.path_tracker.reset();self.geometry_revision+=1
            self._fusion_geometry_revision=ready['geometry_revision']
            self._async_log('orb_history_reprojected',capture_step=ready['capture']['capture_step'],
                map_epoch=self.map_epoch,geometry_revision=self.geometry_revision,**ready['reprojection'])
        self.map_version+=1
        projected=ready.get('bev')
        adopted=False
        if projected is not None and projected.get('semantic_only') and getattr(self,'semantic_only_bev',False):
            self.raw_grid.grid[:]=projected['raw'];self.raw_grid.updates+=1
            self.grid.grid[:]=projected['raw'];self.grid.updates+=1
            self.layered_bev.report=dict(projected['bev_report'])
            self.bev_collision_height=(.04,1.4);adopted=True
        elif projected is not None and self.last_obs is not None:
            # The background circle already includes a 5mm posture allowance.
            # Reuse it only after the existing public-FK bound certifies that
            # the current posture is covered. Larger changes still rebuild.
            body=self.body_circles
            body.radii=dict(projected['radii']);body.report=dict(projected['body_report'])
            body._key=projected['body_key'];body._transforms=projected['body_transforms']
            body.update(self.last_obs['proprio'])
            if body._key==projected['body_key']:
                self.raw_grid.grid[:]=projected['raw'];self.raw_grid.updates+=1
                self.grid.grid[:]=projected['navigation'];self.grid.updates+=1
                self.layered_bev.report=dict(projected['bev_report'])
                self.bev_collision_height=(.04,max((k+1)*self.voxels.resolution_xyz[2] for k in body.radii))
                self._body_projection_key=body._key
                planner=getattr(self.grid,'gpu_planner',None)
                if planner is not None and projected.get('planner') is not None:
                    planner.adopt(self.grid,projected['planner'])
                adopted=True
        if not adopted:self._bev()
        capture,result=ready['capture'],ready['result'];step=int(capture['capture_step'])
        if ready['fused']:
            self.k=np.asarray(result['intrinsic']);self.depth=result['depth'];self.confidence=result['confidence']
            self._operation_intrinsic=self.k.copy();self._operation_intrinsic_step=step
            self.reference_step=step;self.source_step=step;self.source_points=None
            visibility=result.get('self_visibility')
            self.capture_self_mask=None if visibility is None else visibility['mask']
            self.capture_self_mask_metadata=None if visibility is None else visibility['metadata']
            append(self.directory/'voxel_updates.jsonl',dict(ready['stats'],applied_step=self.current_step,
                fusion_seconds=ready['fusion_seconds'],fusion_backend='torch',
                fusion_stages=ready.get('fusion_stages')))
        self.async_stats['applied']+=1
        self._async_log('dense_fusion_applied',capture_step=step,applied_step=self.current_step,
            geometry_accepted=ready['fused'],fusion_seconds=ready['fusion_seconds'],
            model_seconds=ready['model_seconds'],age_steps=self.current_step-step,
            revision=ready['revision'])
        self.persist()

    def _apply_async(self,completed):
        capture=completed['capture'];step=capture['capture_step']
        timing=dict(capture_step=step,applied_step=self.current_step,
            age_steps=self.current_step-step,model_seconds=completed['finished']-completed['started'],
            total_seconds=time.monotonic()-capture['submitted'])
        if 'error' in completed:
            self.async_stats['errors']+=1
            self.tracking_status='service_error';self.source_points=None;self.depth=None
            self._async_log('service_error',error=completed['error'],**timing)
            return
        if completed.get('floor_error'):
            self._async_log('floor_error',error=completed['floor_error'],**timing)
        history=[(s,v) for s,v in self._velocity_history if s>step]
        # Never silently integrate only the retained tail of an old capture.
        if ([s for s,v in history] != list(range(step+1,self.current_step+1))):
            self.async_stats['discarded']+=1
            self._async_log('discarded_velocity_history_gap',**timing)
            return
        result=completed['result']
        metadata=result.get('metadata',{})
        if int(metadata.get('map_epoch',self.map_epoch)) < self.map_epoch:
            self.async_stats['discarded']+=1
            self._async_log('obsolete_local_epoch_snapshot_rejected',**timing)
            return
        if (metadata.get('map_changed') or metadata.get('map_reset') or metadata.get('capture_pose_updates')
                or int(metadata.get('map_epoch',self.map_epoch))!=self.map_epoch):
            self._refresh_orb_map(metadata,step)
        visibility=result.get('self_visibility')
        if (getattr(self,'navigation_self_filter','endpoint_only')=='visual_raycast'
                and result.get('depth') is not None and visibility is None):
            self.async_stats['errors']+=1;self.tracking_status='self_filter_error';self.source_points=None;self.depth=None
            self._async_log('geometry_rejected',reason='Required same-capture self mask missing',**timing)
            return
        self.capture_self_mask=None if visibility is None else visibility['mask']
        self.capture_self_mask_metadata=None if visibility is None else visibility['metadata']
        t=np.asarray(result['map_from_base'],float)
        captured_pose=planar_pose(t,capture['obs'])
        replayed=captured_pose.copy()
        for _,v in history:
            a=replayed[2];c,s=math.cos(a),math.sin(a)
            replayed[:2]+=np.array([c*v[0]-s*v[1],s*v[0]+c*v[1]])/30.
            replayed[2]=math.atan2(math.sin(a+v[2]/30.),math.cos(a+v[2]/30.))
        self.pose=replayed
        self.localization=dict(result['metadata'])
        pose_updates=self.localization.pop('capture_pose_updates',[])
        self.localization['capture_pose_updates_count']=len(pose_updates)
        self.localization.update(adopted_map_from_base=map_from_base(self,capture['obs'],pose=captured_pose).tolist(),
            current_map_from_base=map_from_base(self).tolist(),capture_step=step,applied_step=self.current_step,
            replayed_velocity_steps=len(history),base_constraint='localized SE2 plus public virtual-base z/roll/pitch')
        self.k=np.asarray(result['intrinsic']).copy();self.depth=result['depth'];self.confidence=result['confidence']
        self.reference_step=step
        capture_base=map_from_base(self,capture['obs'],pose=captured_pose);capture_camera=capture_base@capture['base_from_camera']
        self.camera=map_from_base(self)@self.base_camera
        self.tracking_status=('ok' if self.depth is not None else
            (self.localization.get('reason','orb_tracking_lost') if getattr(self,'localization_backend','vggt')=='orbslam3_rgbd' else
             'scale_unobservable' if self.localization.get('scale_evidence',{}).get('reason')=='scale_unobservable'
             else 'metric_geometry_unreliable'))
        if self.depth is not None:
            self._operation_intrinsic=self.k.copy();self._operation_intrinsic_step=step
            frozen=capture['obs'];self_filter=self._self_filter(frozen,captured_pose)
            stats=self.voxels.update(self.depth,self.k,capture_camera,capture_id=f'capture_{step:06d}',step=step,
                confidence=self.confidence,self_filter=self_filter,pixel_mask=self.capture_self_mask)
            # Async operations consume original capture depth or current GT,
            # never the legacy current-camera reprojection cloud.
            self.source_points=None
            self.source_step=step
            append(self.directory/'voxel_updates.jsonl',dict(stats,applied_step=self.current_step))
            self.map_version+=1;self._bev()
            if len(self._completed_captures)==self._completed_captures.maxlen:
                self._async_log('semantic_capture_dropped_overflow',dropped_capture_step=self._completed_captures[0]['capture_step'])
            self._completed_captures.append(dict(step=step,capture_step=step,obs=frozen,depth=self.depth.copy(),
                K=self.k.copy(),intrinsic=self.k.copy(),confidence=self.confidence.copy(),
                map_from_base=capture_base,map_from_camera=capture_camera,
                capture_map_from_base=capture_base,capture_map_from_camera=capture_camera,
                base_from_camera=capture['base_from_camera'].copy(),applied_step=self.current_step,
                self_mask=None if self.capture_self_mask is None else self.capture_self_mask.copy(),
                self_mask_metadata=self.capture_self_mask_metadata,
                image_path=str(self.directory/'observations'/f'capture_{step:06d}_head.jpg')))
        else:
            self.source_points=None
            self._async_log('geometry_rejected',reason=self.localization.get('reason'),**timing)
        self.async_stats['applied']+=1
        self._async_log('applied',geometry_accepted=self.depth is not None,**timing)
        append(self.directory/'visual_odometry.jsonl',self.localization)
        self.movement_history.append([self.current_step,*self.pose.tolist()]);self.movement_history=self.movement_history[-512:]
        self.persist()

    @property
    def pose_source(self):
        if getattr(self,'localization_backend','vggt')=='orbslam3_rgbd':
            return 'ORB-SLAM3 RGB-D camera pose + public FK + capture-to-control velocity interpolation; no global pose'
        return 'VGGT relative cameras + FK + interval base velocity; no global pose'

    def _refresh_orb_map(self,metadata,step,*,reproject=True):
        """Atomically retire geometry and goals when the local frame changes."""
        epoch=int(metadata.get('map_epoch',self.map_epoch))
        if epoch < self.map_epoch:
            return
        # Reset edges are sticky across async delivery; only the monotonic
        # coordinate epoch can authorize clearing the current local map.
        reset=epoch!=self.map_epoch
        if reset:
            self.source_points=None;self.source_step=None;self.depth=None
            self.path=[];self.check_version=None;self.last_check=None
            self.path_tracker.reset()
            self._completed_captures.clear()
            self.voxels=type(self.voxels)(resolution=self.voxels.resolution_xyz,
                min_confidence=self.voxels.min_confidence)
            self.scene=Scene()
            self.held_objects=[]
            self.pose=np.zeros(3)
            self.movement_history.clear()
            self._body_cache=None
            self.reference_step=None
            self._operation_intrinsic=None;self._operation_intrinsic_step=None
            self.capture_self_mask=None;self.capture_self_mask_metadata=None
            for grid in (self.grid,getattr(self,'raw_grid',None)):
                if grid is not None:
                    grid.grid[:]=0
                    grid.updates+=1
            fusion=getattr(self,'_dense_fusion',None)
            if fusion is not None:
                fusion.advance_epoch(epoch)
            self._fusion_geometry_revision=None
            self.map_version+=1;self.geometry_revision+=1
            self.map_epoch=epoch
            self.command=None;self.event='localization_submap_changed'
            self._async_log('orb_local_frame_reset',capture_step=step,
                map_epoch=epoch,map_id=metadata.get('map_id'),map_restored=metadata.get('map_restored',False),
                map_registered=metadata.get('map_registered',False),
                retained_captures=0,retained_voxels=0,retained_objects=0,
                cross_map_registered=False,navigation_paused=not metadata.get('localization_ok',False))
        if not reproject:return
        if metadata.get('map_registered',True):
            correction_started=time.perf_counter()
            updates={f'capture_{int(item["capture_step"]):06d}':item['map_from_camera']
                     for item in metadata.get('capture_pose_updates',[])}
            report=self.voxels.reproject_captures(updates)
            if report['changed_captures']:
                by_step={int(item['capture_step']):item for item in metadata.get('capture_pose_updates',[])}
                for captured in self._completed_captures:
                    corrected=by_step.get(captured['capture_step'])
                    if corrected is not None:
                        base=np.asarray(corrected['map_from_base'])
                        camera=np.asarray(corrected['map_from_camera'])
                        captured.update(map_from_base=base,map_from_camera=camera,
                            capture_map_from_base=base,capture_map_from_camera=camera)
                # Invalidate only geometry-dependent plans. The atlas frame and
                # human goal coordinates stay the same through ordinary BA.
                self.path=[];self.check_version=None;self.last_check=None
                self.path_tracker.reset()
                self.map_version+=1;self.geometry_revision+=1
                self._async_log('orb_history_reprojected',capture_step=step,
                    map_epoch=self.map_epoch,geometry_revision=self.geometry_revision,
                    reprojection_seconds=time.perf_counter()-correction_started,**report)
            elif metadata.get('map_changed'):
                self.path=[];self.check_version=None;self.last_check=None
                self.path_tracker.reset()
                self.map_version+=1;self.geometry_revision+=1
                self._async_log('orb_history_retained',capture_step=step,map_epoch=self.map_epoch,
                    retained_captures=len(self.voxels.captures),voxels=len(self.voxels.voxels))
            return

    @property
    def navigation_pose(self):
        return navigation_pose(self)

    def persist(self):
        self.last_persist=self.current_step
        save(self.directory/'scene_graph.json',self.scene.json())
        save(self.directory/'navigation_state.json',{'pose':self.navigation_pose.tolist(),
            'base_link_pose':self.pose.tolist(),'navigation_reference':getattr(self,'navigation_reference','base_link'),
            'reference_offset_base_xy_m':getattr(self,'reference_offset_xy',np.zeros(2)).tolist(),'pose_source':self.pose_source,
            'localization_backend':getattr(self,'localization_backend','vggt'),
            'voxel_fusion_backend':getattr(self,'voxel_fusion_backend','numpy'),
            'navigation_postprocess_backend':getattr(self,'postprocess_backend','numpy'),
            'navigation_planner_backend':getattr(self,'planner_backend','python'),
            'motion_backend':getattr(self,'motion_backend','legacy'),
            'curobo':getattr(getattr(self,'curobo_client',None),'report',None),
            'planner':getattr(getattr(self.grid,'gpu_planner',None),'report',None),
            'voxel_resolution_xyz_m':self.voxels.resolution_xyz.tolist(),
            'map_epoch':getattr(self,'map_epoch',0),'geometry_revision':getattr(self,'geometry_revision',0),
            'navigation_geometry_source':getattr(self,'geometry_source','vggt'),
            'depth_source':'GT_depth_original' if getattr(self,'geometry_source','vggt')=='gt_depth' else 'VGGT_original',
            'three_dimensional_clearance_enabled':getattr(self,'clearance_enabled',True),
            'navigation_projection_mode':getattr(self,'projection_mode','legacy_full_height'),
            'body_height_circles':getattr(getattr(self,'body_circles',None),'report',None),
            'layered_bev':getattr(getattr(self,'layered_bev',None),'report',None),
            'bev_collision_height_m':getattr(self,'bev_collision_height',(.04,1.40)),
            'navigation_unknown_policy':getattr(self,'navigation_unknown_policy','strict'),
            'navigation_self_filter':getattr(self,'navigation_self_filter','endpoint_only'),
            'self_mask':getattr(self,'capture_self_mask_metadata',None),
            'tracking_status':self.tracking_status,'reference_step':self.reference_step,'map_version':self.map_version,
            'torso_slam_gate':None if getattr(self,'torso_slam_gate',None) is None else self.torso_slam_gate.report,
            'async_mapping':dict(enabled=getattr(self,'async_enabled',False),pending=bool(getattr(self,'_async_mapping',None) and self._async_mapping.busy),stats=getattr(self,'async_stats',{}),map_age_steps=None if self.source_step is None else self.current_step-self.source_step,latest_five='unique actually submitted completed captures; skipped cadence is not a frame'),
            'localization':self.localization,'voxel_stats':self.voxels.total_stats,
            'robot_radius_m':None if getattr(self,'projection_mode',None)=='height_circles' else .40,'event':self.event,
            'command':self.command,'path':self.path,'traversability':self.last_check,'held_objects':self.held_objects,'posture_actions':self.posture_actions})
        if not getattr(self,'record_map_snapshots',True):return
        offset=getattr(self,'reference_offset_xy',np.zeros(2))
        rgb=self.grid.render(self.navigation_pose,trajectory=[shift_pose(p[1:4],offset)[:2] for p in self.movement_history],path=self.path)
        cv2.imwrite(str(self.directory/'map.jpg'),cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR))
        folder=self.directory/'navigation_snapshots';folder.mkdir(exist_ok=True)
        name=f'step_{self.current_step:06d}';pending=folder/(name+'.pending.npz')
        np.savez_compressed(pending,grid=self.grid.grid,origin=self.grid.origin,resolution=self.grid.config.resolution,
            occupied=self.voxels.occupied_points(),voxel_resolution=self.voxels.resolution,
            voxel_resolution_xyz_m=self.voxels.resolution_xyz)
        pending.replace(folder/(name+'.npz'))
        save(folder/(name+'.json'),{'step':self.current_step,'pose':self.navigation_pose.tolist(),
            'base_link_pose':self.pose.tolist(),'command':self.command,'path':self.path,
            'three_dimensional_clearance_enabled':getattr(self,'clearance_enabled',True),
            'navigation_unknown_policy':getattr(self,'navigation_unknown_policy','strict'),
            'navigation_self_filter':getattr(self,'navigation_self_filter','endpoint_only'),
            'self_mask':getattr(self,'capture_self_mask_metadata',None),
            'event':self.event,'map_version':self.map_version,'voxel_stats':self.voxels.total_stats,'traversability':self.last_check,
            'voxel_resolution_xyz_m':self.voxels.resolution_xyz.tolist(),
            'source':('actual GT-depth navigation 3D voxel snapshot' if getattr(self,'geometry_source','vggt')=='gt_depth'
                      else 'actual VGGT navigation 3D voxel snapshot')})

    def point(self,obs,pixel,camera='head'):
        if camera=='head' and obs.get('head_depth_source')!='VGGT_original':return None
        depth=np.asarray(obs[camera+'_depth']);u,v=map(float,pixel);h,w=depth.shape
        if not(0<=u<w and 0<=v<h):return None
        x,y=int(round(u)),int(round(v));a=depth[max(0,y-3):min(h,y+4),max(0,x-3):min(w,x+4)]
        good=a[np.isfinite(a)&(a>(.1 if camera=='head' else .015))&(a<5)]
        if not len(good):return None
        k=np.asarray(obs.get(camera+'_intrinsic',[[388.66,0,w/2],[0,388.66,h/2],[0,0,1]]))
        if camera=='head' and self.k is None:return None
        z=float(np.median(good));q=np.asarray(obs['proprio']);arm=q[3:11] if camera=='left_wrist' else q[30:38]
        tf=map_from_base(self)@self.kin.camera_fk(camera,q[57:61],arm)
        ray=np.linalg.inv(k)@np.array([u,v,1.])
        return (tf@np.r_[ray*z,1.])[:3]

    def issue(self,target,label,reason,exception=None,keep_heading=False,allow_unknown_exploration=False,resample_exploration=False,heading_mode=None,goal_yaw=None):
        from mobilerua.planning.navigation.common.heading_control import HEADING_MODES
        if heading_mode is not None and heading_mode not in HEADING_MODES:
            raise ValueError('Unsupported heading_mode')
        if keep_heading and heading_mode not in (None,'keep_heading'):
            raise ValueError('keep_heading conflicts with requested heading_mode')
        if goal_yaw is not None:
            goal_yaw=float(goal_yaw)
            if not math.isfinite(goal_yaw):raise ValueError('Final navigation yaw must be finite')
        at=time.monotonic()
        terminal_retry=getattr(self,'terminal_retry_immediate',False) and self.command is None
        if at-self.last_command<30 and exception is None and not terminal_retry:return False
        self.last_command=at;self.command={'target':np.asarray(target,float).tolist(),'label':label,'reason':reason,'exception':exception,'keep_heading':bool(keep_heading),
            'heading_mode':heading_mode,'goal_yaw':goal_yaw,
            'three_dimensional_clearance_enabled':getattr(self,'clearance_enabled',True),
            'navigation_unknown_policy':getattr(self,'navigation_unknown_policy','strict'),
            'navigation_self_filter':getattr(self,'navigation_self_filter','endpoint_only'),
            'self_mask':getattr(self,'capture_self_mask_metadata',None),
            'allow_unknown_exploration':bool(allow_unknown_exploration) and not getattr(self,'ignore_unknown',False),
            'resample_exploration':bool(resample_exploration) and not getattr(self,'ignore_unknown',False)}
        self.check_version=None;self.posture_actions=[];self.event='executing'
        if hasattr(self,'path_tracker'):self.path_tracker.reset()
        self._tracker_step=None
        append(self.directory/'navigation_commands.jsonl',{'at_monotonic':at,**self.command});return True

    def check_path(self,path,choose=False,keep_heading=False):
        if not getattr(self,'clearance_enabled',True):
            result={'status':'disabled','physically_verified':False,'posture_actions':[],
                'reason':'three_dimensional_clearance_enabled=false; no 3D environment or held sweep executed'}
        else:
            fun=self.checker.choose_posture if choose else self.checker.check_path
            native_path=navigation_path_to_base(path,self.pose,getattr(self,'reference_offset_xy',np.zeros(2)))
            result=fun(self.voxels,native_path,np.asarray(self.last_obs['proprio']),start_pose=self.pose,held_objects=self.held_objects,keep_heading=keep_heading)
        self.last_check=result
        append(self.directory/'traversability.jsonl',{'step':self.current_step,'map_version':self.map_version,'path':np.asarray(path).tolist(),**result})
        return result

    def _exploration_velocity(self, path, full_report):
        """Agent search only: bounded motion with explicitly retained unknown evidence."""
        pose=self.navigation_pose
        def stop(event, reason):
            append(self.directory/'exploration_decisions.jsonl',{'step':self.current_step,'event':event,'reason':reason,
                'pose':pose.tolist(),'command':self.command,'traversability':full_report,'physically_verified':False})
            self.event=event;self.command=None;self.persist();return np.zeros(3)
        if self.held_objects:
            return stop('traversability_unknown','Exploration requires visually empty hands')
        chain = bool(self.command.get('resample_exploration'))
        joints=np.asarray(self.last_obs['proprio'])[np.r_[3:11,30:38,57:61]]
        if chain and 'exploration_chain_start_step' not in self.command:
            self.command.update(exploration_chain_start_step=self.current_step,
                exploration_chain_origin=pose.tolist(),exploration_chain_q=joints.tolist(),
                exploration_chain_travelled_m=0.,exploration_segment_id=0)
        if chain:
            start=self.command['exploration_chain_origin']
            yaw_error=math.atan2(math.sin(pose[2]-start[2]),math.cos(pose[2]-start[2]))
            if (self.current_step-self.command['exploration_chain_start_step']>=240
                    or abs(yaw_error)>.05
                    or np.max(np.abs(joints-np.asarray(self.command['exploration_chain_q'])))>.03):
                return stop('navigation_observation_required','Exploration chain control-time, heading or posture bound reached')
        if 'exploration_origin' not in self.command:
            aim=np.asarray(path[1])-pose[:2]
            distance=float(np.linalg.norm(aim))
            if distance<1e-8:return stop('navigation_observation_required','No nonzero exploration segment')
            self.command.update(exploration_origin=pose[:2].tolist(),exploration_start_step=self.current_step,
                exploration_goal=(pose[:2]+aim*min(.04/distance,1.)).tolist(),
                exploration_start_map_version=self.map_version)
        origin=np.asarray(self.command['exploration_origin'])
        goal=np.asarray(self.command['exploration_goal']);delta=goal-pose[:2]
        if (self.current_step-self.command['exploration_start_step']>=30
                or np.linalg.norm(pose[:2]-origin)>=.04 or np.linalg.norm(delta)<.005):
            if not chain:
                return stop('navigation_observation_required','Bounded exploration ended; observe and ask agent again')
            if self.map_version<=self.command['exploration_start_map_version']:
                append(self.directory/'exploration_decisions.jsonl',{'step':self.current_step,
                    'event':'exploration_waiting_fresh_metric_map','pose':pose.tolist(),
                    'segment_id':self.command['exploration_segment_id'],'map_version':self.map_version,
                    'segment_start_map_version':self.command['exploration_start_map_version'],
                    'physically_verified':False})
                self.event='exploration_resampling'
                return np.zeros(3)
            travelled=self.command['exploration_chain_travelled_m']+float(np.linalg.norm(pose[:2]-origin))
            segment_id=self.command['exploration_segment_id']+1
            if travelled>=.245 or segment_id>=8:
                return stop('navigation_observation_required','Exploration chain distance or segment bound reached')
            full_report=self.check_path(path,keep_heading=True)
            if getattr(self,'clearance_enabled',True) and full_report['status'] not in ('clear','unknown'):
                return stop('traversability_'+full_report['status'],'Fresh metric map rejects remaining search path')
            aim=np.asarray(path[1])-pose[:2];distance=float(np.linalg.norm(aim))
            if distance<1e-8:
                return stop('navigation_observation_required','No remaining exploration segment')
            self.command.update(exploration_origin=pose[:2].tolist(),exploration_start_step=self.current_step,
                exploration_goal=(pose[:2]+aim*min(min(.04,.25-travelled)/distance,1.)).tolist(),
                exploration_start_map_version=self.map_version,exploration_chain_travelled_m=travelled,
                exploration_segment_id=segment_id)
            origin=pose[:2].copy();goal=np.asarray(self.command['exploration_goal']);delta=goal-pose[:2]
        if chain and self.command['exploration_chain_travelled_m']+float(np.linalg.norm(pose[:2]-origin))>=.25:
            return stop('navigation_observation_required','Exploration chain cumulative estimated distance reached')
        safe,_=self.grid.navigable()
        probes=pose[:2]+np.linspace(0,1,10)[:,None]*delta
        cells=self.grid.cells(probes)
        if not self.grid.inside(cells).all() or not safe[cells[:,1],cells[:,0]].all():
            return stop('traversability_unknown','Short exploration segment lacks 2D footprint clearance')
        report=self.check_path([pose[:2].tolist(),goal.tolist()],keep_heading=True)
        if getattr(self,'clearance_enabled',True) and report['status'] not in ('clear','unknown'):
            return stop('traversability_'+report['status'],'Short exploration swept volume rejected')
        if report['status']=='unknown' and (not np.isfinite(report.get('unknown_volume_m3',np.inf))
                or report.get('unknown_volume_m3',np.inf)>.06):
            return stop('traversability_unknown','New unknown swept volume exceeds 0.06 cubic metres')
        c,s=math.cos(pose[2]),math.sin(pose[2])
        local=np.array([[c,s],[-s,c]])@delta
        xy=local*(.04/max(float(np.linalg.norm(local)),1e-9))
        append(self.directory/'exploration_decisions.jsonl',{'step':self.current_step,'event':'bounded_unknown_exploration',
            'pose':pose.tolist(),'short_goal':goal.tolist(),'velocity':[*xy,0.],
            'resample_exploration':chain,'segment_id':self.command.get('exploration_segment_id',0),
            'segment_origin':origin.tolist(),'segment_start_step':self.command['exploration_start_step'],
            'segment_start_map_version':self.command['exploration_start_map_version'],
            'chain_start_step':self.command.get('exploration_chain_start_step',self.command['exploration_start_step']),
            'chain_travelled_before_segment_m':self.command.get('exploration_chain_travelled_m',0.),
            'map_version':self.map_version,'proprio_joints':joints.tolist(),
            'traversability':report,'unknown_is_free':False,'physically_verified':False})
        self.event='bounded_unknown_exploration'
        return np.r_[xy,0.]

    def velocity(self,tolerance=.05):
        if self.command is None:return np.zeros(3)
        if getattr(self,'motion_backend','legacy')=='curobo':
            return self.curobo_navigation.velocity(self,tolerance)
        pose=self.navigation_pose
        if (getattr(self,'navigation_tracker','legacy')=='stable_holonomic'
                and not self.command.get('keep_heading',False)):
            q=np.asarray(self.last_obs['proprio'])
            previous_step=getattr(self,'_tracker_step',None)
            elapsed=(None if previous_step is None else
                     max(0.,(self.current_step-previous_step)/getattr(self,'simulation_hz',30.)))
            self._tracker_step=self.current_step
            tracked=self.path_tracker.step(self.grid,self.voxels,self.checker,
                pose=pose,proprio=q,goal=np.asarray(self.command['target'])[:2],
                map_version=self.map_version,held_objects=self.held_objects,
                localization_ok=self.tracking_status=='ok',tolerance=tolerance,
                heading_mode=self.command.get('heading_mode'),goal_yaw=self.command.get('goal_yaw'),
                elapsed_seconds=elapsed,
                **({} if getattr(self,'clearance_enabled',True) else {'clearance_enabled':False}))
            self.command['resolved_target']=tracked.get('goal')
            self.command['goal_adjustment']=tracked.get('goal_adjustment')
            self.path=tracked['route'];self.last_check=tracked['traversability']
            log={key:value for key,value in tracked.items() if key not in ('proprio','route')}
            log['proprio_joints']={'trunk':q[57:61].tolist(),'left':q[3:11].tolist(),
                'right':q[30:38].tolist(),'left_fingers':q[26:28].tolist(),'right_fingers':q[53:55].tolist()}
            log['proprio_base_velocity']=q[:3].tolist()
            if getattr(self,'record_step_logs',True) or tracked['status']!='moving':
                append(self.directory/'path_tracking.jsonl',{'step':self.current_step,
                    'navigation_tracker':self.navigation_tracker,**log})
            local=tracked['checked_path']
            if self.last_check is not None and getattr(self,'record_step_logs',True):
                append(self.directory/'traversability.jsonl',{'step':self.current_step,
                    'map_version':self.map_version,'path':local,'checked_path':local,
                    'keep_heading':tracked['keep_heading'],'check_scope':'stable_holonomic_local_motion',**self.last_check})
            status=tracked['status']
            if status=='moving':return np.asarray(tracked['velocity'],float)
            if status in ('arrived','unreachable','localization_unavailable'):
                self.event=status
            elif (getattr(self,'clearance_enabled',True) and self.last_check is not None
                    and len(local)>=2 and tracked['keep_heading']):
                proposal_started=time.perf_counter()
                native_path=navigation_path_to_base(local,self.pose,getattr(self,'reference_offset_xy',np.zeros(2)))
                proposal=self.checker.choose_posture(self.voxels,native_path,q,start_pose=self.pose,
                    held_objects=self.held_objects,keep_heading=True)
                append(self.directory/'path_tracking.jsonl',{'step':self.current_step,
                    'navigation_tracker':self.navigation_tracker,'event':'local_posture_proposal',
                    'map_version':self.map_version,'pose':pose.tolist(),'checked_path':local,
                    'keep_heading':True,'status':proposal['status'],
                    'check_seconds':time.perf_counter()-proposal_started,'velocity':[0.,0.,0.]})
                self.last_check=proposal
                append(self.directory/'traversability.jsonl',{'step':self.current_step,
                    'map_version':self.map_version,'path':local,'checked_path':local,
                    'keep_heading':True,'check_scope':'stable_holonomic_local_posture_proposal',**proposal})
                if proposal['status']=='clear' and proposal.get('posture_actions'):
                    self.posture_actions=proposal['posture_actions'];self.event='posture_required'
                else:
                    failure=proposal['status'] if proposal['status']!='clear' else status
                    self.event='traversability_'+failure
            else:self.event='traversability_'+status
            self.command=None;self.persist();return np.zeros(3)
        if self.tracking_status!='ok':self.event='localization_unavailable';self.command=None;self.persist();return np.zeros(3)
        requested_target=np.asarray(self.command['target'])[:2]
        safe,clearance=self.grid.navigable()
        target=self.grid.resolve_navigation_goal(pose[:2],requested_target,safe=safe)
        if target is None:
            self.event='unreachable';self.command=None;self.persist();return np.zeros(3)
        self.command['resolved_target']=target.tolist()
        adjustment_distance=float(np.linalg.norm(target-requested_target))
        adjusted=adjustment_distance>1e-9
        self.command['goal_adjustment']=(dict(requested_goal=requested_target.tolist(),
            resolved_goal=target.tolist(),distance_m=adjustment_distance,search_radius_m=1.)
            if adjusted else None)
        delta=target-pose[:2]
        inside_search_radius=not adjusted or np.linalg.norm(requested_target-pose[:2])<=1.+1e-9
        if np.linalg.norm(delta)<tolerance and inside_search_radius:
            self.event='arrived';self.command=None;self.persist();return np.zeros(3)
        keep_heading=bool(self.command.get('keep_heading'))
        path=[pose[:2].tolist(),target.tolist()] if keep_heading else self.grid.path(pose,target,max_snap=.5)
        if path is None:self.event='unreachable';self.command=None;self.persist();return np.zeros(3)
        path=[pose[:2].tolist(), *np.asarray(path)[1:].tolist()]
        if len(path)<2:path.append(target.tolist())
        self.path=np.asarray(path).tolist()
        if not getattr(self,'clearance_enabled',True) and keep_heading:
            from mobilerua.planning.navigation.common.path_tracking import segment_is_safe
            if not segment_is_safe(self.grid,safe,pose[:2],target):
                self.event='unreachable';self.command=None;self.persist();return np.zeros(3)
        if getattr(self,'clearance_enabled',True) and not getattr(self,'ignore_unknown',False) and 'exploration_origin' in self.command:
            return self._exploration_velocity(path,self.last_check)
        q=np.asarray(self.last_obs['proprio']);version=(self.map_version,tuple(pose),tuple(q[np.r_[3:11,30:38,57:61]]),
            tuple(np.asarray(path).ravel()),json.dumps(self.held_objects,sort_keys=True),keep_heading)
        if version!=self.check_version:
            result=self.check_path(path,keep_heading=keep_heading)
            if getattr(self,'clearance_enabled',True) and result['status']!='clear':
                if not getattr(self,'ignore_unknown',False) and result['status']=='unknown' and self.command.get('allow_unknown_exploration') and not keep_heading:
                    return self._exploration_velocity(path,result)
                proposal=self.check_path(path,choose=True,keep_heading=keep_heading)
                if proposal['status']=='clear' and proposal.get('posture_actions'):
                    self.posture_actions=proposal['posture_actions'];self.event='posture_required'
                else:self.event='traversability_'+proposal['status']
                self.command=None;self.persist();return np.zeros(3)
            self.check_version=version
        if keep_heading:
            c,s=math.cos(pose[2]),math.sin(pose[2])
            local=np.array([[c,s],[-s,c]])@delta
            xy=local*min(.7,.10/max(float(np.linalg.norm(local)),1e-9))
            return np.r_[xy,0.]
        # Execute the same turn-then-straight geometry checked above.
        aim=np.asarray(path)[1]-pose[:2]
        yaw=pose[2];heading=math.atan2(aim[1],aim[0])
        error=math.atan2(math.sin(heading-yaw),math.cos(heading-yaw))
        if abs(error)>.04:
            return base_velocity([0.,0.,float(np.clip(error*.7,-.18,.18))],getattr(self,'reference_offset_xy',np.zeros(2)))
        speed=min(.16,float(np.linalg.norm(aim))*.7)
        endpoint=pose[:2]+np.array([math.cos(yaw),math.sin(yaw)])*max(.02,speed/30.)
        if not getattr(self,'clearance_enabled',True):
            from mobilerua.planning.navigation.common.path_tracking import segment_is_safe
            if not segment_is_safe(self.grid,safe,pose[:2],endpoint):
                self.event='unreachable';self.command=None;self.persist();return np.zeros(3)
        local=self.check_path([pose[:2].tolist(),endpoint.tolist()])
        if getattr(self,'clearance_enabled',True) and local['status']!='clear':
            self.event='traversability_'+local['status'];self.command=None;self.persist();return np.zeros(3)
        return np.array([speed,0.,0.])
