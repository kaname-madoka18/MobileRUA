"""Agent selects navigation or sensor-only Python Task Code in the real B1K loop."""
from __future__ import annotations
from mobilerua.robots.r1_pro.base_frame import map_from_base

import hashlib
import json
import math
from pathlib import Path
import time
import traceback

import cv2
import numpy as np
from PIL import Image

from mobilerua.transport.b1k.files import write_json
from mobilerua.runtime.b1k.support.common import append, now
from mobilerua.envs.b1k.control.controller import Policy as MotionController
from mobilerua.planning.navigation.navigation import matrix
from mobilerua.planning.navigation.common.navigation_reference import navigation_pose
from mobilerua.perception.mapping.common.semantics import SemanticMap
from mobilerua.manipulation.b1k.torso_height_gate import TorsoHeightGate
from mobilerua.perception.b1k.common.self_masking import write_grounding_image


FAILURE_EVENTS = {'manipulation_blocked', 'blocked', 'unreachable', 'command_rejected',
                  'localization_unavailable', 'curobo_unavailable', 'navigation_interval', 'posture_required'}


def failed_event(event):
    return event in FAILURE_EVENTS or event.startswith('traversability_')


class Policy(MotionController):
    def __init__(self, directory, task, **kwargs):
        self.config = json.loads((Path(directory) / 'run_config.json').read_text())
        if self.config.get('velocity_geometry_probe',False) and (
                self.config.get('purpose')!='infrastructure_probe' or task!='turning_on_radio'):
            raise ValueError('Velocity geometry calibration is restricted to radio infrastructure probes')
        write_json(Path(directory)/'operation_trial_policy.json',{
            'effective_policy':self._operation_trial_policy(),'purpose':self.config.get('purpose'),
            'source':'explicit run_config' if 'operation_trial_policy' in self.config else 'default by purpose in frozen policy source',
            'unperturbed_candidates_count_for_robustness':False})
        super().__init__(directory, task, **kwargs)

    def _navigation_contract(self):
        policy = self.config.get('navigation_unknown_policy', 'strict')
        contract = {
            'navigation_unknown_policy': policy,
            'base_yaw_rate_source':self.config.get('base_yaw_rate_source','base_qvel'),
            'navigation_self_filter': self.config.get('navigation_self_filter', 'endpoint_only'),
            'torso_height_rule': {'enabled': self.config.get('torso_height_rule_enabled', False),
                'startup_reference': 'Public home(both): exact half-height upright torso and symmetric relaxed arms, preserving waist yaw and grippers; measured completion required; bounded failure permits recovery.',
                'floor_pickup': 'Declare floor_pickup=true for floor-object manipulation. Minimum lowering discards the old program and requires fresh agent wrist images/contact points. Measured FK and joint stability, known occupied and held-envelope checks are mandatory. After minimum planning failure only, a fresh preparation_only program may use posture(torso_height_recovery=True,requires_clearance=True) with each joint delta<=.025rad to recover orientation; retry minimum and obtain fresh wrists before contact.'},
            'local_posture': 'Standard local manipulation posture(trunk=...,left/right=...) uses current wrist RGB-D and public joint tracking in small segments; requires_clearance is optional here and mandatory for automatic navigation posture. Optional strict check never turns unknown into free. This does not waive target three-view confirmation, object-navigation checks or robustness perturbation certification.',
            'bounded_posture': 'Only preparation_only Task Code may explicitly request posture(requires_clearance=True,allow_unknown_posture_step=True). Occupied still blocks. With empty hands, unknown<=0.01m3, each joint delta<=0.02rad (prefer0.018), total<=0.04rad, every FK capsule endpoint motion<=0.02m: execute one step for<=30 controls, then stop entire generator for fresh agent assessment. Uncertainty remains, no robustness success. All fields must be present; do not assume old frozen episodes support this.',
            'search_unknown': 'Only search to a supplied frontier can use fixed-posture empty-hand exploration. Each segment <=0.04m/30 control steps at 0.04m/s and <=0.06m3 new unknown swept volume. It stops between segments until a fresh accepted VGGT map, then rechecks the remaining 3D path. Whole decision <=0.25m cumulative estimated travel/240 controls/8 segments, then agent. Unknown remains unknown, not physically verified. Object navigation and operation perturbations require clear.',
        }
        if policy == 'known_occupied_only':
            contract.update(
                local_posture='Local posture uses current wrist RGB-D and public joint tracking in small segments. requires_clearance is optional locally and mandatory for automatic navigation posture. Clearance checks known occupied voxels; unknown voxels do not reject posture. Joint limits, valid held envelopes and tracking remain required.',
                bounded_posture='Legacy strict-only unknown-volume opt-in is unnecessary in known_occupied_only. Unknown does not impose .01m3, .02rad or 30-step exception limits. Standard joint limits, tracking and known-occupied collision checks remain; preparation is not robustness success.',
                search_unknown='Agent selects a supplied frontier. known_occupied_only permits unknown cells for search and object navigation without legacy 4cm/25cm, unknown-volume, empty-hand-only or resampling-segment limits. Known occupied collisions and unsupported inputs still stop. Valid geometry and held envelopes remain required. Unknown remains unknown; clear means no known occupied hit, not physical verification.',
                clearance_meaning='No known occupied voxel intersected the checked sweep; unknown is not observed free and physically_verified remains false. Do not refuse navigation solely for unknown voxels. Real perturbation displacement/yaw and same-version five consecutive successes remain required for certification.')
        if self.config.get('navigation_async', False):
            contract.update(
                model_scheduling='VGGT and floor detection run asynchronously. Pending alone is not localization failure. Geometry and semantic receipts keep their original capture timestamps; current controller does not wait for them. If no valid geometry exists yet, observe or wait a control window to allow completed work to be applied.',
                asynchronous_head='Current head RGB has no same-frame metric head depth in async mode. Its depth is explicitly zero/unavailable; use current standard wrist RGB-D for local contact. Original VGGT head depth belongs only to the archived completed capture.',
                path_tracking='stable_holonomic prefers forward travel; reverse travel requires explicit reverse mode. Short or explicit held-heading moves remain omnidirectional. Actual held twists are checked, including simultaneous translation and yaw.')
        contract['three_dimensional_clearance_enabled'] = self.config.get('three_dimensional_clearance_enabled', True)
        if not contract['three_dimensional_clearance_enabled']:
            contract.update(
                clearance_meaning='disabled: no 3D environment or held-envelope sweep; not checked, not clear, physically_verified=false. 2D footprint A* constraints remain.',
                local_posture='3D requires_clearance checks are disabled even when requested. Joint limits, measured tracking and local wrist RGB-D remain required.',
                bounded_posture='No 3D unknown/occupied gate or bounded-unknown exception in this mode. Preparation is not manipulation success.',
                search_unknown='Select a supplied frontier; 2D footprint A* remains. No 3D sweep or 3D-based automatic posture proposal. Valid localization and three-view object confirmation remain.',
                path_tracking='Forward/reverse heading preference retains omnidirectional adjustments; actual held-twist XY rollouts retain 2D footprint constraints. 3D environment sweeps are disabled.')
            contract['torso_height_rule']['floor_pickup'] = 'Declare floor_pickup=true; minimum lowering discards old programs and requires fresh wrist images. Measured FK, joint limits and stability remain mandatory; 3D environment/held sweeps are disabled. Failed-minimum recovery still uses fresh preparation_only small posture steps and explicit recovery flag. Real same-version five perturbation successes are still required for certification.'
        if self.config.get('navigation_geometry_source','vggt')=='gt_depth':
            contract.update(navigation_geometry_source='GT_depth_original with paired sensor K',
                pose_source='VGGT relative cameras + public FK + interval base velocity; no global pose',
                model_scheduling='GT depth/K and body mask belong to the frozen capture. VGGT relative pose and GroundingPI object detection remain asynchronous. No floor scale detector is needed for GT metric geometry.',
                asynchronous_head='GT is authorized only for archived navigation/semantic geometry. Local contact still uses current standard wrist RGB-D; the current local head depth remains unavailable.')
        if self.config.get('local_head_geometry_source')=='gt_depth_current':
            contract['asynchronous_head']='Same-frame current GT head depth and paired sensor K are available to local pure-code contact; age=0 and source=GT_current. Async archived map captures are separate. Standard current wrist RGB-D also remains available.'
        if self.config.get('localization_backend')=='orbslam3_rgbd':
            contract.update(pose_source='ORB-SLAM3 RGB-D + same-capture public camera FK; no global pose',
                model_scheduling='Persistent native ORB tracks frozen RGB-D captures asynchronously at 2 Hz. Public measured velocity interpolates between visual fixes. Lost tracking stops navigation and turns.',
                map_consistency='After ORB pose optimization reproject fused historical occupied/free evidence with its corrected capture pose; retain capture history and object identities. A new atlas map alone clears geometry and rejects old-epoch goals.')
        if self.config.get('motion_backend')=='curobo':
            contract.update(motion_backend='cuRobo V2: native MPC, motion planning, self/world collision constraints',
                position_arrival='Chassis-centre XY error <0.05 m; final yaw error <0.04 rad.',
                clearance_meaning='cuRobo checks the full public robot sphere model and observed held envelopes against historical depth occupancy. Extra padding and legacy BEV inflation are zero. Unknown is not observed free; physically_verified=false.',
                path_tracking='CUDA grid route provides long-distance guidance. cuRobo MPC controls local motion and checks the actual held native body twist. Forward preference and explicit reverse/sideways commands remain.',
                local_posture='cuRobo validates the bounded joint command against self/world collisions. Reach, pick and place use native cuRobo trajectory planning; simulator grasp/toggle effects remain separate interfaces.')
        return contract

    def reset(self):
        self.close_images()
        super().reset()
        self.semantic = SemanticMap(self.nav.voxels,
            depth_label='GT' if self.config.get('navigation_geometry_source','vggt')=='gt_depth' else 'VGGT')
        self._semantic_geometry_revision=getattr(self.nav,'geometry_revision',0)
        self._semantic_map_epoch=getattr(self.nav,'map_epoch',0)
        self.registry = None
        self.context = None
        self.pending_grounding = {}
        self.last_capture_step = -30
        self.last_semantic_step = -30
        self._bev_image_cache = self._bev_png_cache = self._published_bev_images = None
        self._image_encoding_cache = None
        self.agent_index = 0
        self.program = self.pending_program = self.last_program = None
        self.program_result = None
        self.jitter = None
        self.motion_result = None
        self.done = False
        self.finalizing = False
        self.history = []
        self.expected_result = None
        self.inspect_target = None
        self.held_input_evidence = None
        self.cautious_posture = None
        self.last_posture_check = None
        self.torso_gate = TorsoHeightGate(self.kin, self.config)
        from mobilerua.sim.b1k.startup_home import StartupHome
        self.startup_home = StartupHome()
        self.height_plan_path = None
        if not self.config.get('primitive_agent', False) and (
                self.config.get('human_in_loop', False) or self.config.get('subagent_rollout', False)):
            raise ValueError('Legacy human_in_loop and subagent_rollout modes are removed; use primitive_agent')
        self.human = None
        self.rollout_control = None

    def _height_log(self, obs, event):
        if (event=='measured_control' and self.torso_gate.active
                and not self.config.get('record_step_logs',True)):return
        append(self.directory / 'torso_height_events.jsonl', {
            'step': self.t, 'event': event,
            'proprio': np.asarray(obs['proprio']).tolist(),
            'map_version': getattr(self.nav, 'map_version', None),
            'plan_path': getattr(self, 'height_plan_path', None),
            **self.torso_gate.report(obs['proprio'])})

    def _begin_height(self, obs, mode, reason, *, lean_forward_degrees=None):
        # References / generator state predate the new camera pose and cannot resume.
        displaced = self.program or self.pending_program
        if displaced is not None:
            append(self.directory / 'torso_height_events.jsonl', {'step': self.t,
                'event': 'program_cancelled_for_height', 'program': displaced.name,
                'physical_success': False, 'reason': reason})
        self.program = self.pending_program = self.last_program = None
        self.program_result = None
        self.queue = []
        self.current = None
        self.jitter = None
        self.context._reference_cameras = {}
        q = np.asarray(obs['proprio'], float)
        self.trunk_target = q[57:61].copy()
        self.arm_targets = {'left': q[3:11].copy(), 'right': q[30:38].copy()}
        self.position_command = np.r_[q[57:61], q[3:11], q[30:38]].copy()
        self.hold_initialized = True
        options = {}
        if lean_forward_degrees is not None:
            options['lean_forward_degrees'] = lean_forward_degrees
        self.torso_gate.start(q, mode, **options)
        self.phase = 'torso_height_failed' if self.torso_gate.state == 'failed' else 'torso_height_lowering'
        plans = self.directory / 'torso_height_plans'
        plans.mkdir(exist_ok=True)
        sequence = 0
        while True:
            path = plans / f'step_{self.t:09d}_{mode}_{sequence:03d}.json'
            if not path.exists():
                break
            sequence += 1
        saved_plan = dict(self.torso_gate.plan, final_joint_target=self.torso_gate.final_target.tolist(),
                          step=self.t, mode=mode, initial_proprio=q.tolist())
        write_json(path, saved_plan)
        self.height_plan_path = str(path.relative_to(self.directory))
        self._height_log(obs, reason)
        write_json(self.directory / ('torso_height_' + mode + '_plan.json'), saved_plan)

    def _height_tick(self, obs):
        gate = self.torso_gate
        q = np.asarray(obs['proprio'], float)
        if gate.state == 'pending':
            self._begin_height(obs, 'half', 'startup_before_visual_reference')
        if not self.hold_initialized:
            self.trunk_target = q[57:61].copy()
            self.arm_targets = {'left': q[3:11].copy(), 'right': q[30:38].copy()}
            self.hold_initialized = True
        elapsed = self.advance_clock(obs, mapping=gate.mode != 'half')
        if gate.mode != 'half':
            self._semantic_tick(obs)
        version = getattr(self.nav, 'map_version', None)
        if getattr(gate, '_map_version', None) != version:
            gate.checked = False
            gate._map_version = version
        prior_check = getattr(gate, 'last_check', None)
        posture = gate.advance(q, self.nav.voxels, self.nav.pose, self.nav.held_objects, elapsed_steps=elapsed)
        if getattr(gate, 'last_check', None) is not prior_check:
            append(self.directory / 'torso_height_clearance.jsonl', {'step': self.t,
                'map_version': version, 'held_objects': self.nav.held_objects, **gate.last_check})
        if posture is not None:
            self.trunk_target = np.asarray(posture['trunk'], float)
            self.arm_targets = {a: np.asarray(posture[a], float) for a in ('left', 'right')}
        self._height_log(obs, 'measured_control')
        if gate.state == 'failed':
            self.queue = []; self.current = None
            self.trunk_target = q[57:61].copy()
            self.arm_targets = {'left': q[3:11].copy(), 'right': q[30:38].copy()}
            self.position_command = np.r_[q[57:61], q[3:11], q[30:38]].copy()
            self.phase = 'torso_height_failed'
        elif gate.state == 'ready':
            self.queue = []; self.current = None
            self.phase = 'torso_height_observation_required'
        return self.bounded_action(obs, self.hold(obs))

    def _height_command_gate(self, obs, command):
        gate = getattr(self, 'torso_gate', None)
        if gate is None or not gate.enabled:
            return False
        if gate.state == 'pending':
            self._begin_height(obs, 'half', 'startup_command_guard')
            super().set_command(obs, {'action': 'wait', 'steps': 1})
            return True
        action = command.get('action')
        q = np.asarray(obs['proprio'], float)
        floor = command.get('floor_pickup') is True
        if action in ('pick', 'reach'):
            point = self.target_point(obs, command)
            floor = floor or float(point[2]) <= .30
        closing = action == 'gripper' and (command.get('width', .05) < .025 or command.get('value', 1.) < 0)
        if closing:
            arm = command.get('arm', 'right')
            p = self.kin.eef_fk(arm, q[57:61], q[3:11] if arm == 'left' else q[30:38])[:3, 3]
            floor = floor or float(p[2]) <= .30
        gate.floor_intent = gate.floor_intent or floor
        if (gate.state == 'failed' and gate.mode == 'minimum' and action == 'posture'
                and command.get('torso_height_recovery') is True):
            if self.program is None or not self.program.preparation_only or command.get('requires_clearance') is not True:
                raise ValueError('Height recovery requires a fresh preparation-only program and clearance')
            for key, sl in (('trunk', slice(57,61)), ('left', slice(3,11)), ('right', slice(30,38))):
                if key in command and np.max(np.abs(np.asarray(command[key])-q[sl])) > .0250001:
                    raise ValueError('Height recovery joint segment exceeds .025rad')
            self._height_log(obs, 'checked_recovery_preparation_requested')
            return False
        relevant = action in ('posture', 'reach', 'pick', 'sequence') or closing
        if gate.floor_intent and relevant:
            if not gate.at_minimum(q):
                self._begin_height(obs, 'minimum', 'floor_command_discarded_for_fresh_observation')
                super().set_command(obs, {'action': 'wait', 'steps': 1})
                return True
            if action == 'posture' and 'trunk' in command:
                predicted = q.copy(); predicted[57:61] = command['trunk']
                if (abs(gate.height(predicted)-gate.minimum_target) > .005
                        or np.max(np.abs(predicted[57:61]-gate.final_target[:4])) > .003):
                    raise ValueError('Floor pickup preparation must retain measured minimum torso height and posture')
        return False

    def _capture(self, obs):
        grounding_enabled = self.config.get('grounding_enabled', True)
        if self.config.get('navigation_async', False):
            for capture in self.nav.drain_completed_captures():
                step = int(capture['step'])
                if step <= self.last_capture_step:
                    continue
                self.last_capture_step = step
                if not grounding_enabled:
                    continue  # Drain geometry receipts even while detection is disabled.
                self._publish_capture(capture['obs'], step, capture['depth'],
                    capture['intrinsic'], capture['confidence'],
                    capture['map_from_base'], capture['map_from_camera'],
                    applied_step=int(capture['applied_step']),
                    self_mask=capture.get('self_mask'),self_mask_metadata=capture.get('self_mask_metadata'))
            return
        if not grounding_enabled:
            return
        # Only the original VGGT capture may supply semantic map geometry.
        if self.nav.last_update != self.t or self.t == self.last_capture_step:
            return
        self.last_capture_step = self.t
        if self.nav.tracking_status != 'ok' or self.nav.depth is None:
            append(self.directory / 'perception_events.jsonl', {'step': self.t,
                   'status': 'capture_rejected', 'reason': 'VGGT geometry/metric scale unavailable'})
            return
        self._publish_capture(obs, self.t, self.nav.depth, self.nav.k,
            self.nav.confidence, map_from_base(self.nav,obs), self.nav.camera,
            applied_step=self.t,self_mask=getattr(self.nav,'capture_self_mask',None),
            self_mask_metadata=getattr(self.nav,'capture_self_mask_metadata',None))

    def _publish_capture(self, obs, step, depth, intrinsic, confidence,
                         map_from_base, map_from_camera, *, applied_step, self_mask=None, self_mask_metadata=None):
        capture = f'capture_{step:06d}'
        folder = self.directory / 'observations'
        folder.mkdir(exist_ok=True)
        packet = folder / (capture + '.npz')
        saved = dict(obs)
        if self_mask is not None:
            if np.asarray(self_mask).shape != np.asarray(depth).shape:
                raise ValueError('Capture self mask must align with original VGGT depth')
            saved['head_self_mask'] = np.asarray(self_mask, bool).copy()
        elif self.config.get('navigation_self_filter') == 'visual_raycast':
            raise ValueError('Required capture self mask missing before perception publication')
        saved['head_depth'] = depth
        saved['head_intrinsic'] = intrinsic
        saved['head_confidence'] = confidence
        is_gt=self.config.get('navigation_geometry_source','vggt')=='gt_depth'
        saved['head_depth_source'] = 'GT_depth_original' if is_gt else 'VGGT_original'
        saved['head_depth_age_steps'] = 0
        np.savez_compressed(packet, **saved)
        image_path = folder / f'{capture}_head.jpg'
        grounding_input={}
        if self.config.get('grounding_self_mask_white',False):
            if self_mask is None:raise ValueError('Grounding whitening requires the final capture self mask')
            if not image_path.is_file():
                Image.fromarray(np.asarray(obs['head_rgb'],np.uint8)).save(image_path,quality=95)
            grounding_image=folder/f'{capture}_grounding.png'
            whitening=write_grounding_image(image_path,self_mask,grounding_image)
            grounding_input=dict(grounding_image=str(grounding_image.relative_to(self.directory)),
                grounding_image_preparation=dict(whitening,self_mask=self_mask_metadata,
                    original_image=str(image_path.relative_to(self.directory))))
        key = capture + '_head'
        request = {'id': key, 'capture_id': capture, 'camera': 'head',
                   'step': step, 'sim_time': max(0, step - 1) / 30, 'created_utc': now(),
                   'geometry_applied_step': applied_step,
                   'self_mask': self_mask_metadata,
                   'geometry_application_delay_steps': applied_step - step,
                   'image': str(image_path.relative_to(self.directory)),
                   'rgbd': str(packet.relative_to(self.directory)),
                   'intrinsic': np.asarray(intrinsic).tolist(), 'map_from_camera': np.asarray(map_from_camera).tolist(),
                   'map_from_base': np.asarray(map_from_base).tolist(), 'floor_id': 0,
                   'depth_source': 'GT_depth_original' if is_gt else 'VGGT_original',
                   'camera_parameter_source': 'GT sensor intrinsic_matrix + public FK local anchor' if is_gt else 'VGGT + public FK local anchor',
                   'vggt_prediction': str((self.directory / 'vggt' / f'vggt_{step:09d}.npz').relative_to(self.directory)),
                   'categories': self.config['categories'][self.task], **grounding_input}
        if is_gt:
            archived_gt=self.directory/'gt_depth'/f'{capture}.npz'
            request['gt_depth_capture']=str(archived_gt.relative_to(self.directory)) if archived_gt.is_file() else None
            request['vggt_prediction_usage']='relative pose only; not map depth or K'
        write_json(self.directory / 'requests/perception' / (key + '.request.json'), request)
        self.pending_grounding[key] = request

    def _poll_perception(self):
        for key, request in list(self.pending_grounding.items()):
            response_path = self.directory / 'requests/perception' / (key + '.response.json')
            if not response_path.exists():
                continue
            response = json.loads(response_path.read_text())
            del self.pending_grounding[key]
            if response['status'] != 'completed':
                append(self.directory / 'perception_events.jsonl', {'step': self.t, 'request': key, **response})
                continue
            with np.load(self.directory / request['rgbd']) as packet:
                original = {name: packet[name] for name in packet.files}
            if request.get('self_mask') is not None and 'head_self_mask' not in original:
                raise ValueError('Perception packet lost same-capture self mask')
            transform = np.array(request['map_from_camera'])
            base = np.array(request['map_from_base'])
            def self_filter(points):
                local = (points - base[:3, 3]) @ base[:3, :3]
                return self.nav.self_points(local, original)
            changed = self.semantic.fuse(response['detections'], original[request['camera'] + '_depth'],
                                         np.array(request['intrinsic']), transform, request, self_filter,
                                         confidence=original['head_confidence'],
                                         pixel_mask=original.get('head_self_mask'))
            gate = getattr(self, 'torso_gate', None)
            if gate is not None and gate.active and gate.mode == 'minimum':
                # A completed semantic response can add measured occupied surfaces.
                # Recheck the current segment before issuing its next action.
                gate.checked = False
            for rejection in self.semantic.rejections:
                append(self.directory / 'semantic_rejections.jsonl', rejection)
            for object_id in changed:
                node = self.semantic.objects[object_id]
                self.nav.scene.observe(object_id, node['point'], self.t,
                                       detector='GroundingPI + VGGT semantic 3D voxels', semantic_label=node['label'],
                                       observation_ids=[item['id'] for item in node['observations']])
            if changed:
                self.nav._bev()
                self.nav.check_version=None
            append(self.directory / 'perception_events.jsonl', {'step': self.t, 'request': key,
                   'capture_step': request['step'], 'fusion_delay_sim_seconds': (self.t - request['step']) / 30,
                   'status': 'fused', 'objects': changed,'semantic_geometry_bev_refreshed':bool(changed)})

    def _semantic_tick(self, obs):
        revision=getattr(self.nav,'geometry_revision',0)
        epoch=getattr(self.nav,'map_epoch',0)
        if (revision!=getattr(self,'_semantic_geometry_revision',0)
                or epoch!=getattr(self,'_semantic_map_epoch',0)):
            if epoch==getattr(self,'_semantic_map_epoch',0):
                self.semantic.refresh_reprojected_support()
                for key,node in self.semantic.objects.items():
                    if key in self.nav.scene.objects:
                        self.nav.scene.objects[key]['point']=node['point']
            else:
                # A new local origin has no transform to the old semantic
                # coordinates. Bind the replacement reader and discard every
                # old target/reference, even when the NEW local map is valid.
                self.semantic=SemanticMap(self.nav.voxels,depth_label=self.semantic.depth_label)
                self.nav.scene.objects.clear()
                context=getattr(self,'context',None)
                if context is not None:
                    context.semantics=self.semantic;context.target_id=None;context.obs=None
                    context._reference_cameras={}
                self.program=self.pending_program=self.last_program=None
                self.program_result=self.jitter=None
                self._bev_image_cache=None
            self.pending_grounding.clear()
            self._semantic_geometry_revision=revision
            self._semantic_map_epoch=epoch
        self._poll_perception()
        self._capture(obs)
        if self.t - self.last_semantic_step < getattr(self.nav, 'capture_period_steps', 15):
            self._publish_bev_images()
            return
        self.last_semantic_step = self.t
        self.semantic.invalidate_cleared_geometry()
        self._write_semantic_snapshot()
        append(self.directory / 'semantic_updates.jsonl', {'step': self.t, 'sim_time': max(0, self.t - 1) / 30,
               'wall_utc': now(), 'update_index': self.semantic.update_index,
               'pending_detector_requests': len(self.pending_grounding),
               'objects': len(self.semantic.objects), 'source': self.nav.pose_source,
               'grounding_enabled': self.config.get('grounding_enabled', True),
               'nominal_update_hz': self.config.get('semantic_update_hz', 2.)})

    def _write_semantic_snapshot(self):
        human=bool(self.config.get('human_in_loop',False))
        raw_grid=getattr(self.nav,'raw_grid',self.nav.grid)
        if self.config.get('record_map_snapshots',not human):
            self.semantic.snapshot(self.directory,raw_grid,self.t)
        else:
            # This counter describes observed update ticks, not disk artifacts.
            self.semantic.update_index+=1
        self._publish_bev_images()

    def _publish_bev_images(self):
        if not self.config.get('human_in_loop',False) or self.config.get('record_video',False):
            images=self._bev_images()
            writer=getattr(self,'_bev_image_writer',None)
            if writer is not None and getattr(self,'_published_bev_images',None) is images and not writer.stats['last_error']:return
            from mobilerua.envs.b1k.recording.async_images import LatestImageWriter, ImagePacket, Picture, json_record, image_cache
            if writer is None:self._bev_image_writer=writer=LatestImageWriter(cache=image_cache(self))
            pictures=tuple(Picture.freeze(self.directory/(name+'.png'),image)
                for name,image in zip(('semantic_map','navigation_map'),images) if image is not None)
            metadata=dict(step=getattr(self,'t',None),map_version=getattr(self.nav,'map_version',None),
                map_epoch=getattr(self.nav,'map_epoch',0))
            if writer.offer(ImagePacket(getattr(self,'t',0),pictures,
                    commit=json_record(self.directory/'bev_publication.json',metadata))):
                self._published_bev_images=images

    def close_images(self):
        from mobilerua.perception.mapping.common.bev_images import close_live_bev
        stats=close_live_bev(self)
        if stats is not None:
            append(self.directory/'image_writer_events.jsonl',dict(kind='continuous_bev_closed',**stats))
        human=getattr(self,'human',None)
        if human is not None:human.close()

    def _bev_images(self):
        pose=navigation_pose(self.nav)
        raw=getattr(self.nav,'raw_grid',self.nav.grid)
        def grid_key(grid):
            return (id(grid),id(grid.grid),grid.updates,tuple(grid.origin),
                    grid.config.cells,grid.config.resolution)
        voxels=getattr(self.semantic,'voxels',None)
        stats=getattr(voxels,'total_stats',{})
        maps=(grid_key(raw),grid_key(self.nav.grid),getattr(self.nav,'map_version',None),
              getattr(self.nav,'map_epoch',0),getattr(self.nav,'geometry_revision',0),
              id(voxels),stats.get('updates'),stats.get('cleared'))
        key=(maps,self.semantic.render_revision,tuple(np.asarray(pose)),
             np.asarray(self.nav.path).tobytes(),self.config.get('dual_bev_enabled',False))
        cached=getattr(self,'_bev_image_cache',None)
        if cached is not None and cached[0]==key:return cached[1]
        began=time.perf_counter()
        if not self.config.get('dual_bev_enabled',False):
            result=(self.semantic.render(raw,pose,self.nav.path,cache_key=maps),None)
            result[0].flags.writeable=False
            self._bev_image_cache=((maps,self.semantic.render_revision,*key[2:]),result)
            self._last_bev_render_step=getattr(self,'t',None)
            self._last_bev_render_seconds=time.perf_counter()-began
            return result
        # One viewport from original observations; inflated map borders must
        # never zoom either view out to the full 64m map extent.
        view=self.semantic.viewport(raw,pose,size=720)
        result=(self.semantic.render(raw,pose,self.nav.path,view=view,cache_key=maps),
                self.semantic.render(self.nav.grid,pose,self.nav.path,view=view,navigation=True,cache_key=maps))
        for image in result:image.flags.writeable=False
        self._bev_image_cache=((maps,self.semantic.render_revision,*key[2:]),result)
        self._last_bev_render_step=getattr(self,'t',None)
        self._last_bev_render_seconds=time.perf_counter()-began
        return result

    def _perception_barrier(self, timeout_seconds=15.):
        if self.config.get('navigation_async', False):
            self._poll_perception()
            report = {'step': self.t, 'status': 'asynchronous_no_wait',
                'waited_seconds': 0., 'pending_current': [key for key, request in
                    self.pending_grounding.items() if request['step'] == self.t],
                'pending_total': len(self.pending_grounding)}
            self.perception_barrier = report
            append(self.directory / 'perception_barriers.jsonl', report)
            return report
        began = time.monotonic()
        def current():
            return [key for key, request in self.pending_grounding.items()
                    if request['step'] == self.t and request['camera'] == 'head']
        initial = current()
        while current():
            self._poll_perception()
            if not current() or time.monotonic()-began >= timeout_seconds:
                break
            time.sleep(min(.05, max(0., timeout_seconds-(time.monotonic()-began))))
        remaining = current()
        report = {'step': self.t, 'status': 'timeout' if remaining else ('completed' if initial else 'no_current_request'),
                  'waited_seconds': time.monotonic()-began, 'pending_current': remaining,
                  'pending_total': len(self.pending_grounding)}
        self.semantic.invalidate_cleared_geometry()
        self._write_semantic_snapshot()
        self.perception_barrier = report
        append(self.directory / 'perception_barriers.jsonl', report)
        return report

    def finish(self, event='arrived', details=None):
        command = self.current
        cautious=getattr(self,'cautious_posture',None)
        if cautious and command and command.get('cautious_unknown_step') and event=='arrived':
            event='posture_observation_required'
        super().finish(event, details)
        if command is not None and self.current is command and self.phase in ('navigation','turn'):
            return  # Native collision recovery kept this motion alive.
        self.motion_result = {'event': event, 'details': details, 'command': command, 'step': self.t}
        if failed_event(event):
            self.queue = []
            if self.program is not None or self.pending_program is not None:
                self._abort_program(event)
        if cautious and command and command.get('cautious_unknown_step'):
            actual=np.asarray(self.nav.last_obs['proprio'])
            append(self.directory/'cautious_posture_steps.jsonl',{'stage':'finished','step':self.t,
                'event':event,'before_proprio':cautious['proprio'],'after_proprio':actual.tolist(),
                'requested_posture':cautious['posture'],'bounds':cautious['bounds'],'physically_verified':False})
            if self.program is not None:
                self.last_program,self.program=self.program,None
                self.program_result={'status':'paused_for_observation','physical_completed':False,'step':self.t,
                    'reason':'One bounded posture step ended; remaining program requires a new agent assessment',
                    'motion':self.motion_result}
            self.queue=[];self.cautious_posture=None
        if getattr(self, 'human', None) is not None:
            self.human.finished(self, command, event, details)
        elif command and command.get('agent_arrow_goal'):
            if command['action'] == 'navigate' and event == 'arrived':
                self.queue = [{'action': 'turn', 'target_yaw': command['agent_arrow_goal']['yaw'],
                    'agent_arrow_goal': command['agent_arrow_goal'], 'source': 'agent',
                    'reason': 'absolute arrow heading after successful navigation'}]
            else:
                self.queue = []

    def _abort_program(self, reason):
        candidate = self.pending_program or self.program
        if candidate is None:
            return
        if self.pending_program is not None and self.jitter is not None:
            self.jitter.update(status=reason, perturbation_valid=False)
            if 'origin_pose' in self.jitter:
                origin = np.asarray(self.jitter['origin_pose'])
                dyaw = self.nav.pose[2] - origin[2]
                self.jitter.update(actual_offset=(navigation_pose(self.nav)[:2]-origin[:2]).tolist(),
                    final_pose=navigation_pose(self.nav).tolist(), actual_yaw_delta=math.atan2(math.sin(dyaw), math.cos(dyaw)))
            write_json(self.directory / 'perturbations' / (candidate.id + '.json'), self.jitter)
        self.last_program = candidate
        self.program = self.pending_program = None
        self.program_result = {'status': 'failed', 'physical_completed': False,
                               'step': self.t, 'reason': reason, 'motion': self.motion_result}
        write_json(self.directory / 'last_program_result.json', self.program_result)

    def _operation_trial_policy(self):
        default=('attempt_checked_microperturbation_else_unperturbed_candidate'
                 if self.config.get('purpose')=='main_evaluation' else 'required_checked_microperturbation')
        value=self.config.get('operation_trial_policy',default)
        if value not in ('attempt_checked_microperturbation_else_unperturbed_candidate','required_checked_microperturbation'):
            raise ValueError('Unknown operation trial policy')
        # Independent robustness verification always requires an actual perturbation.
        if self.config.get('purpose')=='operation_verification':return 'required_checked_microperturbation'
        return value

    def _start_jitter(self, program, obs):
        if program.preparation_only:
            self.jitter = {'status': 'preparation_only', 'perturbation_valid': False,
                           'reason': 'View/posture setup is recorded separately from task manipulation'}
            self.program = program
            return self._advance_program(obs)
        rng = np.random.default_rng(int(self.config['episode_seed']) + self.agent_index * 79)
        tracking_status = getattr(self.nav, 'tracking_status', 'ok')
        if tracking_status == 'ok':
            safe, _ = self.nav.grid.navigable()
        # A planned perturbation also needs executable navigation. A local
        # wrist program must not be stranded behind an impossible preflight.
        for _ in range(40 if tracking_status == 'ok' else 0):
            offset = rng.uniform(-.085, .085, 2)
            if np.linalg.norm(offset) < .035:
                continue
            target = navigation_pose(self.nav)[:2] + offset
            cell = self.nav.grid.cells(target)
            if not self.nav.grid.inside(cell) or not safe[cell[1], cell[0]]:
                continue
            path = self.nav.grid.path(navigation_pose(self.nav), target, max_snap=.12)
            if path is None:
                continue
            enabled = getattr(self.nav, 'clearance_enabled', True)
            checked = (self.nav.check_path([navigation_pose(self.nav)[:2].tolist(), target.tolist()], keep_heading=True)
                       if enabled else {'status': 'disabled', 'physically_verified': False})
            if enabled and checked['status'] != 'clear':
                continue
            self.pending_program = program
            self.jitter = {'seed': int(self.config['episode_seed']) + self.agent_index * 79,
                           'origin_pose': navigation_pose(self.nav).tolist(), 'requested_offset': offset.tolist(),
                           'status': 'executing', 'perturbation_valid': False, 'clearance': checked}
            return {'action': 'navigate', 'point_map': [*target, 0.], 'standoff': 0.,
                    'tolerance': .018, 'max_steps': 180, 'keep_heading': True,
                    'reason': ('small checked constant-heading physical robustness perturbation' if enabled else 'physical constant-heading perturbation; 3D check disabled, 2D constraints retained')}
        if self._operation_trial_policy()=='attempt_checked_microperturbation_else_unperturbed_candidate':
            self.jitter={'status':'unperturbed_candidate','perturbation_valid':False,
                'reason':('No checked perturbation available; ordinary task candidate at unchanged pose; excluded from robustness certification'
                          if tracking_status == 'ok' else
                          f'Navigation localization unavailable ({tracking_status}); no perturbation attempted; local wrist candidate at unchanged pose; excluded from robustness certification'),
                'navigation_tracking_status':tracking_status,
                'operation_trial_policy':self._operation_trial_policy(),'origin_pose':navigation_pose(self.nav).tolist()}
            write_json(self.directory/'perturbations'/(program.id+'.json'),self.jitter)
            append(self.directory/'unperturbed_candidates.jsonl',{'step':self.t,'program_id':program.id,**self.jitter})
            self.program,self.pending_program=program,None
            return self._advance_program(obs)
        self.jitter = {'status': 'no_reachable_perturbation', 'perturbation_valid': False,
                       'navigation_tracking_status': tracking_status,
                       'reason': 'No checked executable physical perturbation available'}
        self.pending_program = program
        self._abort_program('no_reachable_perturbation')
        return {'action': 'wait', 'steps': 1, 'reason': 'operation not executed: no checked physical perturbation'}

    def _advance_program(self, obs):
        try:
            return self.program.next(obs, self.motion_result)
        except StopIteration:
            self.program_result = {'status': 'completed', 'physical_completed': True,
                                   'step': self.t, 'last_motion': self.motion_result}
        except Exception as error:
            self.program_result = {'status': 'failed', 'physical_completed': False,
                                   'step': self.t, 'error': f'{type(error).__name__}: {error}'}
        self.last_program, self.program = self.program, None
        write_json(self.directory / 'last_program_result.json', self.program_result)
        return {'action': 'wait', 'steps': 1, 'reason': 'return a control step before agent verifies the operation'}

    def _snapshot(self, obs, event, details):
        folder = self.directory / 'agent' / f'{self.agent_index:04d}'
        images = self._write_input_images(obs, folder)
        return self._input_state(obs, event, details, images)

    def _write_input_images(self, obs, folder):
        began=time.perf_counter()
        folder.mkdir(parents=True, exist_ok=True)
        images = []
        cameras=('head',) if self.config.get('human_in_loop',False) else ('head','left_wrist','right_wrist')
        for camera in cameras:
            path = folder / (camera + '.jpg')
            Image.fromarray(np.asarray(obs[camera + '_rgb'], np.uint8)).save(path, quality=95)
            images.append({'id': 'current_' + camera, 'path': str(path.relative_to(self.directory))})
        from mobilerua.perception.mapping.common.bev_images import write_images
        image,navigation = write_images(self,folder)
        path = folder / 'semantic_map.png'
        images.append({'id': 'current_semantic_map', 'path': str(path.relative_to(self.directory))})
        if navigation is not None:
            path=folder/'navigation_map.png'
            images.append({'id':'current_navigation_map','path':str(path.relative_to(self.directory))})
        self._last_input_image_step=getattr(self,'t',None)
        self._last_input_image_seconds=time.perf_counter()-began
        return images

    def _input_state(self, obs, event, details, images):
        # Shared sensor input construction; human frames never touch agent indexes or files.
        if self.config.get('human_in_loop',False):
            return self._human_input_state(obs,event,details,images)
        images = list(images)
        categories = [value.lower() for value in self.config['categories'][self.task]]
        def evidence_priority(node):
            category_rank = next((index for index, query in enumerate(categories)
                                  if query in node['label'] or node['label'] in query), len(categories))
            rejected = node.get('confirmation') is not None and not node['confirmation']['confirmed']
            return (node['id'] != self.inspect_target, not node['valid_geometry'], rejected, category_rank,
                    np.linalg.norm(np.asarray(node['point'])[:2] - self.nav.pose[:2]))
        candidates = sorted(self.semantic.objects.values(), key=evidence_priority)[:6]
        api_mode = self.config.get('agent_transport') == 'responses_api'
        confirmation_candidates = []
        for node in candidates:
            if api_mode:
                confirmation_candidates.append({'object_id': node['id'], 'label': node['label'],
                                                'observations': node['observations']})
                continue
            for observation in node['observations']:
                images.append({'id': observation['id'], 'path': observation['image'],
                               'object_id': node['id'], 'box': observation['box'],
                               'capture_step': observation['step'], 'camera': observation['camera']})
        state = {'task': self.task, 'goal': self.config['goals'][self.task],
                 'event': event, 'details': details, 'step': self.t, 'video_time_seconds': max(0, self.t - 1) / 30,
                 'rollout_terminal': self.finalizing,
                 'torso_height_rule': self.torso_gate.report(obs['proprio']) if getattr(self, 'torso_gate', None) is not None and self.torso_gate.enabled else {'enabled': False},
                 'three_dimensional_clearance_enabled': getattr(self.nav, 'clearance_enabled', True),
                 'navigation_unknown_policy': self.config.get('navigation_unknown_policy', 'strict'),
                 'navigation_self_filter': self.config.get('navigation_self_filter', 'endpoint_only'),
                 'self_mask': getattr(self.nav, 'capture_self_mask_metadata', None),
                 'pose': navigation_pose(self.nav).tolist(), 'base_link_pose':self.nav.pose.tolist(),
                 'navigation_reference':getattr(self.nav,'navigation_reference','base_link'),
                 'proprio': np.asarray(obs['proprio']).tolist(),
                 'localization': {'status': self.nav.tracking_status,
                     'source': self.nav.pose_source,
                     'backend':getattr(self.nav,'localization_backend','vggt'),
                     'map_epoch':getattr(self.nav,'map_epoch',0),
                     'reference_step': self.nav.reference_step, 'metadata': self.nav.localization},
                 'traversability': self.nav.last_check, 'posture_actions': self.nav.posture_actions,
                 'last_posture_check':getattr(self,'last_posture_check',None),
                 'held_objects': self.nav.held_objects, 'perception_barrier': getattr(self, 'perception_barrier', None),
                 'depth_sources': {'head': obs.get('head_depth_source'), 'head_age_steps': obs.get('head_depth_age_steps'),
                                  'left_wrist': 'standard wrist RGB-D local manipulation only',
                                  'right_wrist': 'standard wrist RGB-D local manipulation only'},
                 'previous_action': {'expected_result': self.expected_result, 'actual_feedback': self.motion_result},
                 'scene_graph': self.semantic.json(), 'frontiers': self.nav.grid.frontiers(navigation_pose(self.nav), []),
                 'verified_interfaces': self.registry.catalog(self.config['source_digest']),
                 'previous_operation': None if self.last_program is None else {
                     'id': self.last_program.id, 'name': self.last_program.name,
                     'python_code': self.last_program.source, 'result': self.program_result, 'perturbation': self.jitter},
                 'history': self.history[-8:],
                 'action_contract': {'trunk_proprio': '57:61', 'left_arm_proprio': '3:11',
                     'operation_trial_policy': self._operation_trial_policy(),
                     **self._navigation_contract(),
                     'right_arm_proprio': '30:38', 'left_fingers': '26:28', 'right_fingers': '53:55',
                     'action': '27 floats: base[0:3], trunk[3:7], left[7:15], left_finger_efforts[15:17], right[17:25], right_finger_efforts[25:27]',
                     'reference_point': 'ctx.reference_point([u,v], camera) uses this decision image before any perturbation; wrists use standard RGB-D, head requires fresh original VGGT and otherwise rejects',
                     'held_objects': 'First same-step wait may declare all held envelopes [{arm,center:EEF-local metres,radius:positive metres}] or [] for visually empty hands; held_evidence_ids must cite current_head/current_left_wrist/current_right_wrist in this request',
                     'base_frame': 'x forward, y left, z up; map frame anchored at episode start'},
                 'images': [item for item in images if item['id'] in ('current_head', 'current_semantic_map')] if api_mode else images}
        if api_mode:
            state['confirmation_candidates'] = confirmation_candidates
            state['action_contract']['held_objects'] = ('First same-step wait may declare held envelopes only when clearly visible in current_head; '
                'otherwise keep prior state or mark uncertain. API has no wrist images; do not cite them.')
        if self.config.get('agent_decision_contract') == 'pixel_arrow_skill_v1':
            state.update(decision_contract='pixel_arrow_skill_v1', skills=self.config.get('agent_skills', []),
                viewport={**self.semantic.viewport(self.nav.grid, navigation_pose(self.nav), size=720),
                          'step': self.t, 'map_version': self.nav.map_version,
                          'map_epoch':getattr(self.nav,'map_epoch',0)})
        return state

    def request(self, obs, event, details=None):
        raise RuntimeError('Legacy non-primitive request() is removed; use PrimitivePolicy')

    def _station(self, target):
        if getattr(self.nav,'projection_mode','legacy_full_height')=='base_only':
            return self._station_base_only(target)
        point = np.asarray(target['point'])[:2]
        safe, _ = self.nav.grid.navigable()
        candidates = []
        for radius_priority, radius in enumerate((.85, .70, 1., 1.15)):
            for angle in np.linspace(-math.pi, math.pi, 32, endpoint=False):
                location = point + radius * np.array([math.cos(angle), math.sin(angle)])
                cell = self.nav.grid.cells(location)
                if not self.nav.grid.inside(cell) or not safe[cell[1], cell[0]]:
                    continue
                candidates.append((radius_priority, float(np.linalg.norm(location - self.nav.pose[:2])), location))
        # Rank geometry before rotating repeated choices; never promote unknown.
        history = getattr(self, '_station_history', {})
        key = str(target.get('id', target.get('label', 'target')))
        used = history.setdefault(key, {})
        reports, eligible = [], []
        for priority, distance, location in sorted(candidates, key=lambda item: item[:2])[:24]:
            path = self.nav.grid.path(navigation_pose(self.nav), location, max_snap=.12)
            record = {'location': location.tolist(), 'radius_priority': priority,
                      'distance_m': distance, 'status': 'no_2d_path'}
            if path is not None:
                enabled = getattr(self.nav, 'clearance_enabled', True)
                checked = (self.nav.checker.choose_posture(
                    self.nav.voxels, path, np.asarray(self.nav.last_obs['proprio']),
                    start_pose=self.nav.pose, held_objects=self.nav.held_objects) if enabled
                    else {'status': 'disabled', 'physically_verified': False})
                record.update(status=checked['status'], check=checked,
                              path=np.asarray(path).tolist())
                if not enabled or checked['status'] in ('clear', 'unknown'):
                    station_key = tuple(np.round(location, 3))
                    eligible.append((0 if not enabled or checked['status'] == 'clear' else 1,
                                     used.get(station_key, 0), priority, distance,
                                     location, station_key, record))
            reports.append(record)
        selected = min(eligible, key=lambda item: item[:4]) if eligible else None
        reason = ('no_candidate_without_known_blockage_or_unsupported_geometry' if selected is None
                  else ('three_dimensional_clear_preferred' if selected[0] == 0
                        else 'unknown_retained_for_navigator_recheck_not_motion_authorization'))
        if selected is not None and not getattr(self.nav, 'clearance_enabled', True):
            reason = 'two_dimensional_path_available; three_dimensional_check_disabled'
        audit = {'step': self.t, 'target_id': target.get('id'),
                 'selected': None if selected is None else selected[4].tolist(),
                 'status': None if selected is None else selected[6]['status'],
                 'reason': reason, 'physically_verified': False, 'candidates': reports}
        self.last_station_selection = audit
        append(self.directory / 'approach_stations.jsonl', audit)
        if selected is None:
            raise ValueError('Confirmed object has no nonblocked supported approach station')
        used[selected[5]] = used.get(selected[5], 0) + 1
        self._station_history = history
        return selected[4].tolist()

    def _station_base_only(self, target):
        point=np.asarray(target['point']);safe,_=self.nav.grid.navigable()
        reachable=self.nav.grid.reachable_mask(navigation_pose(self.nav),safe)
        radii=(.55,.65,.75,.85,1.,1.15) if point[2]<=.30 else (.60,.70,.85,1.,1.15)
        history=getattr(self,'_station_history',{});used=history.setdefault(str(target['id']),{})
        candidates=[];reports=[]
        for priority,radius in enumerate(radii):
            for angle in np.linspace(-math.pi,math.pi,32,endpoint=False):
                location=point[:2]+radius*np.array([math.cos(angle),math.sin(angle)])
                cell=self.nav.grid.cells(location)
                ok=self.nav.grid.inside(cell) and reachable[cell[1],cell[0]]
                record={'location':location.tolist(),'radius_priority':priority,
                        'status':'reachable_2d_component' if ok else 'outside_start_2d_component'}
                reports.append(record)
                if ok:
                    station_key=tuple(np.round(location,3))
                    candidates.append((used.get(station_key,0),priority,float(np.linalg.norm(location-self.nav.pose[:2])),location,station_key,record))
        selected=None
        for item in sorted(candidates,key=lambda row:row[:3]):
            path=self.nav.grid.path(navigation_pose(self.nav),item[3],max_snap=.12)
            if path is not None:
                selected=item;item[5].update(status='disabled',path=path,
                    check={'status':'disabled','physically_verified':False});break
            item[5]['status']='no_executable_2d_path'
        audit={'step':self.t,'target_id':target['id'],'selected':None if selected is None else selected[3].tolist(),
               'status':None if selected is None else 'disabled','reason':'no_reachable_station_2d' if selected is None else 'base_2d_path_available; 3D disabled',
               'physically_verified':False,'candidates':reports}
        self.last_station_selection=audit;append(self.directory/'approach_stations.jsonl',audit)
        if selected is None:raise ValueError('No executable approach station in the current base-footprint 2D component')
        used[selected[4]]=used.get(selected[4],0)+1;self._station_history=history
        return selected[3].tolist()

    def _update_held(self, obs, command):
        evidence = getattr(self, 'held_input_evidence', None)
        ids = command.get('held_evidence_ids')
        if (command['action'] != 'wait' or evidence is None or evidence['step'] != self.t
                or self.program is None or self.program.id != evidence['request_id']
                or not isinstance(ids, list) or not ids or not all(isinstance(i, str) for i in ids)
                or not set(ids).issubset(evidence['ids'])):
            raise ValueError('Held update requires same-step current agent image evidence and wait command')
        objects = command['held_objects']
        if not isinstance(objects, list):
            raise ValueError('held_objects must be a complete list; [] explicitly confirms empty hands')
        clean = []
        for obj in objects:
            if not isinstance(obj, dict) or obj.get('arm') not in ('left', 'right'):
                raise ValueError('Held envelope requires left/right arm')
            center = np.asarray(obj.get('center', []), float)
            radius = float(obj.get('radius', -1))
            if center.shape != (3,) or not np.isfinite(center).all() or not np.isfinite(radius) or radius <= 0:
                raise ValueError('Held envelope requires finite EEF-local center and positive radius')
            clean.append({'arm': obj['arm'], 'center': center.tolist(), 'radius': radius})
        if len({o['arm'] for o in clean}) != len(clean):
            raise ValueError('Use one conservative held envelope per arm')
        append(self.directory / 'held_object_updates.jsonl', {'step': self.t, 'request_id': evidence['request_id'],
               'evidence_ids': ids, 'before': self.nav.held_objects, 'after': clean,
               'proprio': np.asarray(obs['proprio']).tolist(), 'source': 'Agent current-image assessment'})
        self.nav.held_objects = clean
        self.nav.check_version = None
        self.held_input_evidence = None  # An evidence declaration is consumed once.

    def set_command(self, obs, command):
        command=dict(command)
        command.pop('cautious_unknown_step',None)
        if 'held_objects' in command:
            self._update_held(obs, command)
        if self._height_command_gate(obs, command):
            return
        if command.get('requires_clearance') and command['action'] == 'posture' and not getattr(self.nav, 'clearance_enabled', True):
            checked = {'step': self.t, 'status': 'disabled', 'physically_verified': False}
            append(self.directory / 'posture_clearance.jsonl', checked)
            self.last_posture_check = checked
        if command.get('requires_clearance') and command['action'] == 'posture' and getattr(self.nav, 'clearance_enabled', True):
            posture = {key: command[key] for key in ('trunk', 'left', 'right') if key in command}
            checked = self.nav.checker.check_path(self.nav.voxels, [self.nav.pose[:2].tolist()],
                np.asarray(obs['proprio']), start_pose=self.nav.pose, posture=posture, held_objects=self.nav.held_objects)
            append(self.directory / 'posture_clearance.jsonl', {'step': self.t, **checked})
            self.last_posture_check={'step':self.t,**checked}
            if checked['status'] != 'clear':
                allowed=False
                if (self.config.get('navigation_unknown_policy', 'strict') != 'known_occupied_only'
                        and checked['status']=='unknown' and command.get('allow_unknown_posture_step') is True
                        and self.program is not None and self.program.preparation_only):
                    from mobilerua.manipulation.b1k.manipulation_clearance import assess_bounded_posture
                    bounds=assess_bounded_posture(self.nav.checker,np.asarray(obs['proprio']),self.nav.pose,
                        posture,self.nav.held_objects,checked)
                    append(self.directory/'cautious_posture_steps.jsonl',{'stage':'assessed','step':self.t,
                        'traversability':checked,**bounds})
                    allowed=bounds['allowed']
                    if allowed:
                        command['cautious_unknown_step']=True
                        self.cautious_posture={'proprio':np.asarray(obs['proprio']).tolist(),'posture':posture,'bounds':bounds}
                if not allowed:
                    requirement = ('Posture transition failed known-occupied clearance: '
                                   if self.config.get('navigation_unknown_policy', 'strict') == 'known_occupied_only'
                                   else 'Posture transition requires observed free 3D volume: ')
                    raise ValueError(requirement + checked['status'])
        if command['action'] in ('pick', 'gripper'):
            # Closing may hold an object. Until explicit visual envelope evidence exists,
            # block automatic posture/navigation while carrying unknown geometry.
            arm = command.get('arm', 'right')
            closing = command['action'] == 'pick' or command.get('value', 1.) < 0 or command.get('width', .05) < .025
            if closing:
                self.nav.held_objects = [item for item in self.nav.held_objects if item.get('arm') != arm] + [{'arm': arm}]
        if command['action'] == 'navigate' and command.get('posture_retry'):
            self.nav.last_command = -1e10
        super().set_command(obs, command)

    def _startup_home_tick(self, obs):
        startup=self.startup_home
        if startup.state=='pending':startup.start(self,obs)
        if startup.state=='running':
            try:
                action=MotionController.act(self,obs)
                startup.observe(self,obs)
            except (RuntimeError,ValueError,TimeoutError,OSError) as error:
                startup.finish(self,obs,False,'rejected',str(error))
                action=self.hold(obs)
        else:
            self.advance_clock(obs)
            action=self.hold(obs)
        # Navigation's upright gate remains the authority for SLAM updates.
        # Display the current map from the first control, including during Home.
        self._semantic_tick(obs)
        if not startup.active:action=self.bounded_action(obs,self.hold(obs))
        if self.human is not None:
            self.human.poll(self,obs,ready=False,wait_reason='startup_home')
            self.human.publish(self,obs)
        return action

    def act(self, obs):
        startup=getattr(self,'startup_home',None)
        if startup is not None and startup.active:
            return self._startup_home_tick(obs)
        gate = getattr(self, 'torso_gate', None)
        human = getattr(self, 'human', None)
        if human is not None:
            startup = gate is not None and gate.enabled and (gate.state == 'pending' or gate.active)
            human.poll(self, obs, ready=not startup, wait_reason='startup_prerequisite' if startup else None)
        if gate is not None and gate.enabled and gate.state == 'ready' and gate.mode == 'minimum':
            gate.at_minimum(obs['proprio'])  # Observe departures even during wait/navigation.
        if (gate is not None and gate.enabled and gate.state == 'minimum_invalidated'
                and gate.floor_intent and self.current is not None
                and self.current.get('action') in ('posture', 'reach', 'pick', 'gripper')):
            self._begin_height(obs, 'minimum', 'measured_minimum_departure_cancelled_old_motion')
        if gate is not None and gate.enabled and (gate.state == 'pending' or gate.active):
            action = self._height_tick(obs)
            if human is not None:
                human.publish(self, obs)
            return action
        try:
            action = super().act(obs)
        except ValueError as error:
            self.last_error = str(error)
            self.queue = []
            self.finish('command_rejected', {'reason': str(error)})
            action = self.bounded_action(obs, self.hold(obs))
        self._semantic_tick(obs)
        write_json(self.directory / 'policy_state.json', {'step': self.t, 'phase': self.phase,
                   'pose': self.nav.pose.tolist(), 'agent_calls': self.agent_index, 'done': self.done})
        if human is not None:
            human.publish(self, obs)
        rollout=getattr(self,'rollout_control',None)
        if rollout is not None:rollout.tick(self,obs)
        return action

    def finalize(self, obs):
        self.finalizing = True
        if getattr(self, 'human', None) is not None:
            self.advance_clock(obs, force=True)
            self.human.terminate(self)
            self.human.publish(self, obs, terminal=True)
            return
        gate = getattr(self, 'torso_gate', None)
        if (gate is not None and gate.enabled and gate.mode in (None, 'half')
                and (gate.state == 'pending' or gate.active)):
            self._height_log(obs, 'terminal_before_startup_prerequisite')
            return
        self.advance_clock(obs, force=True)
        if self.program is not None:
            self.last_program, self.program = self.program, None
            self.program_result = {'status': 'environment_terminal',
                                   'physical_completed': self.phase_t > 0,
                                   'step': self.t, 'last_motion': self.motion_result,
                                   'note': 'Environment ended execution; success still requires final visual evidence'}
        self.pending_program = None
        self.request(obs, 'rollout_terminal', {'execution_closed': True, 'no_further_actions': True})
