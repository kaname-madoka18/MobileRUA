"""Object-centred, read-only interaction previews from public observations."""
import json
import math
from uuid import uuid4
import numpy as np
from scipy.spatial.transform import Rotation

from mobilerua.transport.rab.files import write_json
from mobilerua.perception.localization.rab.public_pose import map_from_base
from mobilerua.manipulation.rab.grasp import GraspTools
from mobilerua.planning.navigation.rab.controller import route, wrap
from mobilerua.perception.mapping.rab.explored_floor import navigation_packet
from mobilerua.planning.rab.kinematic import KinematicPlanner
from mobilerua.robots.agibot_g1.model import ARMS, TCP
from mobilerua.planning.rab.body import LIFT_JOINT, LIFT_TOLERANCE, lift_seconds
from mobilerua.planning.rab.joints import PITCH_JOINT, joint_plan, hand_motion_preview
from mobilerua.manipulation.rab.reachability import (
    at_stance, arm_span, reach_diagnostics, lift_heights, contact_rotations, body_pitches,
    matches_failed_motion)

MAX_FALLBACK_IK = 40


def candidate_rank(candidate):
    return (candidate['kinematic_status']!='planned', candidate['failed_in_this_episode'],
            not (candidate['current_stance'] and not candidate['requires_body_adjustment']),
            candidate['travel']['estimated_total_seconds'])


def travel_estimate(start, yaw, waypoints, final_yaw):
    """Optimistic controller time; report separately from model/network time."""
    distance = turns = 0.
    segments = 0
    for point in waypoints:
        delta = np.asarray(point)-start
        length = float(np.linalg.norm(delta))
        if length < 1e-8:
            continue
        heading = math.atan2(delta[1], delta[0])
        turn = wrap(heading-yaw)
        if abs(turn) > math.pi/2:
            turn = wrap(turn-math.copysign(math.pi, turn))
        distance += length
        turns += abs(turn)
        yaw += turn
        start = np.asarray(point)
        segments += 1
    if final_yaw is not None:turns += abs(wrap(final_yaw-yaw))
    return dict(distance_m=distance, turn_radians=turns,
                optimistic_sim_seconds=distance/.18+turns/.25+segments*1.5,
                model_and_network_seconds_included=False)


class InteractionTools:
    def __init__(self, executor):
        self.executor = executor
        self.session = executor.session

    def intent(self, description, mode, next_step):
        if mode not in ('touch', 'grasp', 'place', 'inspect'):
            raise ValueError('Expected touch/grasp/place/inspect intent')
        if not description.strip() or not next_step.strip():
            raise ValueError('Describe the observed object and the next intended step')
        value = dict(description=description, mode=mode, next_step=next_step,
                     observation_id=self.session.state['observation_id'],
                     source='agent interpretation of public instruction and images')
        self.session.state['interaction_intent'] = value
        self.session.record()
        return dict(value, actual_steps=0)

    def preview(self, point_id, description, mode='touch', arm=None):
        if arm is not None and arm not in ARMS:
            raise ValueError('Expected left/right arm or omit to compare both')
        if mode not in ('touch', 'grasp', 'place'):
            raise ValueError('Preview mode must be touch/grasp/place')
        # Reuse the existing current-observation object-point contract.
        point = GraspTools(self.executor).point(None, None, 'head', point_id)
        center = np.asarray(point['xyz'], float)
        observation = self.session.observation
        base = observation['base_state']
        start = np.asarray(base['position_world_m'][:2], float)
        yaw = float(base['yaw_world_unwrapped_rad'])
        packet = navigation_packet(self.session)
        failures = self.session.state.get('failed_motion_poses', [])
        retry = any(np.linalg.norm(np.asarray(f['tcp_xyz'])-center)<.20 for f in failures)
        poses = [(start, yaw, [])]
        if packet is not None:
            bearing = math.atan2(start[1]-center[1], start[0]-center[0])
            # Generic G1 stance samples relative to the observed surface point.
            for radius in (.45, .65):
                for offset in (0., math.pi/4, -math.pi/4):
                    angle = bearing+offset
                    xy = center[:2]+radius*np.array([math.cos(angle), math.sin(angle)])
                    heading = math.atan2(center[1]-xy[1], center[0]-xy[0])
                    try:
                        waypoints = route(packet, start, xy)
                    except ValueError:
                        continue
                    poses.append((xy, heading, waypoints))
        initial = self.session.run/'initial_targets.json'
        home = json.loads(initial.read_text()) if initial.exists() else {}
        planner = KinematicPlanner(self.session.model, self.session.state['contract']['joint_limits'], home)
        model = self.session.model
        limits = self.session.state['contract']['joint_limits']
        spans = {side: arm_span(model, side) for side in ([arm] if arm else ARMS)}
        references = {side: model.pad_geometry(observation, side) for side in spans}
        candidates = []
        def candidate(synthetic, xy, heading, waypoints, side, rotation, pad_index, orientation_source):
            reference = references[side]
            offset = (np.asarray(reference['pad_centers_tcp'])[pad_index] if mode == 'touch'
                      else np.asarray(reference['pad_midpoint_tcp']))
            tcp = center-rotation@offset
            base_state = synthetic['base_state']
            transform = map_from_base(base_state['position_world_m'], base_state['orientation_world_xyzw'])
            goal = dict(arm=side, target=(np.linalg.inv(transform)@np.r_[tcp,1.])[:3].tolist(),
                        quaternion=Rotation.from_matrix(transform[:3,:3].T@rotation).as_quat(scalar_first=True).tolist(),
                        path='joint', contact=True)
            height = float(synthetic['joints'][LIFT_JOINT])
            delta = height-float(observation['joints'][LIFT_JOINT])
            pitch = float(synthetic['joints'][PITCH_JOINT])
            pitch_delta = pitch-float(observation['joints'][PITCH_JOINT])
            travel = travel_estimate(start.copy(), yaw, waypoints, heading)
            travel['body_adjustment_seconds'] = max(lift_seconds(delta) if abs(delta)>LIFT_TOLERANCE else 0.,
                max(1.875*abs(pitch_delta)/.5,(5.774*abs(pitch_delta)/2.)**.5)+.5 if abs(pitch_delta)>.04 else 0.)
            data = dict(base_xy=np.asarray(xy).tolist(), base_yaw=heading,
                        current_stance=bool(np.linalg.norm(np.asarray(xy)-start)<1e-6 and abs(wrap(heading-yaw))<1e-6),
                        arm=side, tcp_xyz=tcp.tolist(), contact_center_xyz=center.tolist(),
                        quaternion_xyzw=Rotation.from_matrix(rotation).as_quat().tolist(),
                        contact_reference='finger_pad_'+str(pad_index) if mode=='touch' else 'pad_midpoint',
                        body_height_m=height, body_pitch_rad=pitch,
                        requires_body_adjustment=abs(delta)>LIFT_TOLERANCE or abs(pitch_delta)>.04,
                        requires_pitch_adjustment=abs(pitch_delta)>.04,
                        orientation_source=orientation_source, travel=travel,
                        reach=reach_diagnostics(model, synthetic, side, tcp, spans[side]))
            return data, synthetic, goal

        def solve(item):
            data, synthetic, goal = item
            # Exact link-length upper bound only; no padding or collision proxy.
            if data['reach']['reach_margin_m'] < -1e-9:
                planned = dict(status='unreachable', reason='Target exceeds shoulder-to-TCP link-length upper bound',
                               failure_stage='reach_geometry',
                               position_error_lower_bound_m=-data['reach']['reach_margin_m'])
            else:
                planned = planner.plan(synthetic, goal)
            data.update(kinematic_status=planned['status'], reason=planned.get('reason'))
            data['diagnostics'] = {key:planned[key] for key in (
                'failure_stage','position_error_m','orientation_error_rad','position_error_lower_bound_m',
                'compute_seconds') if key in planned}
            if planned['status']=='planned':
                data['solution_joint_positions'] = dict(zip(planned['joint_names'],planned['trajectory'][-1]))
                data['travel']['arm_motion_seconds'] = max(0,len(planned['trajectory'])-1)*planned['dt']+.5
            data['travel']['estimated_total_seconds'] = (data['travel']['optimistic_sim_seconds']
                +data['travel']['body_adjustment_seconds']+data['travel'].get('arm_motion_seconds',0.))
            data['failed_in_this_episode'] = any(matches_failed_motion(f,data['arm'],
                data['tcp_xyz'],data['base_xy'],
                {LIFT_JOINT:data['body_height_m'],PITCH_JOINT:data['body_pitch_rad']},
                data.get('solution_joint_positions')) for f in failures)
            return data

        # Preserve the existing ordering and targets whenever this search works.
        for index, (xy, heading, waypoints) in enumerate(poses):
            synthetic = at_stance(observation, xy, heading)
            for side in ([arm] if arm else ARMS):
                pose = model.fk(synthetic, TCP[side])
                reference = references[side]
                if mode == 'touch':
                    pads = np.asarray(reference['pad_centers_tcp'])
                    pad_index = int(np.argmin(np.linalg.norm(pads@pose[:3,:3].T+pose[:3,3]-center, axis=1)))
                else:
                    pad_index = None
                candidates.append(solve(candidate(synthetic,xy,heading,waypoints,side,pose[:3,:3],pad_index,'current')))
        candidates.sort(key=candidate_rank)
        search = dict(fallback_used=False, physical_retry=retry, fallback_ik_evaluations=0, search_budget_exhausted=False)
        current_feasible=any(c['kinematic_status']=='planned' and c['current_stance']
                             and not c['failed_in_this_episode'] for c in candidates)
        if mode=='touch' and (retry or not current_feasible):
            search['fallback_used'] = True
            search['reason']='physical_retry' if retry else 'search_current_stance_before_moving'
            # Extend around the observed point, retaining the same public-map rules.
            keys = {(round(float(x[0]),5),round(float(x[1]),5),round(h,5)) for x,h,_ in poses}
            if packet is not None:
                for radius in (.45,.55,.65):
                    for offset in (0.,math.pi/4,-math.pi/4,math.pi/2,-math.pi/2,3*math.pi/4,-3*math.pi/4,math.pi):
                        angle = bearing+offset
                        xy = center[:2]+radius*np.array([math.cos(angle),math.sin(angle)])
                        heading = math.atan2(center[1]-xy[1],center[0]-xy[0])
                        key = (round(float(xy[0]),5),round(float(xy[1]),5),round(heading,5))
                        if key in keys:continue
                        keys.add(key)
                        try:waypoints = route(packet,start,xy)
                        except ValueError:continue
                        poses.append((xy,heading,waypoints))
            pool = []
            rejected_geometry = 0
            body_poses = [(xy,heading,waypoints,pitch) for xy,heading,waypoints in poses
                          for pitch in body_pitches(observation,limits)]
            for xy,heading,waypoints,pitch in body_poses:
                stance = at_stance(observation,xy,heading,pitch=pitch)
                for side in spans:
                    for height in lift_heights(model,stance,center,side,limits,spans[side]):
                        synthetic = at_stance(observation,xy,heading,height,pitch)
                        pose = model.fk(synthetic,TCP[side])
                        shoulder = model.fk(synthetic,spans[side][0])[:3,3]
                        for label,rotation in contact_rotations(pose[:3,:3],shoulder,center):
                            for pad_index in (0,1):
                                item = candidate(synthetic,xy,heading,waypoints,side,rotation,pad_index,label)
                                data = item[0]
                                data['path'] = 'joint'
                                if data['reach']['reach_margin_m'] < -1e-9:
                                    rejected_geometry += 1
                                    continue
                                angle = float(Rotation.from_matrix(pose[:3,:3].T@rotation).magnitude())
                                cost = data['travel']['optimistic_sim_seconds']+data['travel']['body_adjustment_seconds']+angle/.8
                                pool.append((cost,item))
            pool.sort(key=lambda x:(not (x[1][0]['current_stance'] and not x[1][0]['requires_body_adjustment']),
                                    x[0],-x[1][0]['reach']['reach_margin_m']))
            tested = []
            for _,item in pool[:MAX_FALLBACK_IK]:
                tested.append(solve(item))
                search['fallback_ik_evaluations'] += 1
                if sum(c['kinematic_status']=='planned' and not c['failed_in_this_episode'] for c in tested)>=2:break
            search.update(valid_stances=len(poses),geometry_rejected=rejected_geometry, geometric_candidates=len(pool),
                          search_budget_exhausted=len(tested)==MAX_FALLBACK_IK and len(pool)>len(tested))
            candidates = sorted(tested+candidates, key=candidate_rank)[:12]
        feasible = [c for c in candidates if c['kinematic_status']=='planned' and not c['failed_in_this_episode']]
        selected = feasible[0] if feasible else None
        next_step = ('navigate_then_reobserve' if selected and not selected['current_stance'] else
                     'set_body_pose_then_reobserve' if selected and selected['requires_pitch_adjustment'] else
                     'set_body_height_then_reobserve' if selected and selected['requires_body_adjustment'] else
                     'contact_from_current_observation' if selected else 'reobserve_or_choose_another_target')
        value = dict(preview_id=uuid4().hex, observation_id=self.session.state['observation_id'],
                     point_id=point_id, description=description, mode=mode, actual_steps=0,
                     collision_checking=False, physical_contact_verified=False,
                     candidates=candidates, search=search, next_step=next_step,
                     requires_new_measurement_after_motion=True)
        if selected and selected['current_stance'] and selected['requires_body_adjustment']:
            body_plan=joint_plan(observation,{LIFT_JOINT:selected['body_height_m'],
                PITCH_JOINT:selected['body_pitch_rad']},limits,
                velocity_limits=model.calibration.get('joint_velocity_limits',{}))
            value['body_motion_preview']=hand_motion_preview(model,observation,body_plan)
        write_json(self.session.run/'interaction-previews'/(value['preview_id']+'.json'), value)
        self.session.state['interaction_preview'] = {k:v for k,v in value.items() if k!='candidates'}
        self.intent(description, mode, next_step)
        return value
