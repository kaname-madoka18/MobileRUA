"""Observed grasp candidates and evidence; all physical stages remain explicit."""
from uuid import uuid4
import numpy as np
from scipy.spatial.transform import Rotation
from mobilerua.robots.agibot_g1.model import ARMS,TCP,array
from mobilerua.manipulation.rab.grasp_geometry import pose_from_points,lift_evidence,release_evidence
from mobilerua.perception.rab.calibrated_rays import triangulate
from mobilerua.manipulation.rab.reachability import matches_failed_motion
from mobilerua.planning.rab.joints import LIFT_JOINT, PITCH_JOINT


class GraspTools:
    def __init__(self,executor):
        self.executor=executor
        self.session=executor.session

    def candidate(self,ident):
        candidate=self.session.state.get('grasp_candidates',{}).get(ident)
        if candidate is None:raise ValueError('Unknown grasp_id; request a current preview')
        return candidate

    def inspect_grasp(self,grasp_id):
        """Retrieve archived public evidence without refreshing its geometry."""
        candidate=self.candidate(grasp_id)
        return dict(candidate,actual_steps=0,
            measurement_is_current=candidate['observation_id']==self.session.state['observation_id'])

    def triangulate(self,camera_a,pixel_a,camera_b,pixel_b):
        from PIL import Image
        if camera_a==camera_b:raise ValueError('Choose two different current cameras')
        matrices=[]
        for camera,pixel in ((camera_a,pixel_a),(camera_b,pixel_b)):
            if camera not in ('head','left','right'):raise ValueError('Unknown camera')
            with Image.open(self.session.state['images'][camera])as image:w,h=image.size
            if len(pixel)!=2 or any(type(x)is not int for x in pixel)or not(0<=pixel[0]<h and 0<=pixel[1]<w):
                raise ValueError('Expected original-image integer row/col')
            matrices.extend([self.session.model.intrinsic(camera,w,h),
                self.session.model.camera(self.session.observation,camera),pixel])
        result=triangulate(*matrices)
        result.update(point_id=uuid4().hex,observation_id=self.session.state['observation_id'],frame='map',
            correspondences=[dict(camera=camera_a,pixel_rc=pixel_a),dict(camera=camera_b,pixel_rc=pixel_b)])
        self.session.state.setdefault('observed_points',{})[result['point_id']]=result
        self.session.record()
        return result

    def record_reference(self,grasp_id,point_id):
        """Bind an object feature and measured hand pose to the same public frame."""
        c=self.candidate(grasp_id)
        point=self.point(None,None,'head',point_id)
        pose=self.session.model.fk(self.session.observation,TCP[c['arm']])
        c['lift_reference']=dict(point=point,tcp_pose=pose.tolist(),
            observation_id=self.session.state['observation_id'])
        c.update(grasp_verified=None,stage='reference_recorded')
        self.session.record()
        return dict(grasp_id=grasp_id,**c['lift_reference'],actual_steps=0,
            next_step='Explicitly close if needed, make a short lift, then identify the SAME local object feature. This records evidence only.')

    def before_open(self,arm):
        affected=[]
        for c in self.session.state.get('grasp_candidates',{}).values():
            if c['arm']!=arm:continue
            for key in ('closure','lift_reference','release_probe'):
                c.pop(key,None)
            c.update(grasp_verified=None,released=None,stage='opening',
                release=dict(opened=False,observation_id=self.session.state['observation_id']))
            affected.append(c)
        return affected

    def after_open(self,affected,result):
        for c in affected:
            c.update(opening=result,stage='opened_unverified',
                release=dict(opened=bool(result.get('reached')),observation_id=self.session.state['observation_id']))
        if affected:self.session.record()

    def point(self,row,col,camera,point_id):
        if point_id is None:
            raise ValueError('Supply a current point_id from RGB geometry or calibrated triangulation')
        if row is not None or col is not None:raise ValueError('Supply point_id without ambiguous pixel arguments')
        value=self.session.state.get('observed_points',{}).get(point_id)
        if value is None or value['observation_id']!=self.session.state['observation_id']:
            raise ValueError('Unknown or stale observed point_id')
        if not value.get('correspondences')and value.get('geometry_kind')!='rgb_object_surface':
            raise ValueError('Grasp evidence requires an object feature, not a support-plane intersection')
        return value

    def gripper_pose(self,finger_points,approach_point,arm='right'):
        axes=self.session.model.calibration.get('tool_axes',{})
        if axes and any(a['dominant_closing_axis']!=0 or a['approach_axis']!=2 for a in axes.values()):
            raise ValueError('Public robot tool axes disagree with the G1 reference convention')
        transform,width=pose_from_points(finger_points,approach_point,approach_axis=2,closing_axis=0)
        target=self.session.model.contact_target(self.session.observation,arm,transform[:3,3],transform[:3,:3])
        return dict(xyz=target['tcp_xyz'],**target,quaternion=Rotation.from_matrix(transform[:3,:3]).as_quat().tolist(),
            reference_width_m=width,frame='map',tcp_convention='G1 TCP +Z approach, +X closing',
            observation_id=self.session.state['observation_id'],physical_grasp_verified=False)

    def preview(self,xyz,arm='left',quaternion=None,pregrasp_distance=.08,lift_distance=.1,
                object_point_id=None,alternatives=False,allow_body=False,path='auto'):
        primary=self._preview_pose(xyz,arm,quaternion,pregrasp_distance,lift_distance,
                                  object_point_id,allow_body,path)
        if not alternatives:return primary
        rotation=Rotation.from_quat(primary['quaternion']).as_matrix()
        reference=self.session.model.pad_geometry(self.session.observation,arm)
        center=np.asarray(primary['xyz'])+rotation@np.asarray(reference['pad_midpoint_tcp'])
        candidates=[primary]
        for body in ([True] if allow_body else [False,True]):
            for flipped in (False,True):
                if body==allow_body and not flipped:continue
                trial_rotation=rotation@np.diag([-1.,-1.,1.]) if flipped else rotation
                target=self.session.model.contact_target(self.session.observation,arm,center,trial_rotation)
                candidate=self._preview_pose(target['tcp_xyz'],arm,
                    Rotation.from_matrix(trial_rotation).as_quat().tolist(),pregrasp_distance,
                    lift_distance,object_point_id,body,path)
                candidate['orientation_source']='finger_swap_roll180' if flipped else 'requested'
                candidates.append(candidate)
        for candidate in candidates:candidate['contact_center_xyz']=center.tolist()
        candidates.sort(key=lambda c:(c['preview_status']!='feasible',c['failed_in_this_episode'],
                                      c['estimated_sim_seconds']))
        return dict(candidates[0],candidates=candidates,requested_grasp_id=primary['grasp_id'],
            recommended_grasp_id=candidates[0]['grasp_id'],
            selection='Choose a current feasible candidate, explicitly execute its waypoints and motion_options; reobserve after each motion.')

    def _preview_pose(self,xyz,arm,quaternion,pregrasp_distance,lift_distance,object_point_id,allow_body,path):
        if arm not in ARMS:raise ValueError('Expected left/right arm')
        if not .02<=pregrasp_distance<=.20 or not .03<=lift_distance<=.25:
            raise ValueError('Preview distances outside [0.02,0.20] approach / [0.03,0.25] lift metres')
        point=array(xyz,3,'map XYZ')
        observed=(self.point(None,None,'head',object_point_id)if object_point_id is not None else None)
        rotation=(self.session.model.fk(self.session.observation,TCP[arm])[:3,:3]if quaternion is None
                  else Rotation.from_quat(array(quaternion,4,'XYZW')).as_matrix())
        # A grasp candidate is one SE(3), as in the upstream candidate contract.
        # Free orientation at each waypoint invalidates its approach/closing axes.
        quaternion=Rotation.from_matrix(rotation).as_quat().tolist()
        pre=point-rotation[:,2]*pregrasp_distance
        lift=point+np.array([0.,0.,lift_distance])
        waypoints=(pre,point,lift)
        goals=[self.executor.goal(p,arm,'map',quaternion,path,contact=i>0,allow_body=allow_body)
               for i,p in enumerate(waypoints)]
        reply=self.executor.plan(goals[0],preview_goals=goals)
        candidate=dict(grasp_id=uuid4().hex,arm=arm,xyz=point.tolist(),pregrasp_xyz=pre.tolist(),
            lift_xyz=lift.tolist(),quaternion=quaternion,frame='map',preview_status=reply['status'],
            observation_id=self.session.state['observation_id'],stage='previewed',grasp_verified=None,
            motion_options=dict(path=path,allow_body=allow_body),failed_in_this_episode=False,
            estimated_sim_seconds=0.)
        stages=[]
        for label,position,plan in zip(('pregrasp','contact','lift'),waypoints,reply['stages']):
            stage={k:plan[k] for k in ('status','reason','failure_stage','failure_diagnostics','compute_seconds') if k in plan}
            stage.update(name=label,tcp_xyz=position.tolist())
            if plan['status']=='planned':
                targets=dict(zip(plan['joint_names'],plan['trajectory'][-1]))
                body={n:targets.get(n,self.session.observation['joints'][n]) for n in (LIFT_JOINT,PITCH_JOINT)}
                stage['joint_targets']=targets
                stage['estimated_sim_seconds']=max(0,len(plan['trajectory'])-1)*plan['dt']
                candidate['estimated_sim_seconds']+=stage['estimated_sim_seconds']
                stage['failed_in_this_episode']=any(matches_failed_motion(f,arm,position,
                    self.session.observation['base_state']['position_world_m'][:2],body,targets)
                    for f in self.session.state.get('failed_motion_poses',[]))
                candidate['failed_in_this_episode']|=stage['failed_in_this_episode']
            stages.append(stage)
        if observed is not None:candidate.update(before_object_point=observed)
        self.session.state.setdefault('grasp_candidates',{})[candidate['grasp_id']]=candidate
        self.session.record()
        return dict(candidate,actual_steps=0,kinematic_preview=True,collision_checking=True,
            collision_scope=reply.get('collision_scope','public_g1_arm_pair_primitives'),
            execution_requires_fresh_replan=True,stages=stages,
            evidence_workflow='After approach, locate the same local object feature in fresh RGB and call record_grasp_reference before closing. Then explicitly close, lift a short distance, and verify_grasp. If already holding without a baseline, record a fresh one before another short lift. For flexible material, track a local feature near the grip and inspect both pads for slip. Reobserve and replan after external object motion.')

    def before_close(self,ident,arm):
        c=self.candidate(ident)
        if c['arm']!=arm or c['preview_status']!='feasible':
            raise ValueError('Grasp candidate arm mismatch or approach/contact/lift preview rejected')
        actual=self.session.model.fk(self.session.observation,TCP[arm])[:3,3]
        error=float(np.linalg.norm(actual-c['xyz']))
        if error>.025:
            raise ValueError('Grasp alignment not reached; reobserve/replan before closing (TCP error %.4f m)'%error)
        if c.get('quaternion')is not None:
            rotation=self.session.model.fk(self.session.observation,TCP[arm])[:3,:3]
            target=Rotation.from_quat(c['quaternion']).as_matrix()
            if Rotation.from_matrix(target.T@rotation).magnitude()>.10:
                raise ValueError('Grasp orientation not reached; reobserve/replan before closing')
        # Opening to approach an object belongs to the previous closure cycle.
        # Alignment must pass before resetting evidence; archived tool/primitive
        # results retain every previous opening, closure and verification.
        for key in ('release','release_probe','release_evidence','released','closure',
                    'observed_point','verification_observation_id','evidence_source'):
            c.pop(key,None)
        c.update(stage='closing',grasp_verified=None,before_tcp=actual.tolist(),
                 close_observation_id=self.session.state['observation_id'])
        reference=c.get('lift_reference')
        if not reference or reference['observation_id']!=self.session.state['observation_id']:
            c.pop('lift_reference',None)
            point=c.get('before_object_point',{})
            if point.get('observation_id')==self.session.state['observation_id']:
                c['lift_reference']=dict(point=point,
                    tcp_pose=self.session.model.fk(self.session.observation,TCP[arm]).tolist(),
                    observation_id=self.session.state['observation_id'])
        self.session.record()

    def verify(self,grasp_id,row=None,col=None,camera='head',point_id=None):
        c=self.candidate(grasp_id)
        if 'before_tcp'not in c:raise ValueError('No recorded closure for this grasp')
        if c.get('release'):raise ValueError('This grasp has already been opened')
        point=self.point(row,col,camera,point_id)
        pose=self.session.model.fk(self.session.observation,TCP[c['arm']])
        reference=c.get('lift_reference')
        if reference is None:
            c.update(grasp_verified=None,stage='lift_unverified',
                reason='Object and hand have no synchronized baseline. Call record_grasp_reference with a current object feature, then explicitly make a short lift and verify again.',
                verification_observation_id=self.session.state['observation_id'],observed_point=point)
            self.session.record()
            return dict(c)
        before=reference['point']['xyz'];before_pose=np.asarray(reference['tcp_pose'])
        evidence=lift_evidence(before,point['xyz'],before_pose[:3,3],pose[:3,3])
        attached=pose@np.linalg.inv(before_pose)@np.r_[before,1.]
        evidence.update(hand_frame_feature_error_m=float(np.linalg.norm(np.asarray(point['xyz'])-attached[:3])),
            baseline_observation_id=reference['observation_id'],bilateral_contact_verified=None,
            verification_scope='public visual feature lift; inspect local pad placement and slip before transport')
        c.pop('reason',None)
        c.update(evidence,stage='lift_verified'if evidence['grasp_verified']else'lift_not_verified',
            verification_observation_id=self.session.state['observation_id'],observed_point=point,
            evidence_source='agent-corresponded public RGB with metric geometry and measured FK')
        self.session.record()
        return dict(c)

    def verify_release(self,grasp_id,row=None,col=None,camera='head',point_id=None):
        c=self.candidate(grasp_id)
        release=c.get('release')
        if not release or not release.get('opened'):raise ValueError('Gripper opening not confirmed')
        point=self.point(row,col,camera,point_id)
        tcp=self.session.model.fk(self.session.observation,TCP[c['arm']])
        current=dict(point=point,tcp=tcp.tolist(),observation_id=self.session.state['observation_id'])
        previous=c.get('release_probe')
        if previous is None:
            evidence=dict(released=False,reason='Release baseline recorded; explicitly move the hand away, then identify the SAME object feature in a new observation')
        elif previous['observation_id']==current['observation_id']:
            raise ValueError('Release comparison requires a new observation after explicit hand departure')
        else:
            evidence=release_evidence(previous['point']['xyz'],point['xyz'],previous['tcp'],tcp)
        c.update(released=evidence['released'],release_probe=current,
            release_evidence=dict(**evidence,previous=previous,current=current),
            stage='release_verified'if evidence['released']else'release_unverified')
        self.session.record()
        return dict(c)
