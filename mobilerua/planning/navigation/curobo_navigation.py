"""Long-range BEV guidance and native cuRobo local motion execution."""
from __future__ import annotations

import math
import time
import json
import numpy as np

from mobilerua.runtime.b1k.support.common import append
from mobilerua.planning.navigation.common.navigation_reference import shift_pose
from mobilerua.planning.navigation.common.heading_control import HeadingPreference, wrap_angle
from mobilerua.planning.b1k.curobo_robot import body_vector, with_body, navigation_posture
from mobilerua.robots.r1_pro.base_limits import navigation_limits


class CuRoboNavigation:
    def __init__(self, client):
        self.client = client
        self.scene_collision_cost_only=bool(getattr(client,'config',{}).get('navigation_physical_contact_stop',False))
        self.max_speed,self.max_yaw_rate=navigation_limits(getattr(client,'config',{}))
        self.last_result = None
        self._goal_key=None;self._goal=None;self._goal_adjustment=None
        self._route=None;self._route_key=None;self._progress=0.
        self._route_revision=None;self._route_posture=None;self._route_held=None
        self._heading=HeadingPreference();self.route_report=None
        self._execution_command=None
        self._route_generation=0
        self._body_route=None;self._body_index=0;self.body_target=None
        self._route_times=None
        self.recovery=None;self._retry_step=0;self._retry_count=0;self._retry_command=None
        self._turn_route=None;self._turn_key=None;self._turn_index=0;self._turn_retry_step=0
        self._turn_times=None
        self._contact_retreat_active=False
        self._route_future=None;self._plan_context=None;self._cancel_generation=0
        self._route_invalid=None;self._last_tracking=None;self._continuation_key=None
        self._yaw_command=None;self._default_goal_yaw=None
        self._terminal_heading_key=None
        self.torso_target=None;self.arms_target=None
        self._start_exclusion=None;self._start_epoch=None

    def _collision_fields(self,nav):
        capture=getattr(self.client,'navigation_start',None)
        if capture is None:return {}
        if self._start_exclusion is None or self._start_epoch!=nav.map_epoch:
            self._start_exclusion=capture(proprio=np.asarray(nav.last_obs['proprio']).tolist(),
                pose=nav.pose.tolist(),map_epoch=nav.map_epoch)
            self._start_epoch=nav.map_epoch
            if nav.record_step_logs:
                append(nav.directory/'curobo_navigation_starts.jsonl',dict(step=nav.current_step,
                    start_collision_exclusion=self._start_exclusion))
        return dict(start_collision_exclusion=self._start_exclusion)

    def _call(self,nav,operation,**fields):
        if self.scene_collision_cost_only and not fields.get('collision_cost_only',False):
            fields['scene_collision_cost_only']=True
        if not fields.get('collision_cost_only',False):fields.update(self._collision_fields(nav))
        return self.client.call(operation,**fields)

    def lock_torso(self,proprio):
        """Latch once per primitive; recovery, replanning and final turns retain it."""
        body=body_vector(proprio)
        if self.torso_target is None:self.torso_target=body[:4].copy()
        if self.arms_target is None:self.arms_target=body[4:].copy()
        return self.torso_target.copy()

    def recover(self,nav,reason,details=None):
        """Retain the caller's goal, stop, and retry outside this control tick."""
        self._route=None;self._body_route=None;self.body_target=None
        self._turn_route=None
        self._last_tracking=None;self._continuation_key=None
        if self.recovery is not None and nav.current_step<self._retry_step:
            nav.event='recovering';return
        self._retry_count+=1;self._retry_command=nav.command
        delay=min(5.,.5*2**min(self._retry_count,4))
        self._retry_step=nav.current_step+int(nav.simulation_hz*delay)
        self.recovery=dict(status='recovering',reason=reason,attempt=self._retry_count,
            retry_at_step=self._retry_step,goal_retained=True,details=details)
        self.last_result=dict(self.recovery);nav.event='recovering'

    def cancel(self):
        self._route=None;self._body_route=None;self.body_target=None
        self._turn_route=None;self._turn_key=None;self._turn_retry_step=0
        self.recovery=None;self._retry_step=0;self._retry_count=0;self._retry_command=None
        self._contact_retreat_active=False
        self._cancel_generation+=1
        self._route_invalid=None;self._last_tracking=None;self._continuation_key=None
        self._yaw_command=None;self._default_goal_yaw=None
        self._terminal_heading_key=None
        self.torso_target=None;self.arms_target=None
        self._start_exclusion=None;self._start_epoch=None

    def _fresh_route_check(self,nav,reply):
        """An asynchronous path is advisory until checked in the live world.

        Check the nearby forward route in the rolling collision window; the
        exact twist/body interpolation is checked again on every control tick.
        Distant global waypoints need not fit in this local map window.
        """
        poses=np.asarray(reply['poses'],float)
        if poses.ndim!=2 or poses.shape[1]!=3 or not len(poses) or not np.isfinite(poses).all():
            raise ValueError('Invalid asynchronous global route')
        q=np.asarray(nav.last_obs['proprio'])
        yaw=np.arctan2(np.sin(poses[:,2]-nav.pose[2]),np.cos(poses[:,2]-nav.pose[2]))
        score=np.linalg.norm(poses[:,:2]-nav.pose[:2],axis=1)+.05*abs(yaw)
        first=int(np.argmin(score))
        arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(poses[first:,:2],axis=0),axis=1))]
        stop=first+max(1,int(np.searchsorted(arc,1.5,side='right')))
        future=poses[first:stop]
        bodies=reply.get('body_postures')
        if bodies is not None:
            bodies=np.asarray(bodies,float)
            if bodies.shape!=(len(poses),20) or not np.isfinite(bodies).all():
                raise ValueError('Invalid asynchronous body route')
            q=with_body(q,np.vstack((body_vector(q),bodies[first:stop])))
        return self._call(nav,'check',proprio=q.tolist(),
            poses=np.vstack((nav.pose,future)).tolist())

    def _route_reply(self,nav,key,held,reason,request):
        """Return a ready result or None without blocking the live RPC worker."""
        from mobilerua.planning.navigation.common.curobo_route_planner import plan_route
        request.update(self._collision_fields(nav))
        if self.scene_collision_cost_only:request['scene_collision_cost_only']=True
        factory=getattr(self.client,'route_planner',None)
        if factory is None:return plan_route(self.client,request)
        token=(key,held,self._cancel_generation)
        if self._route_future is not None:
            if not self._route_future.done():return None
            future=self._route_future;context=self._plan_context
            self._route_future=None;self._plan_context=None
            if context['token']==token:
                reply=future.result()
                reply.update(asynchronous=True,requested_at_step=context['step'],
                    completed_at_step=nav.current_step,
                    execution_steps_during_planning=nav.current_step-context['step'])
                if reply['status']=='planned':
                    check=self._fresh_route_check(nav,reply)
                    reply['live_revalidation']=check
                    if check['status']!='clear':
                        if nav.record_step_logs:
                            append(nav.directory/'curobo_plans.jsonl',dict(step=nav.current_step,
                                status='stale_route_rejected',invalidation_reason=reason,
                                requested_at_step=context['step'],traversability=check))
                        return None
                    return reply
                if reply.get('failure_stage')=='start':
                    # A failed snapshot is stale evidence too. The guard or
                    # a short retreat may have cleared it before this poll.
                    q=np.asarray(nav.last_obs['proprio'],float)
                    checked=self._call(nav,'check',
                        proprio=np.stack((q,navigation_posture(q,self.lock_torso(q),self.arms_target))).tolist(),
                        poses=[nav.pose.tolist(),nav.pose.tolist()])
                    reply['live_start_revalidation']=checked
                    if checked['status']!='clear':return reply
                    if nav.record_step_logs:
                        append(nav.directory/'curobo_plans.jsonl',dict(step=nav.current_step,
                            status='stale_start_failure_rejected',requested_at_step=context['step'],
                            traversability=checked))
                    # Submit from the current world/start below, without
                    # turning an obsolete collision into another 2/4s delay.
                else:return reply
            # Consume stale errors too, but never install an old command,
            # map epoch or held-arm profile into the current navigation.
            future.exception()
        planner=factory()
        self._route_future=planner.submit(self.client.route_snapshot(),request)
        self._plan_context=dict(token=token,step=nav.current_step,command=nav.command)
        self.route_report=dict(status='planning',asynchronous=True,
            requested_at_step=nav.current_step,invalidation_reason=reason)
        if nav.record_step_logs:
            append(nav.directory/'curobo_plans.jsonl',dict(step=nav.current_step,**self.route_report))
        return None

    def _contact_retreat(self,nav):
        if nav.command:
            yaw=nav.command.get('goal_yaw')
            goal=shift_pose(np.r_[nav.command['target'],nav.pose[2] if yaw is None else yaw],-nav.reference_offset_xy)
        else:goal=nav.pose
        q=np.asarray(nav.last_obs['proprio'],float)
        anchor=self.lock_torso(q)
        reply=self._call(nav,'recovery_step',proprio=q.tolist(),
            pose=nav.pose.tolist(),goal_pose=goal.tolist(),torso_target=anchor.tolist(),
            arms_target=self.arms_target.tolist())
        if nav.record_step_logs:
            append(nav.directory/'curobo_navigation_recovery.jsonl',dict(step=nav.current_step,**reply))
        if reply['status']=='clear':
            if self._contact_retreat_active:
                self._retry_step=nav.current_step
                self._turn_retry_step=min(self._turn_retry_step,nav.current_step)
            self._contact_retreat_active=False
            return np.zeros(3)
        accepted=reply.get('traversability',{}).get('contact_recovery') or {}
        if reply['status']=='moving' and accepted.get('accepted'):
            self._contact_retreat_active=True
            self.last_result=reply
            # A retreat checks held arms, not the previous route's arm target.
            self.body_target=np.r_[anchor,self.arms_target]
            reply['body_target']=self.body_target.tolist()
            if self.recovery is not None:
                self.recovery.update(reason='Reducing existing contact with a checked retreat',
                    contact_recovery=reply.get('traversability',{}).get('contact_recovery'))
            return np.asarray(reply['velocity'],float)
        self._contact_retreat_active=False
        return np.zeros(3)

    @staticmethod
    def _body_progress(poses,bodies,index,pose,q,*,search_all=False):
        current=body_vector(q)
        stop=len(poses) if search_all else min(len(poses),index+30)
        candidates=poses[index:stop]
        yaw=np.arctan2(np.sin(candidates[:,2]-pose[2]),np.cos(candidates[:,2]-pose[2]))
        score=(np.linalg.norm(candidates[:,:2]-pose[:2],axis=1)/.05+abs(yaw)/.08
            +np.max(abs(bodies[index:stop]-current),axis=1)/.06)
        index+=int(np.argmin(score))
        # Keep repeated XY waypoints: they can be an essential folding stage.
        while index<len(poses)-1:
            if (np.linalg.norm(poses[index,:2]-pose[:2])>.05
                    or abs(wrap_angle(poses[index,2]-pose[2]))>.08
                    or np.max(abs(bodies[index]-current))>.06):break
            index+=1
        return index

    @staticmethod
    def _time_lookahead(times,index,seconds=1.):
        """Keep the original six-at-6Hz guidance horizon at any sample rate."""
        return min(len(times)-1,int(np.searchsorted(times,times[index]+seconds,side='left')))

    @staticmethod
    def _path_progress(route,arc,pose,previous=None):
        """Project the live pose, including when a delayed route is installed."""
        if len(route)==1:return 0.,float(np.linalg.norm(route[0,:2]-pose[:2]))
        a,b=route[:-1,:2],route[1:,:2];delta=b-a
        fractions=np.clip(np.sum((pose[:2]-a)*delta,axis=1)/
            np.maximum(np.sum(delta*delta,axis=1),1e-12),0.,1.)
        distances=np.linalg.norm(a+fractions[:,None]*delta-pose[:2],axis=1)
        projected=arc[:-1]+fractions*np.diff(arc)
        if previous is not None:
            distances[(projected<previous-.1)|(projected>previous+.9)]=np.inf
        nearest=int(np.argmin(distances));progress=float(projected[nearest])
        if previous is not None:progress=max(previous,progress)
        return progress,float(distances[nearest])

    def _native_route(self,nav):
        began=time.perf_counter();command=nav.command
        requested=np.asarray(command['target'],float)[:2]
        # An omitted final yaw is not a moving goal. Latch the planner's
        # required endpoint orientation once; heading feedback must not change
        # the request identity or discard every asynchronous result.
        if self._yaw_command is not command:
            self._yaw_command=command;self._default_goal_yaw=float(nav.navigation_pose[2])
            self._terminal_heading_key=None
        yaw=command.get('goal_yaw')
        yaw=self._default_goal_yaw if yaw is None else yaw
        # Registered ORB corrections keep the same navigation coordinate
        # frame. Revalidate the route against corrected geometry instead of
        # throwing it away merely because historical poses were refined.
        key=(id(command),tuple(requested),float(yaw),nav.map_epoch)
        pose=np.asarray(nav.navigation_pose,float);q=np.asarray(nav.last_obs['proprio'])
        revision=getattr(nav,'collision_world_revision',
            (nav.map_epoch,getattr(nav,'_fusion_revision',nav.map_version),getattr(nav,'geometry_revision',0)))
        # RGB-D sphere fitting changes samples/centres every mapping capture.
        # Only a holding-arm transition changes the active planning DOFs;
        # geometry changes are covered by the fresh route collision check.
        held=tuple(sorted({item['arm'] for item in nav.held_objects}))
        body=q[np.r_[3:11,26:28,30:38,53:55,57:61]]
        if self._retry_command is not command:
            self._retry_step=0;self._retry_count=0;self.recovery=None
            self._retry_command=command
        ready=self._route_future is not None and self._route_future.done()
        if self._route is None and nav.current_step<self._retry_step and not ready:
            return dict(status='recovering',route=[],reason=(self.recovery or {}).get('reason'))
        reason='new_goal' if self._route_key!=key else None
        progress=self._progress
        if reason is None and self._route is not None and self._body_route is None:
            projected,deviation=self._path_progress(self._route,self._arc,pose,progress)
            if deviation>.25:reason='left_route'
            else:progress=projected
            posture_changed=self._route_posture is None or np.max(abs(body-self._route_posture))>.02
            if reason is None and (self._route_revision!=revision or posture_changed or held!=self._route_held):
                future=self._route[(self._arc>=progress)&(self._arc<=progress+1.5)]
                if len(future):
                    checked=self._call(nav,'check',proprio=q.tolist(),
                        poses=shift_pose(future,-nav.reference_offset_xy).tolist())
                    if checked['status']!='clear':reason='observed_route_blocked'
                self._route_revision=revision;self._route_posture=body.copy();self._route_held=held
        elif reason is None and self._route is not None:
            if held!=self._route_held:reason='held_state_changed'
            elif self._route_revision!=revision:
                stop=min(len(self._route),self._time_lookahead(
                    self._route_times,self._body_index,20./6.)+1)
                checked=self._call(nav,'check',proprio=with_body(q,self._body_route[self._body_index:stop]).tolist(),
                    poses=shift_pose(self._route[self._body_index:stop],-nav.reference_offset_xy).tolist())
                if checked['status']!='clear':reason='observed_body_route_blocked'
                self._route_revision=revision
        if self._route is None:reason=reason or 'no_route'
        reason=reason or self._route_invalid
        if self._route_future is not None:reason=reason or 'pending_route'
        if reason:
            self._route_invalid=reason
            target=shift_pose(np.r_[requested,yaw],-nav.reference_offset_xy)
            reply=self._route_reply(nav,key,held,reason,dict(proprio=q.tolist(),
                pose=nav.pose.tolist(),goal_pose=target.tolist(),
                torso_target=self.lock_torso(q).tolist(),arms_target=self.arms_target.tolist()))
            if reply is None:
                continuation_key=(id(command),nav.map_epoch,held)
                if (self._route is not None and self._route_key==key
                        and self._last_tracking is not None
                        and self._continuation_key==continuation_key and reason!='left_route'):
                    tracked=self._track_native_route(nav,pose,q,requested,progress,reason,began)
                    return dict(tracked,global_planning_pending=True)
                return dict(status='planning',route=[] if self._route is None else self._route[:,:2].tolist(),
                    reason=reason,goal=None if self._goal is None else self._goal.tolist(),
                    planning_seconds=time.perf_counter()-began)
            self.route_report=dict(reply)
            self.route_report.pop('poses',None)
            self.route_report.pop('body_postures',None)
            if nav.record_step_logs:
                append(nav.directory/'curobo_plans.jsonl',dict(step=nav.current_step,
                    invalidation_reason=reason,**self.route_report))
            if reply['status']!='planned':
                self.recover(nav,reply.get('reason','No currently executable path'),self.route_report)
                return dict(status='recovering',route=[],reason=reply.get('reason'),planning_seconds=time.perf_counter()-began)
            poses=shift_pose(np.asarray(reply['poses'],float),nav.reference_offset_xy)
            # Spline boundary repeats are useful for execution, but must not
            # create zero-length segments in the geometric route follower.
            bodies=reply.get('body_postures')
            yaw_delta=np.diff(np.unwrap(poses[:,2]))
            keep=np.r_[True,(np.linalg.norm(np.diff(poses[:,:2],axis=0),axis=1)>1e-7)
                |(abs(yaw_delta)>1e-7)]
            if bodies is not None:
                bodies=np.asarray(bodies,float)
                if bodies.shape!=(len(poses),20):raise ValueError('Body trajectory does not match base trajectory')
                if not np.allclose(bodies[:,:4],self.lock_torso(q),atol=1e-5,rtol=0.):
                    raise ValueError('Navigation route changed the locked torso')
                keep=np.r_[True,(np.linalg.norm(np.diff(poses,axis=0),axis=1)>1e-7)
                    |(np.max(abs(np.diff(bodies,axis=0)),axis=1)>1e-7)]
            self._native_seed_route=poses.copy()
            self._native_seed_dt=float(reply.get('trajectory_sample_dt',
                1./float(getattr(self.client,'config',{}).get('controller_update_hz',6.))))
            self._native_seed_arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(poses[:,:2],axis=0),axis=1))]
            self._route=poses[keep]
            self._route_times=(np.arange(len(poses))*self._native_seed_dt)[keep]
            self._route_invalid=None
            self._route_generation+=1
            self._body_route=None if bodies is None else bodies[keep]
            self._body_index=0;self._retry_count=0;self.recovery=None
            self._goal=shift_pose(reply['resolved_goal_pose'],nav.reference_offset_xy)[:2]
            self._goal_adjustment=reply.get('goal_adjustment')
            if self._goal_adjustment is not None:
                self._goal_adjustment=dict(self._goal_adjustment,requested_goal=requested.tolist(),resolved_goal=self._goal.tolist())
            self._arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(self._route[:,:2],axis=0),axis=1))]
            if self._route_key!=key:self._heading.reset()
            self._route_key=key
            if self._body_route is None:
                progress,_=self._path_progress(self._route,self._arc,pose)
            else:
                self._body_index=self._body_progress(self._route,self._body_route,0,pose,q,search_all=True)
                progress=0.
            self._route_revision=revision;self._route_posture=body.copy();self._route_held=held
        return self._track_native_route(nav,pose,q,requested,progress,reason,began)

    def _track_native_route(self,nav,pose,q,requested,progress,reason,began):
        """Advance both normal and pending-plan execution from live feedback.

        This selects guidance only. Native MPC retains authority over the
        optimized trajectory; diagnostic modes also check the command sweep.
        """
        command=nav.command
        self._progress=progress
        route=self._route[:,:2].tolist()
        inside=self._goal_adjustment is None or np.linalg.norm(pose[:2]-requested)<=1.+1e-9
        # Position arrival is not completion when the caller requested yaw.
        # Finish it on this same route/MPC stream rather than returning a zero
        # command and making the primitive runtime start a separate turn.
        goal_yaw=command.get('goal_yaw')
        heading_settled=goal_yaw is None or abs(wrap_angle(float(goal_yaw)-pose[2]))<.04
        if self._body_route is not None:
            self._body_index=self._body_progress(self._route,self._body_route,self._body_index,pose,q)
            # Folding is a collision-avoidance means, not an additional goal.
            # Route projection can lag on repeated XY knots even after the
            # requested chassis pose has physically arrived.
            if np.linalg.norm(pose[:2]-self._goal)<.05 and inside and heading_settled:
                self.body_target=None
                return dict(status='arrived',route=route,goal=self._goal.tolist(),goal_adjustment=self._goal_adjustment)
            aim_index=self._time_lookahead(self._route_times,self._body_index)
            if np.linalg.norm(pose[:2]-self._goal)<.10:aim_index=len(self._route)-1
            return dict(status='moving',route=route,lookahead_path=[pose[:2].tolist(),self._route[aim_index,:2].tolist()],
                mpc_route=self._route[self._body_index:aim_index+1].tolist(),
                target_yaw_rad=float(self._route[aim_index,2]),body_target=self._body_route[aim_index].tolist(),
                heading_speed_scale=1.,planning_mode='whole_body',goal=self._goal.tolist(),
                goal_adjustment=self._goal_adjustment,route_reused=reason is None,planning_seconds=time.perf_counter()-began)
        if np.linalg.norm(pose[:2]-self._goal)<.05 and inside and heading_settled:
            return dict(status='arrived',route=route,goal=self._goal.tolist(),goal_adjustment=self._goal_adjustment)
        # Keep at least two seconds of route ahead at cruise speed. A fixed
        # 45cm target turns every local solve into a short stop at higher speeds.
        horizon=min(float(self._arc[-1]),progress+max(.45,2.*self.max_speed))
        aim=np.array([np.interp(horizon,self._arc,self._route[:,i]) for i in range(2)])
        remaining=max(0.,float(self._arc[-1]-progress))
        previous=getattr(nav,'_tracker_step',None)
        dt=1/6 if previous is None else max(0.,(nav.current_step-previous)/nav.simulation_hz)
        nav._tracker_step=nav.current_step
        delta=aim-pose[:2]
        mode='keep_heading' if command.get('keep_heading') else command.get('heading_mode','auto')
        mode='auto' if mode is None else mode
        # Held heading governs translation, while an explicit final yaw still
        # has to be reached. Latch the final phase at the existing position
        # tolerance so measured drift or a replacement route cannot restore
        # the initial held yaw. Keep correcting XY toward the same endpoint.
        terminal_heading=bool(goal_yaw is not None and (
            (np.linalg.norm(pose[:2]-self._goal)<.05 and inside)
            or self._terminal_heading_key==self._route_key))
        if terminal_heading:
            self._terminal_heading_key=self._route_key
            mode='auto';remaining=0.;horizon=float(self._arc[-1]);aim=self._goal.copy()
            delta=aim-pose[:2]
        heading=self._heading.step(path_yaw=math.atan2(delta[1],delta[0]),yaw=pose[2],
            remaining=remaining,dt=dt,mode=mode,goal_yaw=goal_yaw)
        # Forward orientation is a preference. Preserve the planner's feasible
        # yaw when the preferred full-body orientation cannot fit locally.
        preferred=shift_pose(np.r_[aim,heading['target_yaw_rad']],-nav.reference_offset_xy)
        valid=self._call(nav,'check',proprio=q.tolist(),poses=[preferred.tolist()])
        if valid['status']!='clear':
            planned=np.unwrap(self._route[:,2])
            heading['target_yaw_rad']=wrap_angle(float(np.interp(horizon,self._arc,planned)))
            heading['heading_source']='native_collision_feasible_yaw'
        # Keep the curve, including in-place yaw stages, for the local
        # optimizer. Include the segment spanning the measured projection;
        # the worker projects in SE(2) before selecting its finite prefix.
        seed_route=getattr(self,'_native_seed_route',self._route)
        seed_arc=getattr(self,'_native_seed_arc',self._arc)
        first=max(0,int(np.searchsorted(seed_arc,progress,side='left'))-1)
        last=min(len(seed_route),int(np.searchsorted(seed_arc,horizon,side='right'))+1)
        mpc_route=seed_route[first:last]
        return dict(status='moving',route=route,lookahead_path=[pose[:2].tolist(),aim.tolist()],
            mpc_route=mpc_route.tolist(),mpc_route_sample_dt=self._native_seed_dt,
            goal=self._goal.tolist(),goal_adjustment=self._goal_adjustment,route_reused=reason is None,
            route_progress_m=progress,lookahead_arc_m=horizon,lookahead_xy=aim.tolist(),
            terminal_heading=terminal_heading,
            invalidation_reason=reason,planning_seconds=time.perf_counter()-began,**heading)

    def _resolve_goal(self,nav):
        requested=np.asarray(nav.command['target'],float)[:2]
        # The ESDF is a rolling local window. Distant targets keep the global
        # grid route until the endpoint and its 1m neighborhood are observable
        # by that window; they must not be rejected as out-of-window collisions.
        if np.linalg.norm(requested-nav.navigation_pose[:2])>2.:return requested,None
        yaw=nav.command.get('goal_yaw')
        if yaw is None:yaw=nav.navigation_pose[2]
        q=np.asarray(nav.last_obs['proprio'])
        key=(tuple(requested),float(yaw),nav.map_epoch,getattr(nav,'_fusion_revision',nav.map_version),
            getattr(nav,'geometry_revision',0),q[np.r_[3:11,26:28,30:38,53:55,57:61]].tobytes())
        if self._goal_key==key:return self._goal,self._goal_adjustment
        self.client.sync(nav)
        safe,_=nav.grid.navigable()
        cell=nav.grid.cells(requested)
        requested_safe=nav.grid.inside(cell) and safe[cell[1],cell[0]]
        if requested_safe:
            base=shift_pose(np.r_[requested,yaw],-nav.reference_offset_xy)
            result=self._call(nav,'check',proprio=q.tolist(),poses=[base.tolist()])
            if result['status']=='clear':
                self._goal_key,self._goal,self._goal_adjustment=key,requested,None
                return requested,None
        reach=nav.grid.reachable_mask(nav.navigation_pose[:2],safe)
        radius=int(np.ceil(1./nav.grid.config.resolution))+1
        axis=np.arange(-radius,radius+1)
        xx,yy=np.meshgrid(axis,axis)
        cells=np.column_stack((xx.ravel(),yy.ravel()))+cell
        cells=cells[nav.grid.inside(cells)]
        candidates=nav.grid.xy(cells)
        distance=np.linalg.norm(candidates-requested,axis=1)
        keep=(distance<=1.+1e-9)&reach[cells[:,1],cells[:,0]]
        candidates,distance=candidates[keep],distance[keep]
        order=np.argsort(distance,kind='stable');candidates=candidates[order]
        if not len(candidates):return None,None
        poses=np.column_stack((candidates,np.full(len(candidates),yaw)))
        bases=shift_pose(poses,-nav.reference_offset_xy)
        result=self._call(nav,'check',proprio=q.tolist(),poses=bases.tolist())
        valid=np.flatnonzero(result['valid'])
        if not len(valid):return None,None
        goal=candidates[valid[0]]
        adjustment=dict(requested_goal=requested.tolist(),resolved_goal=goal.tolist(),
            distance_m=float(np.linalg.norm(goal-requested)),search_radius_m=1.,
            collision_authority='curobo_v2',final_yaw_unchanged=True)
        self._goal_key,self._goal,self._goal_adjustment=key,goal,adjustment
        return goal,adjustment

    def _execute(self, nav, target_reference, *, max_speed=None,already_synced=False,body_target=None,
                 collision_cost_only=False,mpc_route=None,mpc_route_sample_dt=None,
                 forward_motion_distance=None):
        if not already_synced:self.client.sync(nav)
        max_speed=self.max_speed if max_speed is None else max_speed
        target_base = shift_pose(target_reference,-nav.reference_offset_xy)
        # Retain the previous command object so Python cannot recycle its id
        # for a replacement goal before the worker observes the change.
        self._execution_command=nav.command
        fields={} if body_target is None else {'body_target':np.asarray(body_target,float).tolist()}
        fields['forward_motion_distance_m']=float(np.linalg.norm(shift_pose(nav.pose,nav.reference_offset_xy)[:2]-target_reference[:2])
            if forward_motion_distance is None else forward_motion_distance)
        if mpc_route is not None:
            fields['route_poses']=shift_pose(np.asarray(mpc_route,float),-nav.reference_offset_xy).tolist()
            if mpc_route_sample_dt is not None:fields['route_sample_dt']=float(mpc_route_sample_dt)
        if collision_cost_only:fields['collision_cost_only']=True
        reply = self._call(nav,'base_step',proprio=np.asarray(nav.last_obs['proprio']).tolist(),
            pose=nav.pose.tolist(),target_pose=target_base.tolist(),max_speed=max_speed,
            torso_target=self.lock_torso(nav.last_obs['proprio']).tolist(),arms_target=self.arms_target.tolist(),
            simulation_time=nav.current_step/nav.simulation_hz,
            command_id=(f'navigate:{id(nav.command)}:epoch:{nav.map_epoch}' if nav.command is not None
                else f'turn:{float(target_reference[2]):.12g}'),**fields)
        valid=reply.get('traversability',{}).get('valid',[])
        if (not collision_cost_only and not (nav.command or {}).get('strict_waypoints_map')
                and reply.get('status')=='blocked' and len(valid) and not valid[0]):
            # New map evidence can overlap the current configuration. Try the
            # existing strictly contact-reducing retreat in this same tick;
            # clearing the route first would insert a retry wait after escape.
            self._contact_retreat(nav)
            if self._contact_retreat_active:
                recovered=self.last_result
                recovered['local_sweep_recovery']=reply
                reply=recovered
        else:self._contact_retreat_active=False
        self.body_target=None if reply.get('body_target') is None else np.asarray(reply['body_target'],float)
        self.last_result = reply
        if self.route_report is not None:reply['global_planner']=self.route_report
        if getattr(self,'_tracking_report',None) is not None:reply['route_tracking']=self._tracking_report
        reply['world_sync']=getattr(nav,'curobo_world_sync_report',None)
        nav.last_check = reply.get('traversability')
        if nav.record_step_logs:
            record=dict(step=nav.current_step,map_version=nav.map_version,**reply)
            if mpc_route is not None and (reply.get('optimization_performed') or reply.get('status')=='blocked'):
                record['mpc_guidance_input']=dict(route_poses=fields['route_poses'],
                    route_sample_dt=fields.get('route_sample_dt'))
            append(nav.directory/'curobo_navigation.jsonl',record)
        return np.asarray(reply.get('velocity',[0.,0.,0.]),float)

    def _strict_waypoint_velocity(self, nav):
        """Visit each supplied pose using native MPC; never replace the route."""
        command=nav.command
        points=np.asarray(command['strict_waypoints_map'],float)
        index=int(command.get('strict_waypoint_index',0))
        pose=np.asarray(nav.navigation_pose,float)
        while index<len(points):
            target=points[index]
            if (np.linalg.norm(pose[:2]-target[:2])>=.05
                    or abs(wrap_angle(target[2]-pose[2]))>=.04):break
            if nav.record_step_logs:
                append(nav.directory/'curobo_waypoint_events.jsonl',dict(step=nav.current_step,
                    waypoint_index=index,target_pose=target.tolist(),measured_pose=pose.tolist(),event='visited'))
            index+=1
        command.update(strict_waypoint_index=index,resolved_target=points[-1,:2].tolist(),goal_adjustment=None)
        nav.path=points[:,:2].tolist()
        if index==len(points):
            nav.event='arrived';nav.command=None;self.body_target=None
            self.last_result=dict(status='arrived',strict_waypoints=True,visited_waypoints=index)
            nav.persist();return np.zeros(3)
        target=points[index]
        try:
            self.client.sync(nav)
            velocity=self._execute(nav,target,already_synced=True,
                collision_cost_only=True,mpc_route=np.vstack((pose,target)),
                forward_motion_distance=np.linalg.norm(target[:2]-pose[:2]))
            self.last_result.update(strict_waypoints=True,waypoint_index=index,waypoint_count=len(points),
                target_waypoint=target.tolist(),global_replanning=False)
            if self.last_result.get('status')!='moving':
                nav.event='blocked';nav.command=None;self.body_target=None;return np.zeros(3)
            nav.event='moving';return velocity
        except Exception as error:
            nav.event='curobo_unavailable';nav.command=None;self.body_target=None
            self.last_result=dict(status='unsupported',strict_waypoints=True,reason=str(error),waypoint_index=index)
            append(nav.directory/'curobo_errors.jsonl',dict(step=nav.current_step,error=str(error),strict_waypoints=True))
            return np.zeros(3)

    def velocity(self, nav, tolerance=.05):
        if nav.tracking_status != 'ok':
            nav.event='localization_unavailable';nav.command=None;return np.zeros(3)
        command=nav.command
        if command.get('strict_waypoints_map') is not None:
            return self._strict_waypoint_velocity(nav)
        if getattr(nav,'planner_backend',None)=='curobo_motion_planner':
            try:
                self.client.sync(nav)
                tracked=self._native_route(nav)
                # The host already pauses physics while awaiting this control
                # reply. If no prefix can move, wait for the first global route
                # here instead of burning simulation steps on zero commands.
                # A checked moving prefix keeps its asynchronous continuation.
                config=getattr(self.client,'config',{})
                if (tracked['status']=='planning' and self._route_future is not None
                        and config.get('pause_while_waiting_controller',False)):
                    waiting=time.perf_counter()
                    self._route_future.result(timeout=min(200.,float(config.get('curobo_request_timeout_seconds',120.))))
                    tracked=self._native_route(nav)
                    tracked['global_planning_wait_seconds']=time.perf_counter()-waiting
                continuation_key=(id(command),nav.map_epoch,tuple(sorted({item['arm'] for item in nav.held_objects})))
                if tracked['status']=='planning':
                    self.body_target=None;nav.event='planning';return np.zeros(3)
                else:
                    self._last_tracking=tracked if tracked['status']=='moving' else None
                    self._continuation_key=continuation_key
                self._tracking_report={k:v for k,v in tracked.items() if k not in ('route','lookahead_path','mpc_route')}
                nav.path=tracked['route'];command['resolved_target']=tracked.get('goal')
                command['goal_adjustment']=tracked.get('goal_adjustment')
                if tracked['status']!='moving':
                    nav.event=tracked['status']
                    if tracked['status']=='arrived':nav.command=None
                    self.body_target=None;nav.persist()
                    return self._contact_retreat(nav) if tracked['status']=='recovering' else np.zeros(3)
                target=np.r_[tracked['lookahead_path'][-1],tracked['target_yaw_rad']]
                velocity=self._execute(nav,target,already_synced=True,body_target=tracked.get('body_target'),
                    mpc_route=tracked.get('mpc_route'),mpc_route_sample_dt=tracked.get('mpc_route_sample_dt'),
                    forward_motion_distance=np.linalg.norm(nav.navigation_pose[:2]-np.asarray(tracked['goal'])))
                if self.last_result['status']!='moving':
                    if tracked.get('global_planning_pending'):
                        nav.event='planning_blocked';self.body_target=None;return np.zeros(3)
                    self.recover(nav,'Local collision constraint',self.last_result);return np.zeros(3)
                nav.event='moving'
                return velocity
            except Exception as error:
                self.recover(nav,'cuRobo temporarily unavailable',str(error))
                nav.last_check=dict(status='unsupported',backend='curobo_v2',reason=str(error),physically_verified=False)
                append(nav.directory/'curobo_errors.jsonl',dict(step=nav.current_step,error=str(error)))
                return np.zeros(3)
        try:goal,adjustment=self._resolve_goal(nav)
        except Exception as error:
            nav.event='curobo_unavailable';nav.command=None
            nav.last_check=dict(status='unsupported',backend='curobo_v2',reason=str(error),physically_verified=False)
            return np.zeros(3)
        if goal is None:
            nav.event='unreachable';nav.command=None;return np.zeros(3)
        previous=getattr(nav,'_tracker_step',None)
        elapsed=None if previous is None else max(0.,(nav.current_step-previous)/nav.simulation_hz)
        nav._tracker_step=nav.current_step
        tracked=nav.path_tracker.step(nav.grid,nav.voxels,None,
            pose=nav.navigation_pose,proprio=nav.last_obs['proprio'],goal=goal,
            map_version=nav.map_version,held_objects=nav.held_objects,localization_ok=True,
            tolerance=tolerance,clearance_enabled=False,
            heading_mode='keep_heading' if command.get('keep_heading') else command.get('heading_mode'),
            goal_yaw=command.get('goal_yaw'),elapsed_seconds=elapsed,
            goal_search_center=np.asarray(command['target'])[:2] if adjustment else None)
        command['resolved_target']=tracked.get('goal')
        command['goal_adjustment']=adjustment or tracked.get('goal_adjustment')
        nav.path=tracked['route']
        status=tracked['status']
        if status != 'moving':
            nav.event=status;nav.command=None;nav.last_check=tracked.get('traversability')
            nav.persist();return np.zeros(3)
        aim=np.asarray(tracked['lookahead_path'][-1],float)
        target=np.r_[aim,tracked['target_yaw_rad']]
        # Preserve the existing forward preference while MPC computes the
        # actual holonomic control. Explicit reverse/sideways modes still work.
        # Heading is a preference. Retain enough omnidirectional motion for
        # native collision avoidance even while turning toward the route.
        try:
            velocity=self._execute(nav,target)
            if self.last_result['status'] != 'moving':
                nav.event='blocked';nav.command=None
            return velocity
        except Exception as error:
            nav.event='curobo_unavailable';nav.command=None
            nav.last_check=dict(status='unsupported',backend='curobo_v2',reason=str(error),physically_verified=False)
            append(nav.directory/'curobo_errors.jsonl',dict(step=nav.current_step,error=str(error)))
            return np.zeros(3)

    def turn(self, nav, yaw):
        target=nav.navigation_pose.copy();target[2]=yaw
        anchor=getattr(nav,'_turn_anchor_xy',None)
        key=(float(yaw),None if anchor is None else tuple(np.asarray(anchor,float)))
        if key!=self._turn_key:
            self._turn_key=key;self._turn_route=None;self._turn_retry_step=0
            self._turn_anchor=(target[:2] if anchor is None else np.asarray(anchor,float)).copy()
        target[:2]=self._turn_anchor
        if nav.current_step<max(self._turn_retry_step,self._retry_step if self.recovery else 0):
            self.body_target=None
            if self.recovery:
                self.client.sync(nav)
                return self._contact_retreat(nav)
            return np.zeros(3)
        self.client.sync(nav)
        if self._turn_route is None:
            velocity=self._execute(nav,target,max_speed=.05,already_synced=True)
            if self.last_result['status']=='moving':self.recovery=None;return velocity
            reply=self._call(nav,'body_plan',proprio=np.asarray(nav.last_obs['proprio']).tolist(),
                pose=nav.pose.tolist(),goal_pose=shift_pose(target,-nav.reference_offset_xy).tolist(),
                torso_target=self.lock_torso(nav.last_obs['proprio']).tolist(),arms_target=self.arms_target.tolist(),max_candidates=1,max_attempts=2)
            if reply['status']!='planned':
                self.recover(nav,'Turn needs a clear body path',reply)
                self._turn_retry_step=self._retry_step;return np.zeros(3)
            if not np.allclose(np.asarray(reply['body_postures'])[:,:4],
                    self.lock_torso(nav.last_obs['proprio']),atol=1e-5,rtol=0.):
                raise ValueError('Turn route changed the locked torso')
            self._turn_route=(shift_pose(np.asarray(reply['poses']),nav.reference_offset_xy),np.asarray(reply['body_postures']))
            self._turn_sample_dt=float(reply.get('trajectory_sample_dt',
                1./float(getattr(self.client,'config',{}).get('controller_update_hz',6.))))
            self._turn_times=np.arange(len(reply['poses']))*self._turn_sample_dt
            self._turn_index=0
        poses,bodies=self._turn_route
        self._turn_index=self._body_progress(poses,bodies,self._turn_index,nav.navigation_pose,nav.last_obs['proprio'])
        index=self._time_lookahead(self._turn_times,self._turn_index)
        velocity=self._execute(nav,poses[index],body_target=bodies[index],max_speed=.05,already_synced=True,
            mpc_route=poses[self._turn_index:index+1].tolist(),
            mpc_route_sample_dt=self._turn_sample_dt)
        if self.last_result['status']!='moving':
            self._turn_route=None;self.recover(nav,'Turn execution collision',self.last_result)
            self._turn_retry_step=self._retry_step;return np.zeros(3)
        self.recovery=None
        return velocity


class CuRoboClearance:
    """Compatibility adapter for code that explicitly requests a body sweep."""
    def __init__(self, client, nav):
        self.client,self.nav=client,nav

    def check_motion(self, voxels, proprio, *, start_pose, velocity, duration, held_objects=None, **kwargs):
        from mobilerua.planning.navigation.common.heading_control import rollout_twist
        self.client.sync(self.nav)
        return self.client.call('check',proprio=np.asarray(proprio).tolist(),
            poses=rollout_twist(start_pose,velocity,duration,translation_step=.01,angular_step=.02).tolist(),
            scene_collision_cost_only=bool(getattr(self.client,'config',{}).get('navigation_physical_contact_stop',False)))

    def check_rotation(self, voxels, proprio, *, start_pose, delta_yaw, held_objects=None, **kwargs):
        return self.check_motion(voxels,proprio,start_pose=start_pose,velocity=[0.,0.,delta_yaw],duration=1.)

    def check_path(self, voxels, path, proprio, *, start_pose, held_objects=None, keep_heading=False,
                   posture=None,end_yaw=None,trajectory_poses=None,**kwargs):
        path=np.asarray(path,float);poses=[]
        for a,b in zip(path[:-1],path[1:]):
            count=max(1,int(math.ceil(np.linalg.norm(b-a)/.01)))
            yaw=start_pose[2] if keep_heading else math.atan2(*(b-a)[::-1])
            poses.extend(np.column_stack((np.linspace(a,b,count+1),np.full(count+1,yaw))).tolist())
        if not poses:poses=[np.asarray(start_pose).tolist()]
        if trajectory_poses is not None:poses=np.asarray(trajectory_poses,float).tolist()
        if end_yaw is not None:
            last=np.asarray(poses[-1],float)
            from mobilerua.planning.navigation.common.heading_control import rollout_twist, wrap_angle
            poses.extend(rollout_twist(last,[0.,0.,wrap_angle(end_yaw-last[2])],1.).tolist())
        q=np.asarray(proprio,float)
        if posture is not None:
            target=q.copy()
            for key,sl in (('trunk',slice(57,61)),('left',slice(3,11)),('right',slice(30,38))):
                if key in posture:target[sl]=posture[key]
            count=max(len(poses),2+int(np.ceil(np.max(abs(target-q))/.01)))
            f=np.linspace(0,1,count)
            poses=np.column_stack([np.interp(f,np.linspace(0,1,len(poses)),np.asarray(poses)[:,i]) for i in range(3)]).tolist()
            q=q[None]+f[:,None]*(target-q)[None]
        self.client.sync(self.nav)
        return self.client.call('check',proprio=q.tolist(),poses=poses,
            scene_collision_cost_only=bool(getattr(self.client,'config',{}).get('navigation_physical_contact_stop',False)))

    def choose_posture(self, voxels, path, proprio, *, start_pose, **kwargs):
        return self.check_path(voxels,path,proprio,start_pose=start_pose,**kwargs)
