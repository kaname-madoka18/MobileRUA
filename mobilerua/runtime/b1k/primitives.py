"""One persistent cell worker; native simulation alone advances actions."""
import ast
import hashlib
import io
import json
from pathlib import Path
import sys
import threading
import time
import traceback
import numpy as np
from mobilerua.commands.b1k.cell_runtime.toolkit import ArmToolkit
from mobilerua.commands.b1k.cell_runtime.backend import EpisodeFinished
from mobilerua.transport.b1k.files import write_json
from mobilerua.runtime.b1k.support.common import append
from mobilerua.transport.b1k.file_io import read_text
from mobilerua.runtime.b1k.support.evaluation_clock import DEFAULT_QUERY_LIMIT_SECONDS
from mobilerua.envs.b1k.recording.image_encoding import write_png
from mobilerua.robots.r1_pro.base_frame import map_from_base
from mobilerua.planning.navigation.common.navigation_reference import navigation_pose
from mobilerua.commands.b1k.robot import BehaviorRobot
from mobilerua.robots.r1_pro.rest_posture import home_arm_targets
from mobilerua.envs.b1k.primitives.backend import BehaviorBackend, public_state, begin, outcome, stop_motion, freeze_grippers
from mobilerua.commands.b1k.protocol import action_response, rollout_prompt, episode_context
from mobilerua.commands.b1k.cell_protocol import project_observed


def read(path):
    try:return json.loads(read_text(path, refresh_parent=True))
    except FileNotFoundError:return {}


class AgentRuntime:
    def __init__(self, policy):
        self.policy=policy;self.root=policy.directory/'primitives';self.root.mkdir(exist_ok=True)
        self.cv=threading.Condition();self.pending=None;self.active=None;self.closed=False
        self.cancelled=threading.Event();self.state={};self.images={};self.home=home_arm_targets()
        self.viewport={};self.obs=None;self.cell=None;self.seen=set();self.cell_thread=None
        self.previous=None;self.request_failure=None
        self.cell_review_requested=False
        self.affordance=None;self.affordance_rendered=False
        self._affordance_cache=None
        self.instructions=None;self.instructions_task=None
        self.skills=[]
        self.context=None
        from mobilerua.policies.b1k.prompts import load_prompts
        self.prompts=load_prompts(policy.config.get('request_prompt_file'),
            freeze_to=self.root/'request_prompts.yaml')
        write_json(self.root/'request_prompts.json',
            {key:value for key,value in self.prompts.items() if key!='templates'})
        if policy.config.get('head_affordance_enabled',False):
            from mobilerua.perception.b1k.head_affordance import ReachabilityAtlas
            from mobilerua.config.b1k.paths import repo_path
            self.affordance=ReachabilityAtlas(repo_path(policy.config.get(
                'head_affordance_asset','mobilerua/robots/r1_pro/assets/affordance/r1pro_8dof_v2.npz')),
                device=policy.config.get('head_affordance_device','cuda:0'))
        self._cell_wait_started=None;self._cell_wait_excluded=0.
        self._progress_anchor=None;self._no_progress_elapsed=0.
        self._progress_accounted_at=time.monotonic()
        self.backend=BehaviorBackend(self);self.robo=BehaviorRobot(self.backend)
        self.arm=ArmToolkit(self.robo,arm='cells',workspace=self.root/'cells',
            images='on-demand',feedback='rich',max_turns=None)
        self.session=policy.config['human_session_id']
        self.mark_wait(False)

    def mark_wait(self, value):
        self.account_progress_clock()
        if getattr(self,'_wait_flag',None)==bool(value):return
        self._wait_flag=bool(value)
        record=dict(waiting_agent=bool(value),at=time.time(),
                    monotonic=time.monotonic(),step=self.policy.t)
        write_json(self.root/'control_wait.json',record)
        append(self.root/'control_wait.jsonl',record)

    def account_progress_clock(self):
        now=time.monotonic()
        if getattr(self,'_wait_flag',True) is False:
            self._no_progress_elapsed+=max(0.,now-self._progress_accounted_at)
        self._progress_accounted_at=now

    def execution_stalled(self, obs):
        """Bound a motion stall using public feedback, excluding controller wait."""
        self.account_progress_clock()
        q=np.asarray(obs['proprio'],float)
        pose=np.asarray(self.policy.nav.pose,float)
        before=self._progress_anchor
        moved=before is None
        if before is not None:
            oldq,oldpose=before
            angle=abs(float(np.arctan2(np.sin(pose[2]-oldpose[2]),np.cos(pose[2]-oldpose[2]))))
            joints=np.r_[3:11,30:38,57:61]
            fingers=np.r_[26:28,53:55]
            moved=(np.linalg.norm(pose[:2]-oldpose[:2])>=.015 or angle>=.03
                or np.max(abs(q[joints]-oldq[joints]))>=.025
                or np.max(abs(q[fingers]-oldq[fingers]))>=.004)
        if moved:
            self._progress_anchor=(q.copy(),pose.copy())
            self._no_progress_elapsed=0.
        limit=self.policy.config.get('root_no_progress_timeout_seconds')
        if limit is None or self._no_progress_elapsed<float(limit):return False
        self.cancelled.set()
        if self.active or getattr(self,'pending',None) is not None:
            steps=0 if self.active is None else self.policy.t-self.active['start_step']
            self.abort_jobs(obs,dict(ok=False,reached=False,status='no_progress_timeout',
                reason='continuous public motion stall',steps_used=steps))
        self.policy.done=True;self.mark_wait(False)
        write_json(self.root/'no_progress_timeout.json',dict(
            reason='continuous_public_motion_stall',elapsed_seconds=self._no_progress_elapsed,
            limit_seconds=float(limit),step=self.policy.t,controller_wait_excluded=True,
            native_evaluator_must_finalize=True))
        return True

    def envelope(self, result):
        return dict(step=self.state['step'],state=self.state,terminated=False,truncated=False,
                    log=dict(result=result))

    def refresh_completed_localization(self):
        """Consume finished async work while physics is paused; never capture or step."""
        nav=self.policy.nav
        if getattr(nav,'_orb_tracking_stream',None) is None:return
        before=getattr(nav,'tracking_status',None)
        nav._update_orb_stream(self.policy.t)
        after=getattr(nav,'tracking_status',None)
        if before!=after:
            append(self.policy.directory/'navigation_async.jsonl',dict(
                event='primitive_idle_localization_refresh',step=self.policy.t,
                previous_tracking_status=before,tracking_status=after))

    def mark_execution_started(self, job, *, completed=False):
        """The first consumed physics interval, or a successful zero-step no-op."""
        identifier=job.get('request_id',getattr(self,'cell',None))
        if identifier is None or job.get('execution_started'):return
        start=job.get('start_step',self.policy.t)
        if self.policy.t<=start and not completed:return
        packet=dict(status='started',session_id=self.session,request_id=identifier,
            name=job['name'],start_step=start,step=self.policy.t,at=time.time(),
            evidence='physics_interval' if self.policy.t>start else 'successful_noop')
        write_json(self.root/'execution.json',packet)
        append(self.root/'execution_events.jsonl',packet)
        job['execution_started']=True

    def update(self, obs):
        self.obs=obs;self.state=public_state(self.policy,obs)
        if self.instructions_task!=self.policy.task:
            self.context=None
            from mobilerua.envs.b1k.tasks.instructions import task_instructions, freeze_skills, episode_skills
            self.instructions=task_instructions(self.policy.task)
            self.instructions_task=self.policy.task
            self.skills=episode_skills(self.instructions)
            freeze_skills(dict(skills=self.skills),self.root/'skills')
            if self.instructions is not None:
                (self.root/'task_instructions.md').write_bytes(self.instructions['text'].encode('utf-8'))
                write_json(self.root/'task_instructions.json',
                    {key:value for key,value in self.instructions.items() if key!='text'})
            else:
                (self.root/'task_instructions.md').unlink(missing_ok=True)
                (self.root/'task_instructions.json').unlink(missing_ok=True)
        self.affordance_rendered=False
        for role in ('head','left_wrist','right_wrist'):
            self.images[role]=np.array(obs[role+'_rgb'],dtype=np.uint8,copy=True)

    def publish_affordance(self, camera):
        """Annotate only the decision image, leaving RGB-D/SLAM/video inputs raw."""
        self._affordance_cache_hit=False
        if self.affordance is None:return
        from mobilerua.perception.b1k.head_affordance import LEGEND
        p=self.policy;depth=self.obs['head_depth']
        # update() restores the raw head frame, even after a zero-step refusal.
        # Compare the actual paired inputs, not just the step or array identity.
        raw=np.asarray(self.obs['head_rgb'],np.uint8)
        masker=getattr(p.nav,'self_masker',None)
        digest=hashlib.sha256()
        for value in (raw,depth,self.obs['head_intrinsic'],self.obs['proprio'],camera):
            array=np.ascontiguousarray(value)
            digest.update(str((array.dtype.str,array.shape)).encode())
            digest.update(memoryview(array).cast('B'))
        key=(self.session,p.task,p.t,int(getattr(p.nav,'map_epoch',0)),
             self.affordance.sha256,id(masker),digest.digest())
        cached=self._affordance_cache
        if cached is not None and cached[0]==key:
            self.images.update(cached[1]);self.state['head_affordance']=cached[2]
            self.affordance_rendered=True;self._affordance_cache_hit=True
            return
        raw=raw.copy()
        mask=np.zeros(raw.shape[:2],np.uint8)
        metadata=dict(enabled=True,status='unavailable',step=p.t,visual_only=True,
            asset_sha256=self.affordance.sha256,colors=LEGEND,self_filtered=False,
            current_environment_validated=False,current_path_validated=False,
            orientation_validated=False,physically_verified=False)
        annotated=raw.copy()
        try:
            # The asynchronous mapper's cached mask may be from another pose.
            # Recompute visibility for precisely this public RGB-D/FK frame.
            if masker is None:raise ValueError('No same-frame public robot self masker')
            visibility=masker.compute(self.obs['proprio'],self.obs['head_intrinsic'],depth,
                base_from_camera=camera)
            annotated,mask,result=self.affordance.render(raw,depth,self.obs['head_intrinsic'],
                camera,self.obs['proprio'],p.t,self_mask=visibility['mask'])
            metadata.update(result,enabled=True,self_mask_backend=visibility.get('metadata',{}).get('backend'))
        except (ValueError,RuntimeError,np.linalg.LinAlgError) as error:
            metadata.update(status='unavailable',reason=str(error))
        self.images.update(head_raw=raw,head=annotated,head_affordance=annotated.copy())
        for name in ('head_raw','head_affordance'):
            write_png(self.root/(name+'.png'),self.images[name])
        write_png(self.root/'head_affordance_mask.png',mask)
        pending=self.root/'head_affordance_mask.pending.npz'
        np.savez_compressed(pending,mask=mask,step=np.int64(p.t))
        pending.replace(self.root/'head_affordance_mask.npz')
        write_json(self.root/'head_affordance.json',metadata)
        self.state['head_affordance']=metadata;self.affordance_rendered=True
        # An unavailable self-mask may recover while physics is paused.
        if metadata.get('self_filtered'):
            self._affordance_cache=(key,{name:self.images[name]
                for name in ('head_raw','head','head_affordance')},metadata)

    def back_project(self, row, col, camera='head', frame='map'):
        if camera!='head':raise ValueError('Only head has a published paired intrinsic in this adapter')
        if frame not in ('map','base'):raise ValueError('frame must be map or base')
        q=np.asarray(self.obs['proprio'])
        tf=self.policy.kin.camera_fk('head',q[57:61])
        if frame=='map':tf=map_from_base(self.policy.nav,self.obs)@tf
        return project_observed(self.obs['head_depth'],self.obs['head_intrinsic'],tf,row,col,
            frame=frame,step=self.state['step'])

    def publish(self, phase='waiting'):
        if phase=='initializing_home':
            self.publish_initialization()
            return
        began=time.perf_counter();timings={}
        # The next decision is already a physics pause. Drain initialization
        # previews before publishing its complete, synchronous observation.
        self.close_initialization_images()
        p=self.policy
        control=getattr(p,'roboharness',None)
        if control is not None:
            control.capture()
            self.state=public_state(p,self.obs)
        tf=p.kin.camera_fk('head',np.asarray(self.obs['proprio'])[57:61])
        self.publish_affordance(tf)
        timings['affordance_seconds']=time.perf_counter()-began
        started=time.perf_counter()
        grid=getattr(p.nav,'raw_grid',p.nav.grid)
        self.viewport=p.semantic.viewport(grid,navigation_pose(p.nav),size=720)
        # Use the same semantic renderer that supplies the continuous video.
        from mobilerua.perception.mapping.common.bev_images import write_images
        self.images['semantic_map']=np.array(write_images(p,self.root,atomic=True)[0],dtype=np.uint8)
        timings['bev_seconds']=time.perf_counter()-started
        for role in ('head','left_wrist','right_wrist'):
            write_png(self.root/(role+'.png'),self.images[role],timings=timings)
        from mobilerua.perception.b1k.observation_grid import compose_observation, GRID_IMAGE_ROLE
        started=time.perf_counter()
        composite,layout=compose_observation(self.images)
        timings['compose_seconds']=time.perf_counter()-started
        self.state['image_layout']=layout
        dest=self.root/(GRID_IMAGE_ROLE+'.png');write_png(dest,composite,timings=timings)
        images={GRID_IMAGE_ROLE:str(dest)}
        component_images={c:str(self.root/(c+'.png')) for c in self.images if c!='head_affordance'}
        started=time.perf_counter();pending=self.root/'observed_head.pending.npz'
        from mobilerua.envs.b1k.recording.array_archive import write_npz
        write_npz(pending,depth=self.obs['head_depth'],intrinsic=self.obs['head_intrinsic'],
            base_from_camera=tf,map_from_base=map_from_base(p.nav,self.obs),step=p.t)
        pending.replace(self.root/'observed_head.npz')
        timings['depth_archive_seconds']=time.perf_counter()-started
        started=time.perf_counter()
        from mobilerua.commands.b1k.protocol import observation_token
        from mobilerua.policies.b1k.state_file import write_state_file
        state_file=write_state_file(self.root/'public_state.json',self.state,session_id=self.session,
            observation_id=observation_token(self.session,p.t,(self.previous or {}).get('request_id')))
        prompt=rollout_prompt(state=self.state,session=self.session,images=images,previous=self.previous,
            instructions=self.instructions,prompts=self.prompts,viewport=self.viewport,state_file=state_file)
        if self.context is None:
            self.context=episode_context(state=self.state,session=self.session,
                instructions=self.instructions,prompts=self.prompts,skill_root=self.root/'skills',skills=self.skills)
            if self.context is not None:write_json(self.root/'episode_context.json',self.context)
        startup=getattr(p,'startup_home',None)
        write_json(self.root/'observation.json',dict(ready=not (startup is not None and startup.active),phase=phase,session_id=self.session,
            step=p.t,state=self.state,public_state_file=state_file,viewport=self.viewport,prompt=prompt,
            prompt_templates=self.prompts,
            episode_context=None if self.context is None else dict(
                path=str(self.root/'episode_context.json'),sha256=self.context['sha256'],session_id=self.session),
            task_instructions=None if self.instructions is None else
                {key:value for key,value in self.instructions.items() if key!='text'},
            images=images,image_layout=layout,component_images=component_images,
            previous_action_and_result=self.previous,
            action_contract='one_public_primitive_call_v1' if p.config.get('primitive_action_only',True) else 'diagnostic_python_cell',
            cell_id=self.cell,gt_operations=False))
        if p.config.get('record_control_timing',False):
            append(self.root/'publication_timing.jsonl',dict(step=p.t,phase=phase,
                request_id=(self.previous or {}).get('request_id'),affordance_cache_hit=self._affordance_cache_hit,
                **timings,metadata_seconds=time.perf_counter()-started,total_seconds=time.perf_counter()-began,
                timing_scope='CPU wall time; affordance includes its own artifact writes'))

    def publish_initialization(self):
        from mobilerua.envs.b1k.recording.async_images import LatestImageWriter, ImagePacket, Picture, json_record, image_cache
        p=self.policy;folder=self.root/'initialization'/str(p.t)
        pictures=[Picture.freeze(folder/'head.jpg',self.images['head'])]
        images=dict(head=str(folder/'head.jpg'))
        for name,image in zip(('semantic_map','navigation_map'),p._bev_images()):
            if image is not None:
                pictures.append(Picture.freeze(folder/(name+'.png'),image))
                images[name]=str(folder/(name+'.png'))
        view=p.semantic.viewport(getattr(p.nav,'raw_grid',p.nav.grid),navigation_pose(p.nav),size=720)
        packet=dict(ready=False,phase='initializing_home',session_id=self.session,step=p.t,
            state=self.state,viewport=view,images=images,previous_action_and_result=self.previous,
            prompt='Scene initialization is executing Home; wait for a ready observation.',
            cell_id=self.cell,gt_operations=False)
        writer=getattr(self,'initialization_image_writer',None)
        if writer is None:self.initialization_image_writer=writer=LatestImageWriter(cache=image_cache(p))
        writer.offer(ImagePacket(p.t,tuple(pictures),
            commit=json_record(self.root/'observation.json',packet)))

    def close_initialization_images(self):
        writer=getattr(self,'initialization_image_writer',None)
        if writer is None:return
        writer.close()
        stats=writer.stats
        append(self.policy.directory/'image_writer_events.jsonl',dict(kind='initialization_preview_closed',**stats))
        if stats['thread_alive']:raise RuntimeError('Initialization image writer shutdown timeout')
        self.initialization_image_writer=None

    def begin_primitive_wait(self):
        # The code watchdog bounds Python execution, not native physics/planning.
        self._cell_wait_started=time.monotonic()

    def end_primitive_wait(self):
        if self._cell_wait_started is not None:
            self._cell_wait_excluded+=time.monotonic()-self._cell_wait_started
            self._cell_wait_started=None

    def cell_code_elapsed(self, started):
        now=time.monotonic()
        waiting=0. if self._cell_wait_started is None else now-self._cell_wait_started
        return now-started-self._cell_wait_excluded-waiting

    def _execute(self, request):
        identifier=request['request_id']
        with self.cv:
            if self.cell is not None or self.active is not None or self.pending is not None:
                raise RuntimeError('Previous cell or primitive has not stopped')
            self.cell=identifier
            if not self.closed:self.cancelled.clear()
        self._cell_wait_started=None;self._cell_wait_excluded=0.
        result_path=self.root/'results'/f'{identifier}.json'
        write_json(result_path,dict(status='running',request_id=identifier,started_at=time.time()))
        started=time.monotonic();failure=None;name=None
        def trace(frame,event,arg):
            if self.cancelled.is_set() or self.closed:raise EpisodeFinished('cancelled')
            if self.cell_code_elapsed(started)>180:raise EpisodeFinished('cell_timeout')
            return trace
        try:
            code=request.get('code','')
            self.cell_review_requested=False
            if self.policy.config.get('primitive_action_only',True):
                parsed=action_response(code);name=parsed['name'];code=parsed['code']
                self.cell_review_requested=(parsed['review_requested']
                    and self.policy.config.get('primitive_review_enabled',False))
            for node in ast.walk(ast.parse(code)):
                if isinstance(node,ast.Attribute) and (node.attr.startswith('_') or node.attr.startswith('gt_')):
                    raise ValueError('Only public observation/primitive APIs are allowed')
            sys.settrace(trace)
            result=self.arm.execute_tool('python',dict(code=code)).result
            sys.settrace(None)
            # cell_runtime catches EpisodeFinished and returns it as feedback, not exception.
            ended=result.get('episode_finished')
            if not ended and (self.cancelled.is_set() or self.closed):ended='cancelled'
            error=result.get('exception')
            if ended:error='EpisodeFinished: '+str(ended)
            packet=dict(status=('cancelled' if ended=='cancelled' else 'error') if error else 'completed',
                request_id=identifier,result=result,finished_at=time.time())
            if error:
                packet['error']=error
                failure=dict(ok=False,reached=False,status=str(ended) if ended else 'call_error',reason=error,
                    steps_used=int(result.get('env_steps',0)))
        except BaseException as error:
            sys.settrace(None)
            reason=error.reason if isinstance(error,EpisodeFinished) else None
            was_cancelled=self.cancelled.is_set() or self.closed or reason=='cancelled'
            failure=dict(ok=False,reached=False,status='cancelled' if was_cancelled else reason or 'call_error',
                reason=type(error).__name__+': '+str(error),steps_used=0)
            packet=dict(status='cancelled' if was_cancelled else 'error',
                request_id=identifier,error=type(error).__name__+': '+str(error),finished_at=time.time())
        finally:
            sys.settrace(None)
        try:
            if failure is not None:
                ack=threading.Event()
                with self.cv:
                    self.cancelled.set()
                    must_stop=self.active is not None or self.pending is not None
                    self.request_failure=dict(request_id=identifier,name=name,
                        code=request.get('code',''),result=failure,ack=ack)
                    if not must_stop:ack.set()
                    self.cv.notify_all()
                # Only the control thread may stop an in-flight primitive. No final
                # result (and therefore no next request) is visible before its ack.
                ack.wait()
            packet['finished_at']=time.time()
            write_json(result_path,packet)
        finally:
            self.robo._ledger.write_jsonl(self.root/'calls.jsonl')
            with self.cv:
                self.cell=None
                self.cv.notify_all()

    def abort_jobs(self, obs, result):
        """Control-thread cancellation: stop targets before waking any caller."""
        freeze_grippers(self.policy,obs)
        if self.active is not None:self.finish_active(obs,dict(result))
        else:stop_motion(self.policy,obs)
        with self.cv:
            pending,self.pending=self.pending,None
            if pending is not None:
                pending['result']=dict(result);pending['event'].set()
            self.cv.notify_all()

    def publish_request_failure(self):
        """Acknowledge failed cells only after their physical command is stopped."""
        with self.cv:
            failure,self.request_failure=self.request_failure,None
        if failure is not None:
            ack=failure.pop('ack')
            try:
                if self.active is not None or self.pending is not None:
                    self.abort_jobs(self.obs,failure['result'])
                self.previous=failure
                self.publish('waiting')
            finally:ack.set()
            return True
        return False

    def finish_active(self, obs, result):
        job=self.active
        execution=job.get('roboharness')
        if execution is not None and not execution.done:
            execution.cancel(result.get('reason') or result.get('status'))
        self.mark_execution_started(job,completed=result.get('ok') is True)
        if 'target_constraints' in job:
            result['target_constraints']=job['target_constraints']
            result.setdefault('target_xyz',job['target_xyz'])
        if job.get('review') is not None:
            result['review']=job['review'];result['review_history']=job.get('review_history',[])
        if job['name']=='set_gripper' and not result.get('reached',False):
            freeze_grippers(self.policy,obs,arms=(job['args']['arm'],))
        gate=self.policy.torso_gate
        if job['name'] in ('adjust_height','adjust_pitch') and gate.state=='torso_motion':
            gate.state='failed';gate.floor_intent=False
            gate.failure='Torso primitive stopped: '+str(result.get('status'))
        stop_motion(self.policy,obs)
        job['result']=result;self.active=None
        self.previous=dict(request_id=job.get('request_id',self.cell),name=job['name'],args=job['args'],result=result)
        self.update(obs);self.publish('waiting')
        append(self.root/'primitive_results.jsonl',dict(step=self.policy.t,name=job['name'],args=job['args'],result=result))
        job['event'].set()

    def review_motion(self, obs, job):
        """Only an explicit review line pauses this proposal for refinement."""
        if not job.get('review_requested'):return True
        if not self.policy.config.get('primitive_review_enabled',False):
            job['review_requested']=False
            return True
        from mobilerua.envs.b1k.primitive_review import REVIEWED, prepare, validate_decision
        from mobilerua.planning.b1k.review import ensure_plan, activate_candidate
        if job['name'] not in REVIEWED:raise ValueError('Primitive has no fine-tuning preview')
        original_start=job.get('start_step',self.policy.t)
        original_maximum=job.get('maximum')
        self.mark_wait(True)
        while job.get('review_requested'):
            preview=prepare(self,obs,job)
            started=time.monotonic();decision=None
            path=self.root/'reviews'/preview['review_id']/'decision.json'
            while not self.closed and not self.cancelled.is_set():
                if read(self.root/'finish.json').get('session_id')==self.session:
                    self.policy.done=True;return False
                if (self.root/'cancel.json').exists():return False
                decision=read(path)
                if decision:break
                if time.monotonic()-started>float(self.policy.config.get('controller_request_timeout_seconds',DEFAULT_QUERY_LIMIT_SECONDS)):
                    raise TimeoutError('Agent fine-tuning deadline exceeded')
                with self.cv:self.cv.wait(.05)
            if not decision:return False
            refined=validate_decision(decision,preview)
            entry=dict(review_id=preview['review_id'],approved=refined is not None,
                reason=decision.get('reason'),step=self.policy.t,refined_code=decision.get('code'),
                review_wall_seconds=time.monotonic()-started)
            history=[*job.get('review_history',[]),entry]
            if refined is not None and refined.get('accept_current'):
                if job['name'].startswith('navigate'):
                    from mobilerua.planning.b1k.review import accept_navigation
                    accepted=accept_navigation(self,obs,job,preview)
                else:
                    accepted=activate_candidate(self,obs,job,preview,pose_override=True)
                entry['accepted_current_candidate']=accepted
                if not accepted:
                    entry['approved']=False
                    job.update(review=entry,review_history=history,review_round=job.get('review_round',0)+1,
                        review_notice='Current candidate cannot execute: no timed candidate or native joint/dynamic constraints failed. Revise waypoints or reject.')
                    preview.update(status='requires_refinement',decision=decision)
                    write_json(self.root/'reviews'/preview['review_id']/'preview.json',preview)
                    write_json(self.root/'review.json',preview)
                    continue
                job.update(review=entry,review_history=history)
                preview.update(status='accepted',decision=decision,physics_steps_during_review=self.policy.t-preview['observed_step'])
                write_json(self.root/'reviews'/preview['review_id']/'preview.json',preview)
                write_json(self.root/'review.json',preview)
                self.mark_wait(False)
                return True
            preview.update(status='refined' if refined is not None else 'rejected',decision=decision,
                physics_steps_during_review=self.policy.t-preview['observed_step'])
            write_json(self.root/'reviews'/preview['review_id']/'preview.json',preview)
            write_json(self.root/'review.json',preview)
            if refined is None:
                job.update(review=entry,review_history=history)
                self.mark_wait(False);return False
            # Rebuild from the same paused measurement, not the old solver
            # curve or an already-executed delta. The original caller/event
            # retains its identity and receives the actual refined outcome.
            preserved={key:job[key] for key in ('request_id','event','result') if key in job}
            pose_intent=dict(arm=preview['args'].get('arm'),orientation_free=preview.get('orientation_free',False),
                terminal_wxyz=(preview.get('waypoints_map') or [[None]*7])[-1][3:])
            round_number=job.get('review_round',0)+1
            job.clear();job.update(preserved,name=refined['name'],args=refined['args'],
                review_requested=refined['review_requested'],review_round=round_number,
                review_pose_intent=pose_intent,
                review=entry,review_history=history)
            begin(self.policy,obs,job,self)
            job['start_step']=original_start
            if original_maximum is not None:job['maximum']=original_maximum
            if not job['review_requested'] and job['name'] in ('move_to','move_delta','move_waypoints'):
                planned=ensure_plan(self,obs,job)
                if planned['status']=='planned':
                    if not activate_candidate(self,obs,job,pose_override=False):
                        job.update(review_requested=True,
                            review_notice='No executable timed native candidate is available; refine or reject.')
                else:
                    job.update(review_requested=True,
                        review_notice='The revised primitive did not pass planning; review its native candidate before continuing.')
        self.mark_wait(False)
        return True

    def reviewed_action(self, obs, action):
        """Prime an already planned curve with its first native 5-sample interval."""
        p=self.policy;command=p.current
        if (getattr(self,'active',None) and self.active['name']=='move_waypoints'
                and not self.active.get('accepted_trajectory')):
            from mobilerua.manipulation.b1k.action_chunk import chunk_action
            return chunk_action(p,obs,action,self.active)
        if command is None or not command.get('curobo_trajectory'):return action
        if p.phase=='manipulation':
            target=np.asarray(command['subtargets'][command['subphase']])
            angles,_=p.curobo_arm_target(obs,command,target)
            if not command.get('curobo_whole_body'):
                if command['arm']=='left':action[7:15]=angles
                else:action[17:25]=angles
        elif p.phase=='posture':p.curobo_posture_target(obs,command)
        else:return action
        if command.get('curobo_body_sample') is not None:
            from mobilerua.manipulation.b1k.whole_body_execution import apply_whole_body_sample
            action=apply_whole_body_sample(p,command,action)
        return action

    def tick(self, obs, action):
        p=self.policy;self.update(obs)
        published=self.publish_request_failure()
        if self.execution_stalled(obs):return p.hold(obs)
        if read(self.root/'finish.json').get('session_id')==self.session:
            self.cancelled.set();self.abort_jobs(obs,dict(ok=False,reached=False,status='agent_finished'))
            p.done=True;self.mark_wait(False);return p.hold(obs)
        if self.cancelled.is_set() or (self.root/'cancel.json').exists():
            self.cancelled.set();(self.root/'cancel.json').unlink(missing_ok=True)
            self.abort_jobs(obs,dict(ok=False,reached=False,status='cancelled',reason='agent cancelled'))
        if self.active:
            self.mark_execution_started(self.active)
            result=outcome(p,obs,self.active,self)
            if result is None:
                self.mark_wait(False)
                return self.active['roboharness'].action if 'roboharness' in self.active else action
            planner=getattr(getattr(p,'nav',None),'curobo_navigation',None)
            native=getattr(planner,'last_result',None)or{}
            if (getattr(p,'config',{}).get('primitive_review_enabled',False)
                    and self.active.get('review_history')and self.active['name'].startswith('navigate')
                    and native.get('status')in('blocked','planning_failed','unreachable')
                    and result.get('status')in('blocked','planning_failed','unreachable')):
                job=self.active
                job.update(review_requested=True,review_round=job.get('review_round',0)+1,
                    _navigation_planning_failure=native,
                    review_notice='Native navigation planning failed; refine the route or reject.')
                try:
                    if self.review_motion(obs,job):return self.reviewed_action(obs,p.hold(obs))
                    result=dict(ok=False,reached=False,status='review_rejected',reason='Review cancelled',
                        steps_used=p.t-job['start_step'])
                except Exception as error:
                    result=dict(ok=False,reached=False,status='rejected',reason=str(error),
                        steps_used=p.t-job['start_step'])
            self.finish_active(obs,result)
            published=True
            action=p.hold(obs);action[:3]=0.
        startup=getattr(p,'startup_home',None)
        if startup is not None and startup.active:
            self.publish('initializing_home');self.mark_wait(False);return action
        gate=p.torso_gate
        if gate.enabled and (gate.active or gate.state=='pending'):
            self.mark_wait(False);return action
        if not published:self.publish('waiting')
        idle_started=time.monotonic()
        while not self.closed:
            from mobilerua.runtime.b1k.replay_sync import poll as replay_sync_poll
            replay_sync_poll(self, read)
            self.publish_request_failure()
            if read(self.root/'finish.json').get('session_id')==self.session:
                self.cancelled.set();self.abort_jobs(obs,dict(ok=False,reached=False,status='agent_finished'))
                p.done=True;self.mark_wait(False);return p.hold(obs)
            if (self.root/'cancel.json').exists():
                self.cancelled.set();(self.root/'cancel.json').unlink();self.abort_jobs(obs,dict(ok=False,reached=False,status='cancelled'))
            with self.cv:
                job,self.pending=self.pending,None
            if job is not None:
                if self.cancelled.is_set():
                    job['result']=dict(interrupted=True,status='cancelled');job['event'].set();continue
                self.mark_wait(False);self.active=job
                try:
                    self.refresh_completed_localization()
                    self.state=public_state(p,obs)
                    begin(p,obs,job,self)
                    if 'roboharness' in job:
                        result=job['roboharness'].advance()
                        if result is not None:
                            self.finish_active(obs,result)
                            continue
                        return job['roboharness'].action
                    if not self.review_motion(obs,job):
                        self.finish_active(obs,dict(ok=False,reached=False,status='review_rejected',
                            reason=(job.get('review') or {}).get('reason','Review cancelled'),steps_used=0))
                        continue
                except Exception as error:
                    self.finish_active(obs,dict(ok=False,reached=False,status='rejected',reason=str(error),steps_used=0))
                    continue
                held=p.hold(obs);q=np.asarray(obs['proprio'])
                held[3:7]=q[57:61];held[7:15]=q[3:11];held[17:25]=q[30:38]
                held[:3]=0.
                held=self.reviewed_action(obs,held)
                return p.bounded_action(obs,held) if hasattr(p,'bounded_action') else held
            request=read(self.root/'request.json')
            if request and request.get('session_id')!=self.session:
                raise ValueError('Primitive request session mismatch')
            if (request and request['request_id'] not in self.seen and self.active is None
                    and self.pending is None and self.request_failure is None
                    and (self.cell_thread is None or not self.cell_thread.is_alive())):
                self.seen.add(request['request_id']);self.mark_wait(False)
                self.cell_thread=threading.Thread(target=self._execute,args=(request,),daemon=True)
                self.cell_thread.start()
            thinking=self.cell_thread is None or not self.cell_thread.is_alive()
            self.mark_wait(thinking)
            idle_limit=p.config.get('primitive_agent_idle_timeout_seconds')
            if thinking and idle_limit is not None and time.monotonic()-idle_started>float(idle_limit):
                p.done=True;self.mark_wait(False);return p.hold(obs)
            with self.cv:self.cv.wait(.05)
        self.mark_wait(False);return p.hold(obs)

    def close(self):
        # Do not join the cell here: it may be awaiting this control-thread ack.
        with self.cv:
            self.closed=True;self.cancelled.set()
        self.mark_wait(False)
        if self.obs is not None:
            self.abort_jobs(self.obs,dict(ok=False,reached=False,status='episode_finished'))
        else:
            with self.cv:
                for job in (self.active,self.pending):
                    if job is not None:
                        job['result']=dict(ok=False,reached=False,status='episode_finished');job['event'].set()
                self.active=None;self.pending=None
        with self.cv:
            if self.request_failure is not None:self.request_failure['ack'].set()
            self.cv.notify_all()
        self.close_initialization_images()
        if self.affordance is not None:self.affordance.close()
