"""Harness-local adapters for the simulator's existing CPU state mirrors."""
from functools import wraps
import time


class NativeStageTiming:
    """Opt-in wall-time attribution; no GPU synchronization or clock changes."""
    def __init__(self, context, *, simulator=None,profile_path=None,profile_after=300,
                 profile_steps=0,profile_scope='context'):
        self.totals={}
        self._step_count=0;self._profile=None
        self._observed=set();self._pipeline_names=set();self._evaluator=None
        self._apply_count=0;self._profile_scope=profile_scope
        self._profile_after=profile_after;self._profile_steps=profile_steps
        if profile_scope not in ('context','apply_actions'):
            raise ValueError('Native profile scope must be context or apply_actions')
        if profile_path is not None and profile_steps:
            import cProfile
            self._profile=cProfile.Profile()
        self._profile_path=profile_path
        app=getattr(context,'_app',None)
        if app is not None:
            owner=self
            class AppTiming:
                def __getattr__(self,name):return getattr(app,name)
                def update(self,*args,**kwargs):
                    began=time.perf_counter()
                    try:return app.update(*args,**kwargs)
                    finally:
                        seconds,calls=owner.totals.get('kit_update',(0.,0))
                        owner.totals['kit_update']=(seconds+time.perf_counter()-began,calls+1)
            context._app=AppTiming()
        for name in ('step','render'):
            original=getattr(context,name)
            def measured(*args,original=original,name=name,**kwargs):
                began=time.perf_counter()
                capture=False
                if name=='step':
                    self._step_count+=1
                    capture=(self._profile is not None and profile_scope=='context'
                        and profile_after<self._step_count<=profile_after+profile_steps)
                    if capture:self._profile.enable()
                try:return original(*args,**kwargs)
                finally:
                    if capture:
                        self._profile.disable()
                        if self._step_count==profile_after+profile_steps:
                            self._profile.dump_stats(str(self._profile_path))
                    elapsed=time.perf_counter()-began
                    seconds,calls=self.totals.get(name,(0.,0))
                    self.totals[name]=(seconds+elapsed,calls+1)
            setattr(context,name,measured)
        if simulator is not None:
            for attribute,name in (('step','simulator_step'),
                    ('_non_physics_step','scene_state_update'),
                    ('_refresh_state_caches','state_cache_refresh')):
                self._observe(simulator,attribute,name)

    def _observe(self, owner, attribute, name):
        if owner is None or (id(owner),attribute) in self._observed:return
        original=getattr(owner,attribute,None)
        if not callable(original):return
        @wraps(original)
        def measured(*args,**kwargs):
            began=time.perf_counter();capture=False
            if name=='evaluator_apply_actions':
                self._apply_count+=1
                capture=(self._profile is not None and self._profile_scope=='apply_actions'
                    and self._profile_after<self._apply_count<=self._profile_after+self._profile_steps)
                if capture:self._profile.enable()
            try:return original(*args,**kwargs)
            finally:
                if capture:
                    self._profile.disable()
                    if self._apply_count==self._profile_after+self._profile_steps:
                        self._profile.dump_stats(str(self._profile_path))
                seconds,calls=self.totals.get(name,(0.,0))
                self.totals[name]=(seconds+time.perf_counter()-began,calls+1)
        setattr(owner,attribute,measured)
        self._observed.add((id(owner),attribute));self._pipeline_names.add(name)

    def bind_evaluator(self, evaluator):
        """Bind after metrics exist; observe calls without advancing the SDK."""
        if self._evaluator is evaluator:return
        self._observe(evaluator,'_apply_actions','evaluator_apply_actions')
        self._observe(evaluator,'_preprocess_obs','observation_preprocess')
        # Patch the actual environment, so delegated wrapper calls and internal
        # self.get_obs() both reach the same counter exactly once.
        environment=getattr(evaluator,'env',None);seen=set()
        while environment is not None and id(environment) not in seen:
            seen.add(id(environment))
            child=getattr(environment,'env',None)
            if child is None:break
            environment=child
        self._observe(environment,'step','environment_step')
        self._observe(environment,'get_obs','environment_observation')
        self._observe(getattr(environment,'task',None),'step','task_step')
        tiled=getattr(environment,'_tiled_sensor',None)
        self._observe(tiled,'get_obs','tiled_sensor_observation')
        for state in evaluator.instance_eval_states:
            robot=state.env_accessor.robot
            self._observe(robot,'apply_action','robot_apply_action')
            self._observe(robot,'get_proprioception','robot_proprioception')
            for sensor in getattr(robot,'sensors',{}).values():
                self._observe(sensor,'get_obs','sensor_observation')
            for metric in getattr(state,'metrics',()):
                self._observe(metric,'step','metric_'+type(metric).__name__)
        self._evaluator=evaluator

    def reset(self):self.totals.clear()

    def snapshot(self):
        steps,nsteps=self.totals.get('step',(0.,0));render,nrender=self.totals.get('render',(0.,0))
        kit,nkit=self.totals.get('kit_update',(0.,0))
        return dict(simulation_context_step_seconds=steps,render_call_seconds=render,
                    physics_and_context_seconds=max(0.,steps-render),
                    kit_update_seconds=kit,context_outside_kit_seconds=max(0.,steps-kit),
                    context_step_calls=nsteps,render_calls=nrender,kit_update_calls=nkit,
                    pipeline_stages={name:dict(seconds=self.totals.get(name,(0.,0))[0],
                        calls=self.totals.get(name,(0.,0))[1]) for name in sorted(self._pipeline_names)},
                    timing_scope='inclusive CPU wall time; no extra CUDA synchronization')


def install_toggle_cpu_cache(toggle_class=None):
    """Read ToggledOn's synchronized CPU mirror and mirror successful setters.

    TensorizedState.get_value already refreshes dirty caches before dispatching
    _get_value. The simulator copies the complete state tensor once per update
    and synchronizes before Python state consumers. ToggledOn overrides the
    base CPU reader with a GPU scalar read; this adapter restores the base
    contract, including immediate read-after-set semantics.
    """
    if toggle_class is None:
        from omnigibson.object_states.toggle import ToggledOn
        toggle_class = ToggledOn
    installed = toggle_class.__dict__.get('_harness_cpu_toggle_cache')
    if installed:
        return dict(installed, already_installed=True)
    if not hasattr(toggle_class, 'VALUES_CPU') or not callable(getattr(toggle_class, 'maybe_refresh_caches', None)):
        raise RuntimeError('ToggledOn lacks the synchronized TensorizedState CPU-cache lifecycle')
    original_get = toggle_class._get_value
    original_set = toggle_class._set_value

    @wraps(original_get)
    def cpu_get(self):
        mirror = self.VALUES_CPU
        if mirror is None:
            return original_get(self)  # Partial initialization only.
        row = self.obj.scene.idx
        column = self.OBJ_IDXS[self.obj.relative_prim_path]
        return bool(mirror[row, column].item())

    @wraps(original_set)
    def mirrored_set(self, new_value):
        result = original_set(self, new_value)
        if result and self.VALUES_CPU is not None:
            row = self.obj.scene.idx
            column = self.OBJ_IDXS[self.obj.relative_prim_path]
            self.VALUES_CPU[row, column] = 1.0 if new_value else 0.0
        return result

    toggle_class._get_value = cpu_get
    toggle_class._set_value = mirrored_set
    metadata = dict(enabled=True, adapter='existing_synchronized_toggle_cpu_mirror',
        source='TensorizedState global_update/dirty-cache refresh',
        per_object_gpu_scalar_reads=False, successful_setters_update_cpu_mirror=True)
    toggle_class._harness_cpu_toggle_cache = metadata
    return dict(metadata, already_installed=False)
