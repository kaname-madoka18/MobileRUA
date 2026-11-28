"""Persistent B1K evaluator session and reload mailbox."""
import json
import os
from pathlib import Path
import time
from mobilerua.transport.b1k.files import write_json
from mobilerua.runtime.b1k.common.scene_runtime import source_paths, source_signature

def compatibility(config):
    ignored={'created_at','human_session_id','goals','categories','purpose','episode_seed','source_digest',
        'orbslam3_tracking_mailbox','curobo_service','curobo_deployment_manifest','curobo_deployment_manifest_path'}
    return {k:v for k,v in config.items() if k not in ignored}


def enabled(config):
    return bool(config.get('human_in_loop') and not config.get('subagent_rollout')
        and config.get('persistent_scene_enabled',True)
        and config.get('localization_backend')=='orbslam3_rgbd' and not config.get('grounding_enabled',False))


class SceneRuntime:
    def __init__(self,root,run,config,driver_bytes):
        self.root=Path(root).resolve();self.owner_run=Path(run).resolve();self.run=self.owner_run
        self.config=config;self.pending=None;self.state='loading';self.enabled=enabled(config)
        self.signature=source_signature(self.root,driver_bytes,driver_path='mobilerua/sim/b1k/worker.py')
        self.mailbox=self.owner_run/'scene_runtime_reload.json'
        self.pid=os.getpid()
        self.birth=Path(f'/proc/{self.pid}/stat').read_text().split(') ',1)[1].split()[19]
        self.publish('loading')

    def publish(self,state):
        self.state=state
        if not self.enabled:return
        value=dict(protocol='same_task_reset_v1',state=state,worker_pid=self.pid,start_ticks=self.birth,
            owner_run=str(self.owner_run),current_run=str(self.run),session_id=self.config.get('human_session_id'),
            source_signature=self.signature,compatibility=compatibility(self.config),
            task=self.config['tasks'][0]['name'],updated_at=time.time(),mailbox=str(self.mailbox))
        write_json(self.run/'scene_runtime.json',value)

    def poll(self):
        if not self.enabled:return None
        if self.pending is not None:return self.pending
        try:request=json.loads(self.mailbox.read_text())
        except FileNotFoundError:return None
        try:
            if request['session_id']!=self.config['human_session_id']:raise ValueError('Stale reload session')
            if request['source_signature']!=self.signature:raise ValueError('Reload code changed')
            run=Path(request['run']).resolve()
            if run.parent!=self.owner_run.parent or run==self.run:raise ValueError('Invalid reload destination')
            config=json.loads((run/'request.json').read_text())
            if not enabled(config) or compatibility(config)!=compatibility(self.config):
                raise ValueError('Reload configuration changed')
            self.pending=dict(run=run,config=config,requested_at=request['requested_at'],
                operation_id=request['operation_id'])
            self.publish('resetting')
            record=json.loads((self.owner_run/'remote_launcher_process.json').read_text())
            record.update(pid=self.pid,start_ticks=self.birth,owner_run=str(self.owner_run))
            write_json(run/'remote_launcher_process.json',record)
            write_json(run/'warm_reload_accepted.json',dict(operation_id=request['operation_id'],
                worker_pid=self.pid,accepted_at=time.time(),previous_run=str(self.run),owner_run=str(self.owner_run)))
        except (ValueError,KeyError,OSError) as error:
            write_json(self.owner_run/'scene_runtime_reload_error.json',dict(error=str(error),request=request))
        finally:self.mailbox.unlink(missing_ok=True)
        return self.pending

    def wait(self):
        if self.pending is None:self.publish('idle')
        while self.pending is None:
            self.poll()
            if self.pending is None:time.sleep(.1)
        value,self.pending=self.pending,None
        self.run,self.config=value['run'],value['config']
        self.publish('loading')
        return value

    def ready(self,curobo_pid=None):
        self.publish('running')
        if self.run!=self.owner_run:
            write_json(self.run/'warm_reload_ready.json',dict(worker_pid=self.pid,curobo_pid=curobo_pid,
                ready_at=time.time(),state_restore='official BatchedEvaluator.load_batch',
                requested_at=getattr(self,'reload_requested_at',None)))
