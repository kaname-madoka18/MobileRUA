"""Controller-side cuRobo process owner, with bounded RPC and snapshot uploads."""
from __future__ import annotations

import json
import hashlib
import copy
from multiprocessing.connection import Client
import os
from pathlib import Path
import secrets
import subprocess
import threading
import time

import numpy as np
from mobilerua.config.b1k.paths import ROOT
from mobilerua.robots.r1_pro.base_frame import observed_base_attitude
from mobilerua.planning.b1k.common.curobo_transport import encode, decode
from mobilerua.perception.mapping.common.torch_voxel_map import cuda_visibility_for_child


def remote_path(path):
    from mobilerua.config.b1k.paths import repo_path, remote_path as resolve_remote
    return resolve_remote(repo_path(path))


class LazyCuRoboClient:
    """The evaluator resets a newly constructed policy before its first act.

    Defer the expensive worker until that first actual command, so initial
    construction/reset does not import Torch and build the robot twice.
    """
    def __init__(self,config,directory,urdf_path):
        if not Path(remote_path(config['curobo_python'])).is_file():
            raise FileNotFoundError('cuRobo isolated interpreter missing')
        self.args=(config,directory,urdf_path)
        self.client=None;self.closed=False
        self.mapper_owner_id=secrets.token_hex(16)
        self._initialization_lock=threading.Lock()
        self._mapper_initialization_lock=threading.Lock()
        self._mapper_client=None
        self.control_restarts=0

    @property
    def config(self):
        return self.args[0]

    @property
    def report(self):
        return self.client.report if self.client is not None else {'backend':'curobo_v2','status':'pending_first_control'}

    def _get(self):
        with self._initialization_lock:
            if self.closed:raise RuntimeError('cuRobo worker is closed')
            if self.client is not None and getattr(self.client,'_closed',False):
                self.client=None;self.control_restarts+=1
            if self.client is None:
                config,directory,urdf=self.args
                if self.control_restarts:
                    directory=Path(directory)/f'control_recovery_{self.control_restarts:03d}'
                    # The simulator's prewarmed service may still be inside the
                    # expired solve. A new peer of that listener is not recovery.
                    config={**config,'curobo_persistent_worker':False}
                    config.pop('curobo_service',None)
                # Rebuild at most once for this call; the failed command itself
                # is never replayed. sync() uploads the current observed world.
                self.client=CuRoboClient(config,directory,urdf)
                if self.closed:
                    self.client.close()
                    raise RuntimeError('cuRobo worker closed during initialization')
            return self.client

    def _get_mapper(self):
        # Mapping has its own process and epoch. A timed-out motion planner
        # must not close it or invalidate live CUDA geometry references.
        with self._mapper_initialization_lock:
            if self.closed:raise RuntimeError('cuRobo worker is closed')
            if self._mapper_client is None:
                config,directory,urdf=self.args
                config={**config,'curobo_mapper_only':True,'curobo_persistent_worker':False,
                    'self_mask_gpu_physical_index':config.get('curobo_mapper_gpu_physical_index',
                        config['self_mask_gpu_physical_index']),
                    'curobo_request_timeout_seconds':max(3600.,config.get('curobo_request_timeout_seconds',120.))}
                config.pop('curobo_service',None)
                self._mapper_client=CuRoboClient(config,Path(directory)/'mapper',urdf)
                if self.closed:
                    self._mapper_client.close();raise RuntimeError('cuRobo worker closed during mapper initialization')
            return self._mapper_client

    def call(self,operation,**kwargs):
        if operation in ('mapper_apply','mapper_begin_epoch'):
            return self._get_mapper().call(operation,**kwargs)
        return self._get().call(operation,**kwargs)
    def sync(self,nav):return self._get().sync(nav)
    def navigation_start(self, **fields):return self._get().navigation_start(**fields)
    def route_planner(self):return self._get().route_planner()
    def route_snapshot(self):return self._get().route_snapshot()
    def close(self):
        self.closed=True
        if self.client is not None:self.client.close()
        if self._mapper_client is not None:self._mapper_client.close()


class CuRoboClient:
    def __init__(self, config, directory, urdf_path):
        config=dict(config,curobo_compiled_cache_dir=remote_path(config.get(
            'curobo_compiled_cache_dir',ROOT/'cache/curobo_compiled')))
        self.config, self.directory = config, Path(directory)
        self.directory.mkdir(parents=True,exist_ok=True)
        self.connection = self.process = None
        self.lock = threading.Lock()
        self.urdf_path=urdf_path
        self._mapper_client=None
        self.mapper_owner_id=secrets.token_hex(16)
        self._route_planner=None
        self._route_snapshot=None
        self._mapper_initialization_lock=threading.Lock()
        self.report = {'backend':'curobo_v2','status':'starting'}
        self._revision = None
        self._closed = False
        self._owns_worker=not bool(config.get('curobo_service'))
        self._key_file=None
        shared=config.get('curobo_service')
        if shared:
            self._socket=Path(shared['socket'])
            key=Path(shared['auth_file']).read_bytes()
            self.log=None
            try:
                self.connection=Client(str(self._socket),family='AF_UNIX',authkey=key)
                if not self.connection.poll(float(config.get('curobo_startup_timeout_seconds',240.))):
                    raise TimeoutError('Persistent cuRobo readiness timed out')
                self.report=self.connection.recv()
                if self.report.get('ready') is not True:raise RuntimeError('Persistent cuRobo is unavailable')
                self.call('reset_session',session_id=config.get('human_session_id'))
            except BaseException:
                self.close();raise
            return
        self._socket = Path('/dev/shm')/f'h5-cu-{os.getpid()}-{secrets.token_hex(6)}.sock'
        python = remote_path(config['curobo_python'])
        if not Path(python).is_file():raise FileNotFoundError('cuRobo isolated interpreter missing: '+python)
        path = self.directory/'config.json'
        path.write_text(json.dumps(config))
        env = os.environ.copy()
        physical = config.get('self_mask_gpu_physical_index')
        if physical is None:raise ValueError('cuRobo needs the allocated physical GPU index')
        env['CUDA_VISIBLE_DEVICES'] = cuda_visibility_for_child(physical)
        key = secrets.token_bytes(32)
        env['CUROBO_IPC_KEY'] = key.hex()
        persistent=bool(config.get('curobo_persistent_worker'))
        if persistent:
            self._key_file=self._socket.with_suffix('.key')
            descriptor=os.open(self._key_file,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
            with os.fdopen(descriptor,'wb') as secret:secret.write(key)
        cache = remote_path(config['curobo_cache_dir'])
        for name in ('CUROBO_CACHE_DIR','WARP_CACHE_PATH','TORCHINDUCTOR_CACHE_DIR','NUMBA_CACHE_DIR'):
            env[name] = str(Path(cache)/name.lower())
            Path(env[name]).mkdir(parents=True,exist_ok=True)
        env['CUDA_HOME'] = config.get('curobo_cuda_home',os.environ.get('CUDA_HOME','/usr/local/cuda'))
        env['PATH'] = env['CUDA_HOME']+'/bin:'+env.get('PATH','')
        self.log = (self.directory/'worker.log').open('ab')
        root = ROOT
        try:
            command=[python,'-u','-m','mobilerua.planning.b1k.common.curobo_process',
                '--socket',str(self._socket),'--config',str(path),
                '--directory',str(self.directory),'--urdf',remote_path(urdf_path)]
            if persistent:command.append('--persistent')
            self.process = subprocess.Popen(command,
                cwd=root,env=env,stdout=self.log,stderr=subprocess.STDOUT)
            deadline = time.monotonic()+float(config.get('curobo_startup_timeout_seconds',240.))
            while not self._socket.exists():
                if self.process.poll() is not None:raise RuntimeError(f'cuRobo worker exited {self.process.returncode}; see {self.directory}/worker.log')
                if time.monotonic() >= deadline:raise TimeoutError('cuRobo startup timed out')
                time.sleep(.05)
            self.connection = Client(str(self._socket),family='AF_UNIX',authkey=key)
            if not self.connection.poll(max(.01,deadline-time.monotonic())):raise TimeoutError('cuRobo readiness timed out')
            self.report = self.connection.recv()
            if self.report.get('ready') is not True:raise RuntimeError('cuRobo did not pass worker initialization')
            if persistent:
                self.connection.close();self.connection=None
        except BaseException:
            self.close()
            raise

    def call(self, operation, **fields):
        # History replay may take seconds. Its socket, lock, CUDA context and
        # process must not serialize the 6Hz collision/control RPCs.
        if operation in ('mapper_apply','mapper_begin_epoch') and not self.config.get('curobo_mapper_only',False):
            return self._get_mapper_client().call(operation,**fields)
        with self.lock:
            if self._closed:raise RuntimeError('cuRobo worker is closed')
            self.connection.send(encode({'operation':operation,**fields}))
            if not self.connection.poll(float(self.config.get('curobo_request_timeout_seconds',120.))):
                self.close();raise TimeoutError('cuRobo solver timed out; controller must stop')
            reply = self.connection.recv()
            if not reply.get('ok'):raise RuntimeError('cuRobo: '+reply.get('error','invalid reply'))
            result=decode(reply['result'])
            if operation=='update_world':
                previous=getattr(self,'_route_snapshot',None)
                changed=(previous is None or previous['map_revision']!=fields['map_revision'])
                keys=(np.asarray(fields['occupied_keys'],np.int64).reshape(-1,3).copy()
                    if changed else previous['occupied_keys'])
                self._route_snapshot=dict(occupied_keys=keys,
                    map_revision=copy.deepcopy(fields['map_revision']),pose=copy.deepcopy(fields['pose']),
                    held_objects=copy.deepcopy(fields.get('held_objects',[])),
                    base_attitude=copy.deepcopy(fields.get('base_attitude',[0.,0.,0.])))
        if operation=='reset_session':
            self._revision=None;self._sync_key=None
            self._route_snapshot=None
            if self._mapper_client is not None:
                self._mapper_client.call('reset_session',**fields)
        if (operation in ('base_plan','body_plan') and fields.get('collision_cost_only')
                and not self.config.get('curobo_route_only',False)
                and self.config.get('curobo_release_idle_route_planners',True)):
            # Review retains the decoded route, not the GPU search model.
            # The preceding RPC lock has been released before this cleanup.
            result['resource_cleanup']=self.call('release_route_planners')
        return result

    def route_snapshot(self):
        if self._route_snapshot is None:raise RuntimeError('Global planning needs a synchronized observed world')
        return copy.deepcopy(self._route_snapshot)

    def navigation_start(self, **fields):
        return self.call('navigation_start', **fields)['start_collision_exclusion']

    def route_planner(self):
        if self._closed:raise RuntimeError('cuRobo worker is closed')
        if self._route_planner is None:
            from mobilerua.planning.navigation.common.curobo_route_planner import AsyncRoutePlanner
            config={**self.config,'curobo_persistent_worker':False,'curobo_route_only':True}
            config.pop('curobo_service',None)
            self._route_planner=AsyncRoutePlanner(lambda:CuRoboClient(
                config,self.directory/'route_planner',self.urdf_path),
                release_after_plan=bool(config.get('curobo_release_idle_route_planners',True)))
        return self._route_planner

    def _get_mapper_client(self):
        with self._mapper_initialization_lock:
            if self._closed:raise RuntimeError('cuRobo worker is closed')
            if self._mapper_client is None:
                config={**self.config,'curobo_mapper_only':True,'curobo_persistent_worker':False,
                    'self_mask_gpu_physical_index':self.config.get('curobo_mapper_gpu_physical_index',
                        self.config['self_mask_gpu_physical_index']),
                    'curobo_request_timeout_seconds':max(3600.,self.config.get('curobo_request_timeout_seconds',120.))}
                config.pop('curobo_service',None)
                self._mapper_client=CuRoboClient(config,self.directory/'mapper',self.urdf_path)
                if self._closed:
                    self._mapper_client.close()
                    raise RuntimeError('cuRobo mapper closed during initialization')
            return self._mapper_client

    @staticmethod
    def _geometry_allocation_binding(physical_index):
        from mobilerua.perception.mapping.common.torch_voxel_map import _managed_allocation_uuid
        # A live worker cannot migrate between allocations or CUDA ordinals.
        # Re-read the small manifest so a stale/replaced allocation still fails.
        names=('CUDA_VISIBLE_DEVICES','NVIDIA_VISIBLE_DEVICES','CUDA_DEVICE_ORDER',
            'SIM_TASK_MANIFEST','SIM_RUN_ID','INVOCATION_ID')
        return (os.getpid(),physical_index,*(os.environ.get(name) for name in names),
            _managed_allocation_uuid(physical_index))

    def _geometry_cuda_device(self):
        from mobilerua.perception.mapping.common.torch_voxel_map import cuda_device_for_physical
        physical_index=int(self.config['self_mask_gpu_physical_index'])
        binding=self._geometry_allocation_binding(physical_index)
        cached=getattr(self,'_verified_geometry_device',None)
        if cached is not None:
            if binding!=cached[0]:
                raise RuntimeError('CUDA allocation changed during a live cuRobo session')
            return cached[1],True
        # Keep the first real NVML/UUID check, including its error paths. Only
        # the process-local mapping is cached, never map revisions or geometry.
        device=cuda_device_for_physical(physical_index)
        if binding!=self._geometry_allocation_binding(physical_index):
            raise RuntimeError('CUDA allocation changed while verifying the device')
        self._verified_geometry_device=(binding,device)
        return device,False

    def sync(self, nav):
        began=time.perf_counter()
        device=None;device_cached=None;filter_seconds=0.
        if getattr(nav,'postprocess_backend',None)=='torch':
            device,device_cached=self._geometry_cuda_device()
        device_seconds=time.perf_counter()-began
        flags=(getattr(nav,'last_obs',None) or {}).get('gripper_holding')
        envelopes_enabled=getattr(nav,'held_envelopes_enabled',True)
        if not envelopes_enabled:
            # Explicitly disabled means no fitted, cached or fallback spheres.
            # Keep public contact estimation independent of collision geometry.
            nav.held_objects=[]
            self._holding_flags=np.zeros(2,bool);self._held_since={}
        if flags is not None and envelopes_enabled:
            flags=np.asarray(flags,bool)
            if flags.shape!=(2,):raise ValueError('Expected two public holding flags')
            commands=getattr(nav,'primitive_gripper_commands',None)
            if commands is not None:
                # The new explicit OPEN supersedes the previous observation's
                # contact heuristic before the first guarded physical step.
                # No simulator attachment or object state is queried/changed.
                flags=flags & np.array([commands[a]<0 for a in ('left','right')])
            held=[]
            metadata=getattr(nav,'capture_self_mask_metadata',None) or {}
            previous=getattr(self,'_holding_flags',np.zeros(2,bool))
            since=getattr(self,'_held_since',{})
            last_clear=getattr(self,'_not_holding_step',{})
            for arm,on,before in zip(('left','right'),flags,previous):
                # A capture can acquire contact between two controller ticks.
                # Accept that capture after the last non-contact observation,
                # rather than rejecting it just because it predates this tick.
                if on and not before:since[arm]=last_clear.get(arm,nav.current_step-1)+1
                if not on:last_clear[arm]=nav.current_step
            self._holding_flags=flags.copy();self._held_since=since;self._not_holding_step=last_clear
            observed=metadata.get('held_envelopes',[])
            for arm,holding in zip(('left','right'),flags):
                if not holding:continue
                known=[v for v in nav.held_objects if v.get('arm')==arm and 'center' in v and 'radius' in v]
                measured=[v for v in observed if v.get('arm')==arm and metadata.get('step',-1)>=since.get(arm,0)]
                if not previous[0 if arm=='left' else 1]:known=[]
                # The mapper removes a 30cm EEF region while holding. Put that
                # same conservative volume back into collision space until a
                # visually grounded envelope is explicitly supplied.
                frozen=[v for v in known if v.get('frozen_in_eef')]
                # A rigid attachment keeps the same geometry in EEF space.
                # Refitting it as the camera turns can absorb nearby mirrors
                # or furniture into the payload and permanently block motion.
                fitted=[dict(v,frozen_in_eef=True) for v in measured]
                held.extend(frozen or fitted or known or [dict(arm=arm,center=[0.,0.,0.],radius=.30,
                    source='public_holding_flag_30cm_gripper_region')])
            nav.held_objects=held
        revision = (getattr(nav,'map_epoch',0),getattr(nav,'_fusion_revision',nav.map_version),
            getattr(nav,'geometry_revision',0),nav.voxels.total_stats['updates'])
        contact_filter=(getattr(nav,'collision_snapshot_filter',None)
            if envelopes_enabled else None)
        if contact_filter is not None:revision=(*revision,contact_filter.revision(nav))
        # The world is recentered on 50cm cells, and EEF-local attachments are
        # rigid. Fresh collision queries still receive current pose/joints;
        # only skip uploads that cannot change either collision model.
        world_cell=tuple(np.floor(np.asarray(nav.pose)[:2]/.5).astype(np.int64))
        payload=tuple((v['arm'],tuple(v['center']),float(v['radius'])) for v in nav.held_objects)
        attitude=tuple(observed_base_attitude(getattr(nav,'last_obs',None)))
        sync_key=(revision,world_cell,payload,attitude)
        if getattr(self,'_sync_key',None)==sync_key:return self.report
        # The worker needs a small occupied-key array only once per map update.
        # GPU snapshots stay on CUDA through selection and area opening.
        keys = np.empty((0,3),np.int64)
        if revision != self._revision:
            if getattr(nav,'postprocess_backend',None) == 'torch':
                from mobilerua.perception.mapping.common.torch_layered_bev import area_opening_tensor
                import torch
                filtering_began=time.perf_counter()
                tensors = nav.voxels.geometry_tensors(device=device)
                k,states,_,zmax = tensors
                size = float(nav.voxels.resolution_xyz[2])
                top = torch.minimum((k[:,2]+1)*size,torch.where(torch.isfinite(zmax),zmax,(k[:,2]+1)*size))
                occupied = k[(states==2)&(top>.04)]
                keys = area_opening_tensor(occupied,int(self.config.get('navigation_minimum_component_voxels',8))).cpu().numpy()
                filter_seconds=time.perf_counter()-filtering_began
            else:
                from mobilerua.perception.mapping.common.layered_bev import area_opening
                k,states,_,zmax = nav.voxels.geometry_arrays()
                size = float(nav.voxels.resolution_xyz[2])
                top = np.minimum((k[:,2]+1)*size,np.where(np.isfinite(zmax),zmax,(k[:,2]+1)*size))
                keys = area_opening(k[(states==2)&(top>.04)],int(self.config.get('navigation_minimum_component_voxels',8)))
        if contact_filter is not None and revision!=self._revision:keys=contact_filter(nav,keys)
        if revision!=self._revision:
            # Capture/pose-refinement counters can advance without changing
            # any occupied box. Compare the effective, filtered geometry in
            # canonical order, including removals and empty snapshots.
            keys=np.asarray(keys,np.int64).reshape(-1,3)
            if len(keys):keys=keys[np.lexsort((keys[:,2],keys[:,1],keys[:,0]))]
            digest=hashlib.blake2b(keys.tobytes(),digest_size=16).hexdigest()
            world_revision=(getattr(nav,'map_epoch',0),digest)
        else:world_revision=self._world_revision
        world_changed=world_revision!=getattr(self,'_world_revision',None)
        collision_key=(world_revision,world_cell,payload,attitude)
        nav.collision_world_revision=collision_key
        extracted=time.perf_counter()
        diagnostic=dict(computed_at_step=getattr(nav,'current_step',None),
            device_resolution_seconds=device_seconds,device_resolution_cached=device_cached,
            filter_and_download_seconds=filter_seconds)
        if collision_key==getattr(self,'_collision_key',None):
            self._revision=revision;self._sync_key=sync_key
            nav.curobo_world_sync_report=dict(**diagnostic,uploaded=False,geometry_changed=False,
                extraction_seconds=extracted-began,rpc_seconds=0.,total_seconds=extracted-began)
            return self.report
        result = self.call('update_world',occupied_keys=keys if world_changed else np.empty((0,3),np.int64),
            map_revision=world_revision,
            pose=np.asarray(nav.pose).tolist(),held_objects=nav.held_objects,
            base_attitude=attitude)
        # The worker's revision describes the boxes it actually received,
        # rather than unrelated RGB-D capture counters.
        self._revision = revision
        self._world_revision=world_revision;self._collision_key=collision_key
        self._sync_key=sync_key
        self.report = result
        nav.curobo_world_sync_report=dict(**diagnostic,uploaded=True,geometry_changed=world_changed,
            extraction_seconds=extracted-began,rpc_seconds=time.perf_counter()-extracted,
            total_seconds=time.perf_counter()-began)
        return result

    def close(self):
        if self._closed:return
        self._closed = True
        if getattr(self,'_route_planner',None) is not None:self._route_planner.close()
        if self._mapper_client is not None:self._mapper_client.close()
        if self.connection is not None:
            try:self.connection.send({'operation':'close'})
            except (OSError,EOFError):pass
            self.connection.close()
        if self.process is not None:
            if self.connection is None and self._key_file is not None and self.process.poll() is None:
                # Only the owner has both this child handle and its private key.
                # A persistent listener may be stuck in a solve; reconnecting
                # here can block in authentication before any poll timeout.
                self.process.terminate()
            try:self.process.wait(timeout=2.)
            except subprocess.TimeoutExpired:
                self.process.terminate()
                try:self.process.wait(timeout=3.)
                except subprocess.TimeoutExpired:self.process.kill();self.process.wait(timeout=2.)
        if self._owns_worker:self._socket.unlink(missing_ok=True)
        if self._key_file is not None:self._key_file.unlink(missing_ok=True)
        if getattr(self,'log',None) is not None:self.log.close()


class CuRoboService:
    """Simulator-owned model cache, prewarmed while USD assets load."""
    def __init__(self,config,directory,urdf_path):
        started=time.time()
        self.client=CuRoboClient({**config,'curobo_persistent_worker':True},directory,urdf_path)
        self.descriptor=dict(socket=str(self.client._socket),auth_file=str(self.client._key_file),
            worker_pid=self.client.process.pid)
        warm=None
        try:
            warm=CuRoboClient({**config,'curobo_service':self.descriptor},Path(directory)/'warmup',urdf_path)
            warm.call('warmup_models')
        except BaseException:
            if warm is not None:warm.close();warm=None
            self.client.close()
            raise
        finally:
            if warm is not None:warm.close()
        (Path(directory)/'prewarm.json').write_text(json.dumps(dict(started_at=started,ready_at=time.time(),
            worker_pid=self.client.process.pid,mpc_cached=True),indent=2)+'\n')

    def close(self):self.client.close()
