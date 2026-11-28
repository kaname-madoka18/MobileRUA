"""Bind public SimulationApp options and all Kit writable paths to this worker."""
import json
import os
from pathlib import Path
import shutil
import sys
from mobilerua.config.b1k.paths import repo_path


def link_texture_cache(seed, run):
    """Reuse the configured texture cache without copying its contents."""
    seed=Path(seed).absolute()
    if not seed.is_dir():raise ValueError('Texture cache seed must be an explicitly configured directory')
    target=Path(run)/'kit/global/cache/texturecache'
    target.parent.mkdir(parents=True,exist_ok=True)
    if not target.is_symlink() and target.exists():
        # Preserve caches produced by an earlier launch of this same worker.
        mode='existing_directory'
    else:
        relative=os.path.relpath(seed,target.parent)
        if target.is_symlink() and os.readlink(target)!=relative:target.unlink()
        if not target.is_symlink():target.symlink_to(relative,target_is_directory=True)
        mode='relative_symlink'
    record=dict(mode=mode,path=str(target),source=str(seed),copied=False,
        relative_target=os.readlink(target) if target.is_symlink() else None)
    (Path(run)/'texture_cache_binding.json').write_text(json.dumps(record,indent=2)+'\n')
    return record


def install():
    run=Path(os.environ["SIM_WORKER_DIR"])
    for folder in ("kit","kit/cache","kit/data","kit/logs","kit/config"):
        (run/folder).mkdir(parents=True,exist_ok=True)
    if os.environ.get('SIM_ISAAC_TEXTURE_SEED'):
        link_texture_cache(os.environ['SIM_ISAAC_TEXTURE_SEED'],run)
    os.environ.update(OMNI_KIT_ACCEPT_EULA="YES", OMNIGIBSON_HEADLESS="1", OMNIGIBSON_GPU_ID="0",
        OMNIGIBSON_APPDATA_PATH=str(run/"kit"),
        OMNIGIBSON_DATA_PATH=str(repo_path(os.environ.get('OMNIGIBSON_DATA_PATH','data/datasets'))))
    import isaacsim
    # OmniGibson copies its experience into EXP_PATH at every start. Give it
    # a worker-local apps tree with the original relative extension layout.
    isaac_root = Path(os.environ["ISAAC_PATH"])
    writable_root = run / "isaac"
    writable_root.mkdir(exist_ok=True)
    for child in isaac_root.iterdir():
        target = writable_root / child.name
        if child.name == "apps":
            shutil.copytree(child, target, symlinks=True, dirs_exist_ok=True)
        elif not target.exists():
            target.symlink_to(child, target_is_directory=child.is_dir())
    os.environ["EXP_PATH"] = str(writable_root / "apps")
    original=isaacsim.SimulationApp
    def application(config=None,*args,**kwargs):
        settings=dict(config or {})
        settings.update(active_gpu=int(os.environ["SIM_RENDER_INDEX"]),physics_gpu=0,multi_gpu=False,
                        headless=True,limit_cpu_threads=4,sync_loads=True)
        from mobilerua.sim.b1k.r1_pro_compat import evaluator_extra_args
        settings["extra_args"]=list(settings.get("extra_args",[]))+evaluator_extra_args(4)+[
            "--portable-root",str(run/"kit"),
            "--/app/userDataPath="+str(run/"kit/data"),
            "--/app/userConfigPath="+str(run/"kit/config/user.config.json"),
            "--/app/cachePath="+str(run/"kit/cache"),
            "--/log/file="+str(run/"kit/logs/kit.log")]
        if os.environ.get('SIM_ISAAC_EXTENSION_PATH'):
            settings['extra_args'] += ['--ext-folder', os.environ['SIM_ISAAC_EXTENSION_PATH'],
                '--/app/extensions/registryEnabled=false', '--/app/extensions/syncRegistryOnStartup=false']
        (run/"simulation_app_binding.json").write_text(json.dumps(settings,indent=2,default=str)+"\n")
        app=original(settings,*args,**kwargs)
        import carb
        actual={"active_gpu":carb.settings.get_settings().get('/renderer/activeGpu'),
                "physics_gpu":carb.settings.get_settings().get('/physics/cudaDevice')}
        (run/"actual_device_settings.json").write_text(json.dumps(actual,indent=2)+"\n")
        if actual["active_gpu"]!=int(os.environ["SIM_RENDER_INDEX"]):
            raise RuntimeError("Isaac renderer did not use the selected Vulkan ordinal")
        return app
    isaacsim.SimulationApp=application


def defer_behavior_temp_cleanup():
    """NFS cannot remove USD files while Kit still has their descriptors open."""
    import omnigibson as og
    worker = Path(os.environ['SIM_WORKER_DIR'])
    temporary = Path(og.tempdir).resolve(strict=True)
    temporary.relative_to(worker / 'tmp')
    def deferred(*args, **kwargs):
        (worker / 'deferred_cleanup.json').write_text(json.dumps({'path': str(temporary),
            'reason': 'Remove only after all worker processes and USD handles have exited'}) + '\n')
        og.log.info('Task supervisor will remove the owned NAS tempdir after worker exit: %s', temporary)
    og.cleanup = deferred
