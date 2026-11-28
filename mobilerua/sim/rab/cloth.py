"""Bind the upstream cloth owner in a fresh, task-owned native namespace."""
import json
import os
from pathlib import Path
import sys


def prepare(cfg,run):
    from robotagentbench.simulation import dedicated_delivery
    root=Path(cfg['source_root'])
    original=Path(cfg['environment_root'])/'sim/FullEval-cpu-20261029-v1/native-environment.json'
    environment=json.loads(original.read_text())
    environment['dependencies']['roots']['sdk']=cfg['sdk_site']
    native_environment=run/'native-environment.json'
    native_environment.write_text(json.dumps(environment,indent=2)+'\n')
    out=run/'Dedicated'
    plan=dedicated_delivery.cloth(
        assets=Path(cfg['environment_root'])/'sim/Assets-0.1.7',
        manifest=Path(cfg['simulator_source'])/'resources/assets-0.1.7.json',
        cloth_runtime=Path(cfg['runtime']),
        geometry_root=Path(cfg['environment_root'])/'sim/FullEval-cpu-20261029-v1/geometry-shapely-2.1.2',
        output=out,native_config=native_environment,gpu=cfg['gpu_index'],
        lock_root=Path(cfg['lock_root']))
    # This is the source owner's explicit alias recipe, realized only in our
    # newly configured Runtime. Shared source and asset trees remain read-only.
    for row in plan['source_aliases']:
        path,target=Path(row['path']),Path(row['target'])
        if not path.is_relative_to(cfg['runtime']):raise ValueError('Cloth alias must stay in this fresh Runtime')
        path.parent.mkdir(parents=True,exist_ok=True)
        path.symlink_to(target,target_is_directory=target.is_dir())
    cfg.update(owner_plan=str(out/'namespace-plan.json'),owner_config=str(out/'operator.json'),
               restored=str(out/'Restored'),allow_shared_gpu=False)


def platform_binding(cfg,environment):
    from robotagentbench.simulation.cloth_binding import NativeClothBinding
    from robotagentbench.simulation.cloth import config
    from robotagentbench.simulation.cloth.binding import admit
    def execute(admitted,*,options,workspace):
        environment.probe();admitted.verify_inputs()
        config.validate(admitted.launch,workspace,mounted=True)
        boundary=dict(input_roots=list(map(str,workspace.input_roots)),
            output_root=str(workspace.output_root),lock_root=str(workspace.lock_root))
        bootstrap=('import sys;sys.dont_write_bytecode=True;sys.path[:0]='+
            repr([cfg['source_root'],str(Path(config.__file__).resolve().parents[3]),cfg['extra_site'],cfg['sdk_site']])+ ';'+
            'from mobilerua.sim.rab.cloth import main;main(shared_gpu='+
            repr(bool(cfg.get('cloth_shared_gpu',False)))+',memory_budget_mib='+
            repr(cfg.get('memory_budget_mib',8192))+',admission_receipt='+
            repr(str(Path(cfg['run'])/'platform-compatibility/cloth-gpu-admission.json'))+')')
        argv=[str(environment.launcher),'-I','-S','-B','-c',bootstrap,
            str(admitted.launch_path),str(admitted.output),str(options.gpu),
            json.dumps(boundary),config.sha(admitted.launch_path)]
        os.execve(environment.launcher,argv,environment.environment(os.environ))
        raise RuntimeError('Fresh cloth handoff unexpectedly returned')
    return NativeClothBinding(admit,execute)


def execute(cfg,selection):
    from robotagentbench.simulation.cloth import launcher,binding
    operator=launcher.read_operator(Path(selection['owner_config']))
    original=binding.binding
    binding.binding=lambda environment:platform_binding(cfg,environment)
    try:
        return launcher.execute(operator,Path(selection['launch']),Path(selection['native_output']))
    finally:
        binding.binding=original


def bind_shared_gpu(module, *, receipt, memory_budget_mib):
    """Override only the supervisor's lease admission; retain its physical child."""
    import subprocess
    original=module.acquire_gpu
    def acquire(index, **kwargs):
        kwargs['allow_shared_gpu']=True
        lease=original(index,**kwargs)
        try:
            free=int(subprocess.check_output(['nvidia-smi','--id',lease.uuid,
                '--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())
            if free < memory_budget_mib+5120:
                raise RuntimeError('Shared cloth GPU no longer has its allocated memory headroom')
            path=Path(receipt);path.parent.mkdir(parents=True,exist_ok=True)
            record=dict(owner=cfg.get('owner', 'operator'),gpu_uuid=lease.uuid,sharing_mode='shared',
                original_exclusive_admission_overridden=True,memory_free_mib=free,
                memory_budget_mib=memory_budget_mib,native_lease_evidence=lease.evidence,
                physical_child_modified=False,physics_scoring_modified=False,
                native_control_hz=20,native_physics_hz=60,substeps_per_control=3)
            path.write_text(json.dumps(record,indent=2)+'\n')
            return lease
        except BaseException:
            lease.close()
            raise
    module.acquire_gpu=acquire


def main(*, shared_gpu=False, memory_budget_mib=8192, admission_receipt=None):
    # The native supervisor is a fresh interpreter; keep its original lease,
    # physics subprocess and completion receipt. Only the NVML identity query
    # changes from a host index to the already isolated, assigned UUID.
    from robotagentbench.simulation import gpu
    from mobilerua.sim.rab.devices import bind_gpu_identity
    bind_gpu_identity(gpu,os.environ['CUDA_VISIBLE_DEVICES'])
    if shared_gpu:
        bind_shared_gpu(gpu,receipt=admission_receipt,memory_budget_mib=memory_budget_mib)
    from robotagentbench.simulation.cloth.supervisor import main as supervise
    supervise()


if __name__=='__main__':main()
