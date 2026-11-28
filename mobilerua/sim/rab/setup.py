"""Prepare a fresh saved room episode without a model, physical step or resampling."""
import argparse
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]


def prepare_native(cfg, run):
    """Restore a saved episode on its native host without starting physics."""
    root = Path(cfg['source_root'])
    sim_root = Path(cfg['simulator_source'])
    sys.path.insert(0, str(sim_root / 'src'))
    from robotagentbench.installation import configure
    from robotagentbench.simulation.saved_instance_release.restore import select
    from mobilerua.sim.rab.namespace import command
    import socket
    from mobilerua.runtime.rab.timing import span
    if cfg.get('host') and not cfg.get('approved_hosts'):
        cfg['approved_hosts'] = {socket.gethostname(): cfg['host']}
    timings=run/'preparation-phases.jsonl'
    manifest = json.loads((sim_root/'resources/assets-0.1.7.json').read_text())
    cfg['family'] = select(Path(cfg['release']), cfg['task'], cfg['saved_episode'])['state']['source_profile']
    with span(timings,'configure_runtime'):
        result = configure(manifest, Path(cfg['environment_root'])/'sim/Assets-0.1.7',
                           Path(cfg['runtime']), cfg['family'])
    (run/'logs/configure.json').write_text(json.dumps(result, indent=2)+'\n')
    Path(cfg['lock_root']).mkdir(parents=True, exist_ok=True)
    if cfg['family'] in ('failure_recovery','atomic_coffee'):
        from mobilerua.sim.rab.recovery import prepare
        prepare(cfg, run, manifest)
    elif cfg['family']=='cloth':
        from mobilerua.sim.rab.cloth import prepare
        prepare(cfg,run)
    (run/'deployment.json').write_text(json.dumps(cfg, indent=2)+'\n')
    os.environ.update(CUDA_VISIBLE_DEVICES='', NVIDIA_VISIBLE_DEVICES='void',
                      OMNI_KIT_ACCEPT_EULA='YES')
    modes = ('cache', 'restore') if Path(cfg['robot_calibration']).exists() else ('cache', 'restore', 'robot')
    for mode in modes:
        argv = command(cfg, [cfg['python'], '-P', '-B', str(root/'mobilerua/sim/rab/native_worker.py'),
                            mode, '--deployment', str(run/'deployment.json')])
        with span(timings,mode):
            with (run/'logs'/('prepare-'+mode+'.log')).open('w') as stream:
                result = subprocess.run(argv, stdout=stream, stderr=subprocess.STDOUT, timeout=1500)
            result.check_returncode()
        print(json.dumps(dict(mode=mode, returncode=result.returncode)), flush=True)
    selection = json.loads((Path(cfg['restored'])/'selection.json').read_text())
    cfg['native_output'] = selection['native_output']
    if cfg['family'] in ('failure_recovery','atomic_coffee','cloth'):
        from mobilerua.sim.rab.recovery import backing_path
        cfg['native_output'] = backing_path(cfg, selection['native_output'])
        cfg['owner_config'] = selection['owner_config']
        cfg['owner_inputs_sealed'] = True
    (run/'deployment.json').write_text(json.dumps(cfg, indent=2)+'\n')
    pmap = cfg.get('path_map')
    def _to_local(val):
        if isinstance(val, str) and isinstance(pmap, (list, tuple)) and len(pmap) == 2 and pmap[0] and pmap[1] and val.startswith(pmap[1]):
            return pmap[0] + val[len(pmap[1]):]
        return val
    local = {k: _to_local(v) for k, v in cfg.items()}
    local['native_output'] = _to_local(cfg['native_output'])
    (run/'deployment.local.json').write_text(json.dumps(local, indent=2)+'\n')
    Path(cfg['native_output']).parent.mkdir(parents=True, exist_ok=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',required=True,type=Path)
    parser.add_argument('--host',required=True)
    parser.add_argument('--task',default='clear_table_trash')
    parser.add_argument('--saved-episode',type=int,default=1)
    parser.add_argument('--gpu-index',type=int,default=0)
    parser.add_argument('--reuse-calibration',type=Path,help='Reuse a public standalone robot calibration from the same SDK and robot release')
    parser.add_argument('--environment-root',type=Path,default=ROOT.parent/'RobotAgentBench')
    parser.add_argument('--sdk-site',required=True)
    parser.add_argument('--runtime-seconds',type=int,default=7200)
    parser.add_argument('--local-native',action='store_true',
        help='Prepare on the simulation host using its existing SDK; no nested SSH')
    parser.add_argument('--memory-budget-mib',type=int,default=30000)
    parser.add_argument('--recovery-shared-gpu',action='store_true',
        help='Explicitly authorized shared Recovery deployment; preserve native physics and scoring')
    parser.add_argument('--atomic-shared-gpu',action='store_true',
        help='Use the original atomic worker shared-GPU option; preserve native physics and scoring')
    parser.add_argument('--cloth-shared-gpu',action='store_true',
        help='Explicit cloth deployment override: shared lease, original physical child and scoring')
    parser.add_argument('--source-commit',help='Version recorded by the exported candidate bundle')
    parser.add_argument('--support-z',type=float,
        help='Optional operator-known horizontal support height in map metres; never inferred from scene truth')
    parser.add_argument('--transport-port',type=int,default=0,
        help='Optional loopback HTTP bridge, accessed using an authorized SSH forward')
    parser.add_argument('--simulator-source',type=Path,
        required=True,
        help='External pinned RobotAgentBench repository root (fa207f52)')
    args=parser.parse_args()
    run=args.run.resolve()
    run.mkdir(parents=True,exist_ok=False)
    for name in('tmp','cache','logs','home','shm','transport'):(run/name).mkdir()
    from mobilerua.config.rab import remote_path as remote
    old=remote(args.environment_root.resolve())
    sim_src=remote(args.simulator_source.resolve())
    cfg=dict(source_root=remote(ROOT),simulator_source=sim_src,environment_root=old,run=remote(run),
        runtime=remote(run/'Runtime'),release=old+'/sim/SavedConfigurations-0.2.17/release.json',
        restored=remote(run/'Restored'),native_cache=remote(run/'native-cache'),
        native_output=remote(run/'Runtime/short_tasks/agent_probe_v1/deployment_release/source/agent_runs/mobilerua/native'),
        robot_calibration=remote(run/'robot_calibration.json'),sdk_site=args.sdk_site,
        extra_site=old+'/sim/.venv/lib/python3.11/site-packages',python=old+'/sim/.venv/bin/python',
        python_lib=old+'/sim/python311/lib',system_lib=old+'/sim/system-libs/usr/lib/x86_64-linux-gnu',
        lock_root=remote(ROOT/'.rab-runtime/native-locks'),transport=remote(run/'transport'),
        task=args.task,saved_episode=args.saved_episode,gpu_index=args.gpu_index,allow_shared_gpu=True,request_timeout_s=900,
        recovery_shared_gpu=args.recovery_shared_gpu,atomic_shared_gpu=args.atomic_shared_gpu,
        cloth_shared_gpu=args.cloth_shared_gpu,
        memory_budget_mib=args.memory_budget_mib)
    if args.reuse_calibration:
        import shutil
        shutil.copyfile(args.reuse_calibration, run/'robot_calibration.json')
    if args.support_z is not None:
        if not math.isfinite(args.support_z):parser.error('Invalid support height')
        cfg['support_z']=args.support_z
    if args.transport_port:
        if not 1024<=args.transport_port<=65535:parser.error('Invalid transport port')
        cfg['transport_port']=args.transport_port
        cfg['transport_endpoint']='http://127.0.0.1:'+str(args.transport_port)
    (run/'deployment.json').write_text(json.dumps(cfg,indent=2)+'\n')
    from mobilerua.config.rab import local_path as _lp; local={k:_lp(v) if isinstance(v,str) else v for k,v in cfg.items()}
    (run/'deployment.local.json').write_text(json.dumps(local,indent=2)+'\n')
    program='''import sys,json
from pathlib import Path
root=Path(ROOT_VALUE);sim_src=Path(SIM_VALUE);run=Path(RUN_VALUE)
sys.path[:0]=[str(root),str(sim_src/'src')]
cfg=json.loads((run/'deployment.json').read_text())
from mobilerua.sim.rab.setup import prepare_native
prepare_native(cfg,run)
'''.replace('ROOT_VALUE',repr(remote(ROOT))).replace('SIM_VALUE',repr(sim_src)).replace('RUN_VALUE',repr(remote(run)))
    if args.local_native:
        prepare_native(cfg,run)
    else:
        from mobilerua.runtime.b1k.simulation.ssh_transport import SSH
        ssh=SSH('root@'+args.host)
        result=subprocess.run(ssh.command(ssh.host,shlex.join(['python3','-B','-c',program])))
        if result.returncode:return result.returncode
    spec=dict(prefix=old+'/sim/.venv',cwd=remote(ROOT),memory_budget_mib=args.memory_budget_mib,
        runtime_seconds=args.runtime_seconds,cpu_quota='1600%',memory_max='96G',
        requires_vulkan_mapping=True,expand_worker_paths=True,
        commands=[[cfg['python'],'-B','-u','-m','mobilerua.sim.rab.broker_cli','--deployment',remote(run/'deployment.json')]],
        environment=dict(PYTHONPATH=remote(ROOT),CUDA_HOME='/usr/local/cuda-12.8',
            PATH='/usr/local/cuda-12.8/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin',
            OMNI_KIT_ACCEPT_EULA='YES',PYTHONDONTWRITEBYTECODE='1'),
        roles=['one original RAB simulation owner; CPU IK runs in the public coordinator'],
        sharing_mode='shared' if cfg['allow_shared_gpu'] else 'exclusive',
        source_commit=args.source_commit or subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip())
    (run/'simulation_spec.json').write_text(json.dumps(spec,indent=2)+'\n')
    print(json.dumps(dict(prepared=str(run),task=args.task,saved_episode=args.saved_episode,
                         native_started=False,model_started=False)))
    return 0


if __name__=='__main__':raise SystemExit(main())
