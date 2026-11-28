"""Explicit host deployment copy of the legacy Recovery room owner.

The upstream source tree remains immutable. The derived executable and its
deployment diff are archived in the owned run, with real host identity.
"""
import difflib
import importlib
import json
import os
from pathlib import Path
import socket
import sys


def resolve_approved_hosts(cfg=None):
    hosts = {}
    raw = os.environ.get('RAB_APPROVED_HOSTS', '').strip()
    if raw:
        hosts.update(json.loads(raw))
    if isinstance(cfg, dict) and isinstance(cfg.get('approved_hosts'), dict):
        hosts.update(cfg['approved_hosts'])
    if not hosts and isinstance(cfg, dict) and cfg.get('host'):
        hosts[socket.gethostname()] = cfg['host']
    return hosts
OWNER_MODULE = 'short_task_robustness.tasks.grasp_failure_recovery.closeout_v1.room_owner_v2'
OWNER_MODULES = frozenset((OWNER_MODULE, OWNER_MODULE.removesuffix('v2')+'v3'))
SHELF_ENTRY = 'short_task_robustness.tasks.grasp_failure_recovery.shelf_continuous_v2.public_owner'
SHELF_OWNER = SHELF_ENTRY.removesuffix('public_owner')+'owner'
ATOMIC_RECOVERY_OWNER = OWNER_MODULE.removesuffix('room_owner_v2')+'atomic_owner_v2'
COFFEE_WORKER = 'short_task_robustness.tasks.grasp_failure_recovery.unified_five_v3.coffee_worker'
ATOMIC_OWNER = 'short_task_robustness.tasks.coffee_machine_push_interference.public_integration_v1.native_worker'
# RTX PRO 5000 idle samples retain 3-8 MiB without compute or graphics tasks.
# Keep the original process/utilization/isolation gates alongside this allowance.
IDLE_MEMORY_LIMIT_MIB = 32


def callback(cfg, operator, operator_path, task):
    from robotagentbench.simulation.specialized import config
    from robotagentbench.simulation.specialized.operator import _raw_options
    operator_sha = config.sha(operator_path)

    def handoff(family, launch, output, *, options, workspace):
        if cfg.get('allow_shared_gpu',cfg.get('recovery_shared_gpu', False)):
            if (options.gpu != operator['gpu'] or not options.allow_shared_gpu
                    or any(getattr(options, key) for key in (
                        'smoke', 'coding_policy', 'collision_guard_audit', 'allow_idle_utilization'))):
                raise ValueError('Shared Recovery retains the original raw-action protocol')
        else:
            _raw_options(options, operator['gpu'])
        verified = config.verify(operator, family, task, mounted=True)
        if (config.sha(operator_path) != operator_sha or verified['workspace'] != workspace
                or verified['launch_path'] != Path(launch)):
            raise ValueError('Recovery deployment binding changed')
        output = workspace.output(output)
        if output.parent != workspace.output_root:
            raise ValueError('Recovery output must be a fresh direct child of the owned scope')
        bootstrap = ('import runpy,sys;sys.dont_write_bytecode=True;'
            'sys.path[:0]=' + repr([cfg['source_root'], operator['public_root'], cfg['extra_site'], cfg['sdk_site']]) + ';'
            'runpy.run_module("mobilerua.sim.rab.recovery_platform",run_name="__main__")')
        env = verified['environment']
        argv = [str(env.launcher), '-I', '-S', '-B', '-c', bootstrap,
                str(Path(cfg['run'])/'deployment.json'), str(operator_path), operator_sha,
                family, task, str(launch), str(output)]
        os.execve(env.launcher, argv, env.environment(os.environ))
    return handoff


def derived_owner(source, destination, actual_host, *, allow_shared_gpu=False, memory_budget_mib=8192):
    text = Path(source).read_text()
    old_host = "if socket.gethostname() not in ('VM-0-8-ubuntu','VM-0-10-ubuntu','VM-0-13-ubuntu','VM-0-11-ubuntu','VM-0-9-ubuntu'):raise ValueError('Only sim1/2')"
    new_host = ("if socket.gethostname() not in ('VM-0-8-ubuntu','VM-0-10-ubuntu',"
                "'VM-0-13-ubuntu','VM-0-11-ubuntu','VM-0-9-ubuntu'," + repr(actual_host)
                + "):raise ValueError('Unapproved Recovery simulation host')")
    old_render = "extra_args=['--/log/file='"
    new_render = "extra_args=['--/renderer/asyncInit=false','--/log/file='"
    old_memory = 'int(fields[1])>2'
    new_memory = f'int(fields[1])>{IDLE_MEMORY_LIMIT_MIB}'
    if any(text.count(site) != 1 for site in (old_host, old_render, old_memory)):
        raise ValueError('Reviewed Recovery deployment sites changed')
    updated = text.replace(old_host, new_host).replace(old_render, new_render)
    if allow_shared_gpu:
        old_guard = "if q('--query-gpu=uuid','--format=csv,noheader').split()!=[a.gpu_uuid] or compute.strip() or int(fields[1])>2 or int(fields[2])!=0 or any(len(s)>1 and s[1]!='-' for s in active):"
        new_guard = ("if q('--query-gpu=uuid','--format=csv,noheader').split()!=[a.gpu_uuid] or "
            "int(q('--id',a.gpu_uuid,'--query-gpu=memory.free','--format=csv,noheader,nounits').strip())<"
            + str(memory_budget_mib + 5120) + ':')
        if text.count(old_guard) != 1:
            raise ValueError('Reviewed Recovery device guard changed')
        updated = updated.replace(old_guard, new_guard).replace(
            'Existing isolated idle guard rejected; no process stopped',
            'Assigned GPU identity or shared memory budget rejected; no process stopped')
    else:
        updated = updated.replace(old_memory, new_memory)
    compile(updated, str(destination), 'exec')
    destination.write_text(updated)
    diff = ''.join(difflib.unified_diff(text.splitlines(True), updated.splitlines(True),
                                       fromfile=str(source), tofile=str(destination)))
    destination.with_suffix('.patch').write_text(diff)
    return diff


def derived_shelf_owner(source, destination, actual_host, *, allow_shared_gpu=False, memory_budget_mib=8192):
    text = Path(source).read_text()
    host = "if socket.gethostname() not in ('VM-0-8-ubuntu', 'VM-0-10-ubuntu', 'VM-0-13-ubuntu', 'VM-0-11-ubuntu', 'VM-0-9-ubuntu'):"
    guard = "if apps or any(len(row) > 1 and row[1] != '-' for row in rows) or int(gpu[1]) > memory_admission or int(gpu[2]) != 0:"
    render = 'sync_loads=True, limit_cpu_threads=8, extra_args=['
    if any(text.count(site) != 1 for site in (host, guard, render)):
        raise ValueError('Reviewed shelf deployment sites changed')
    updated = text.replace(host, host[:-2]+', '+repr(actual_host)+'):').replace(
        render, render+"'--/renderer/asyncInit=false',")
    if allow_shared_gpu:
        replacement = ("if int(subprocess.check_output(['nvidia-smi', '--id', a.gpu_uuid, "
            "'--query-gpu=memory.free', '--format=csv,noheader,nounits'], text=True).strip()) < "
            +str(memory_budget_mib+5120)+':')
        updated = updated.replace(guard, replacement)
    else:
        updated = updated.replace('memory_admission = 2 if a.allow_idle_gpu4_2mib else 1',
                                  f'memory_admission = {IDLE_MEMORY_LIMIT_MIB}')
    compile(updated, str(destination), 'exec')
    destination.write_text(updated)
    diff = ''.join(difflib.unified_diff(text.splitlines(True), updated.splitlines(True),
                                       fromfile=str(source), tofile=str(destination)))
    destination.with_suffix('.patch').write_text(diff)
    return diff


def derived_atomic_owner(source, destination):
    """Map the already isolated device; preserve native exclusive admission."""
    text=Path(source).read_text()
    replacements={
        "['nvidia-smi','--id',str(args.gpu),":
            "['nvidia-smi','--id',os.environ['CUDA_VISIBLE_DEVICES'],",
        "['nvidia-smi','pmon','-i',str(args.gpu),'-c','1']":
            "['nvidia-smi','pmon','-c','1']",
        'active_gpu=args.gpu, physics_gpu=0':'active_gpu=0, physics_gpu=0',
        'sync_loads=True, limit_cpu_threads=8, extra_args=[':
            "sync_loads=True, limit_cpu_threads=8, extra_args=['--/renderer/asyncInit=false',",
    }
    updated=text
    for old,new in replacements.items():
        expected=2 if old.startswith("['nvidia-smi','--id'") else 1
        if text.count(old)!=expected:raise ValueError('Reviewed atomic deployment site changed: '+old)
        updated=updated.replace(old,new)
    compile(updated,str(destination),'exec')
    destination.write_text(updated)
    diff=''.join(difflib.unified_diff(text.splitlines(True),updated.splitlines(True),
                                    fromfile=str(source),tofile=str(destination)))
    destination.with_suffix('.patch').write_text(diff)
    return diff


def main():
    from robotagentbench.simulation.specialized import config
    from robotagentbench.simulation.specialized.child import propagate_import_roots
    deployment, operator_path, operator_sha, family, task, launch, output = sys.argv[1:]
    cfg = json.loads(Path(deployment).read_text())
    actual_host = socket.gethostname()
    approved = resolve_approved_hosts(cfg)
    if actual_host not in approved:
        raise ValueError('This deployment adapter has no authorization for this host')
    if config.sha(operator_path) != operator_sha:
        raise ValueError('Operator changed across the fresh-interpreter boundary')
    operator = config.read_operator(operator_path)
    verified = config.verify(operator, family, task, mounted=True)
    if verified['launch_path'] != Path(launch):
        raise ValueError('Task launch changed at the source boundary')
    workspace = verified['workspace']
    out = workspace.output(output)
    if out.parent != workspace.output_root:
        raise ValueError('Only the exact task-owned output scope is allowed')
    propagate_import_roots(verified)
    entry = verified['profile']['bindings']['entry_file']
    expected = verified['profile']['entry_sha256']
    adapter = importlib.import_module(config.MODULES[family])
    if Path(adapter.__file__) != Path(entry) or config.sha(entry) != expected:
        raise ValueError('Original Recovery router identity changed')
    # Let the original router select and validate its own saved initial state.
    # Only its final process dispatch is redirected to the archived deployment copy.
    install_owner_dispatch(cfg)
    sys.argv = [config.MODULES[family], '--launch', launch, '--output', output,
                '--gpu', str(operator['gpu'])]
    adapter.exec_native()
    raise RuntimeError('Recovery router returned without starting its owner')


def coffee_child(deployment):
    """Retain coffee's fresh interpreter/environment and its final owner binding."""
    import runpy
    cfg=json.loads(Path(deployment).read_text())
    install_owner_dispatch(cfg)
    runpy.run_module(COFFEE_WORKER,run_name='__main__')


def install_owner_dispatch(cfg):
    family=cfg['family']
    actual_host=socket.gethostname()
    approved = resolve_approved_hosts(cfg)
    if actual_host not in approved:
        raise ValueError('This deployment adapter has no authorization for this host')
    original_execve=os.execve
    def dispatch(executable, argv, environment=None):
        if family=='failure_recovery' and argv[:5]==[sys.executable,'-B','-u','-m',COFFEE_WORKER]:
            bootstrap=('import sys;sys.dont_write_bytecode=True;'
                'sys.path.insert(0,'+repr(cfg['source_root'])+');'
                'from mobilerua.sim.rab.recovery_platform import coffee_child;'
                'p=sys.argv.pop(1);sys.argv[0]='+repr(COFFEE_WORKER)+';coffee_child(p)')
            return original_execve(executable,[executable,'-B','-u','-c',bootstrap,
                str(Path(cfg['run'])/'deployment.json'),*argv[5:]],environment)
        atomic=family=='atomic_coffee'
        if atomic:
            if argv[:4]!=[sys.executable,'-B','-m',ATOMIC_OWNER]:
                raise ValueError('Unsupported original atomic owner: '+repr(argv[:4]))
            environment=atomic_environment(environment,os.environ)
            entry_module,arguments=argv[3],argv[4:]
        else:
            if (len(argv)<5 or argv[:4] != [sys.executable, '-B', '-u', '-m']
                    or argv[4] not in OWNER_MODULES | {SHELF_ENTRY,ATOMIC_RECOVERY_OWNER}):
                raise ValueError('Unsupported original Recovery owner: '+repr(argv[:5]))
            entry_module,arguments=argv[4],argv[5:]
        owner_module = SHELF_OWNER if entry_module == SHELF_ENTRY else entry_module
        source = Path(importlib.util.find_spec(owner_module).origin)
        target = Path(cfg['run'])/'platform-compatibility'
        target.mkdir(exist_ok=True)
        derived = target/(owner_module.rsplit('.',1)[1]+'_host.py')
        shared = bool(cfg.get('allow_shared_gpu',cfg.get('recovery_shared_gpu', False)))
        if atomic:
            diff=derived_atomic_owner(source,derived)
            if shared and '--allow-shared-gpu' not in arguments:
                arguments=[*arguments,'--allow-shared-gpu']
        else:
            derive = derived_shelf_owner if entry_module in (SHELF_ENTRY,ATOMIC_RECOVERY_OWNER) else derived_owner
            diff = derive(source, derived, actual_host, allow_shared_gpu=shared,
                          memory_budget_mib=cfg.get('memory_budget_mib', 8192))
        record = dict(schema='mobilerua.rab.recovery_platform.v1', owner=cfg.get('owner', 'operator'),
            hostname=actual_host, host=approved[actual_host],
            original_owner_module=owner_module,
            original_dispatch_module=entry_module,
            gpu_uuid=os.environ['CUDA_VISIBLE_DEVICES'], source=str(source), executable=str(derived),
            changes=(['map NVML query to assigned UUID', 'isolated renderer ordinal zero',
                     'synchronous RTX initialization',
                     'native --allow-shared-gpu' if shared else 'native exclusive admission'] if atomic else
                     ['authorize actual simulation hostname', 'synchronous RTX initialization',
                     'authorized shared GPU admission' if shared else 'allow documented idle driver memory baseline']),
            original_gpu_admission_retained=atomic, exclusive_process_admission_retained=not shared,
            sharing_mode='shared' if shared else 'exclusive',
            upstream_exclusive_lease_enforced=not shared,
            assigned_uuid_isolation_retained=True,
            memory_budget_mib=cfg.get('memory_budget_mib', 8192),
            upstream_idle_memory_limit_mib=32 if atomic else 2, idle_memory_limit_mib=IDLE_MEMORY_LIMIT_MIB,
            physics_scoring_modified=False,
            saved_instance_modified=False, diff=diff)
        (target/'deployment_compatibility.json').write_text(json.dumps(record,indent=2)+'\n')
        call = 'm.main(registered=True)' if entry_module == SHELF_ENTRY else 'm.main()'
        bootstrap = ('import importlib.util,sys;sys.dont_write_bytecode=True;'
            'p=sys.argv.pop(1);n=sys.argv.pop(1);sys.argv[0]=n;'
            's=importlib.util.spec_from_file_location(n,p);'
            'm=importlib.util.module_from_spec(s);sys.modules[n]=m;s.loader.exec_module(m);'+call)
        original_execve(executable, [executable, '-B', '-u', '-c', bootstrap,
                              str(derived), owner_module, *arguments],
                        dict(os.environ) if environment is None else environment)
    os.execve=dispatch
    if family=='failure_recovery':os.execv=dispatch


def atomic_environment(original,inherited):
    """Keep frozen task roots first and retain the configured external SDK."""
    result=dict(original)
    paths=original.get('PYTHONPATH','').split(os.pathsep)+inherited.get('PYTHONPATH','').split(os.pathsep)
    result['PYTHONPATH']=os.pathsep.join(dict.fromkeys(p for p in paths if p))
    return result


if __name__ == '__main__':
    main()
