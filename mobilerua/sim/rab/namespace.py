"""Private native mounts and cache overlays; external environments remain read-only."""
import json
from pathlib import Path
import os
import sys


def owner_lock_mounts(cfg):
    if not cfg.get('owner_inputs_sealed') or (cfg.get('family')!='atomic_coffee' and cfg['task'] not in (
            'failure_recovery_shelf_drink', 'failure_recovery_coffee_bag')):
        return []
    import socket
    from robotagentbench.simulation import dedicated_delivery
    from mobilerua.sim.rab.recovery_platform import resolve_approved_hosts
    hostname = socket.gethostname()
    if hostname not in resolve_approved_hosts(cfg):
        raise ValueError('Native owner lock requires an authorized simulation host')
    dedicated_delivery.RECOVERY_HOSTS |= {hostname}
    rows = dedicated_delivery.owner_lock_bindings(cfg['owner_plan'], cfg['task'],
        hostname=hostname, gpu_uuid=os.environ['CUDA_VISIBLE_DEVICES'])
    (Path(cfg['run'])/'native-owner-locks.json').write_text(json.dumps(rows, indent=2)+'\n')
    return rows


def command(cfg, entry):
    root = Path(cfg['source_root'])
    old = Path(cfg['environment_root'])
    owned = Path(cfg['run'])
    sim_root = Path(cfg['simulator_source'])
    sys.path.insert(0, str(sim_root / 'src'))
    from robotagentbench.namespace import command as original
    from robotagentbench.model_examples.native_graphics import TARGET, ICD_BYTES
    from robotagentbench.model_examples.native_cache import validate
    for name in ('home', 'tmp', 'cache', 'logs', 'shm'):
        (owned/name).mkdir(parents=True, exist_ok=True)
    args = [str(old/'sim/tools/bubblewrap/usr/bin/bwrap'), '--die-with-parent',
            '--new-session', '--unshare-pid', '--unshare-uts']
    for name in ('/usr', '/bin', '/sbin', '/lib', '/lib64', '/etc', '/data', '/sys', '/run'):
        if Path(name).exists():
            args += ['--ro-bind', name, name]
    args += ['--dev-bind', '/dev', '/dev', '--proc', '/proc',
             '--ro-bind', str(old), str(old), '--ro-bind', str(root), str(root),
             *(['--ro-bind', str(sim_root), str(sim_root)] if sim_root != old and not sim_root.is_relative_to(old) and sim_root != root and not sim_root.is_relative_to(root) else []),
             '--bind', str(owned), str(owned), '--bind', str(owned/'home'), '/root',
             '--bind', str(owned/'tmp'), '/tmp', '--bind', str(owned/'tmp'), '/var/tmp',
             '--bind', str(owned/'shm'), '/dev/shm']
    args += ['--bind', cfg['lock_root'], cfg['lock_root']]
    if cfg.get('owner_plan'):
        plan = json.loads(Path(cfg['owner_plan']).read_text())
        generated = {row['target'] for row in plan.get('generated_inputs',[])}
        for row in sorted(plan['mounts'], key=lambda item: len(Path(item['target']).parts)):
            readonly = row['read_only'] or (cfg.get('owner_inputs_sealed') and row['target'] in generated)
            args += ['--ro-bind' if readonly else '--bind', row['source'], row['target']]
        if cfg.get('owner_inputs_sealed'):
            for row in plan.get('generated_inputs',[]):
                args += ['--ro-bind', row['source'], row['source']]
            if cfg['family']=='cloth':
                dedicated=Path(cfg['owner_plan']).parent
                args += ['--ro-bind',str(dedicated),str(dedicated),
                         '--bind',str(dedicated/'outputs'),str(dedicated/'outputs')]
            for row in owner_lock_mounts(cfg):
                args += ['--bind', row['source'], row['target']]
    else:
        mounts = original(Path(cfg['runtime']), 'local-reviewed-sdk', 'plan')
        for index, flag in enumerate(mounts):
            if flag != '--mount':
                continue
            fields = mounts[index+1].split(',')
            item = dict(v.split('=', 1) for v in fields if '=' in v)
            if item['dst'] == '/job':
                continue
            args += ['--ro-bind' if 'readonly' in fields else '--bind', item['src'], item['dst']]
    sdk = Path(cfg['sdk_site'])
    if not sdk.is_relative_to('/data'):
        prefix=sdk.parents[2]
        args += ['--ro-bind', str(prefix), str(prefix)]
    legacy = '/workspace/lukun/arena_software/isaac51-py311/lib/python3.11/site-packages'
    args += ['--ro-bind', str(sdk), legacy]
    icd = old/'sim/native-graphics/nvidia_original_icd.json'
    if icd.read_bytes() != ICD_BYTES:
        raise ValueError('Original NVIDIA ICD differs')
    args += ['--ro-bind', str(icd), TARGET]
    cache = Path(cfg['native_cache'])
    if (cache/'binding.json').exists():
        for source, target in validate(json.loads((cache/'binding.json').read_text()), sdk_site=sdk):
            args += ['--bind', str(source), str(target), '--bind', str(source),
                     legacy+'/'+str(target.relative_to(sdk))]
    if cfg.get('owner_inputs_sealed'):
        if cfg['family'] in ('failure_recovery','atomic_coffee'):
            exact = Path(cfg['owner_plan']).parent/'exact_source_inputs'
            if exact.is_dir():
                args += ['--ro-bind', str(exact), str(exact)]
        # Material source files remain immutable inside the writable SDK cache view.
        for source in (sdk/'isaacsim/kit/mdl/core/Base').glob('*.mdl'):
            args += ['--ro-bind', str(source), str(source), '--ro-bind', str(source),
                     legacy+'/'+str(source.relative_to(sdk))]
    environment = dict(HOME='/root', TMPDIR=str(owned/'tmp'), TMP=str(owned/'tmp'),
        TEMP=str(owned/'tmp'), XDG_CACHE_HOME=str(owned/'cache'),
        XDG_CONFIG_HOME=str(owned/'cache/config'), XDG_DATA_HOME=str(owned/'cache/data'),
        XDG_RUNTIME_DIR=str(owned/'tmp'), __GL_SHADER_DISK_CACHE_PATH=str(owned/'cache/shader'),
        CUDA_CACHE_PATH=str(owned/'cache/cuda'), TORCH_HOME=str(owned/'cache/torch'),
        HF_HOME=str(owned/'cache/hf'), TRITON_CACHE_DIR=str(owned/'cache/triton'),
        NUMBA_CACHE_DIR=str(owned/'cache/numba'), MPLCONFIGDIR=str(owned/'cache/mpl'),
        VK_ICD_FILENAMES=TARGET,VK_DRIVER_FILES=TARGET,CUDA_DEVICE_ORDER='PCI_BUS_ID',
        PYTHONDONTWRITEBYTECODE='1',
        PYTHONPATH=os.pathsep.join([str(root), str(sim_root/'src'), str(cfg['extra_site']), str(cfg['sdk_site'])]),
        PATH=str(old/'sim/tools/node-v22.23.3-linux-x64/bin')+':'+os.environ.get('PATH', '/usr/bin:/bin'))
    for key, value in environment.items():
        args += ['--setenv', key, value]
    return args + ['--chdir', str(root), '--', *entry]
