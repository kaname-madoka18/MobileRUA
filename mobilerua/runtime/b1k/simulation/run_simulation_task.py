"""Launch one shared GPU task with NAS-only outputs and owned cgroup cleanup."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import uuid

from mobilerua.runtime.b1k.simulation.ssh_transport import SSH


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", required=True)
    parser.add_argument("--gpu", required=True, help="Physical GPU UUID")
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--owner", required=True)
    parser.add_argument("--workspace", type=Path, required=True,
                        help="The actual owner's workspace; shared filesystem paths are mapped and verified remotely")
    parser.add_argument("--preflight-only", action="store_true", help="Read all three hosts and verify admission without starting a GPU task")
    args = parser.parse_args()
    def interrupted(_signum, _frame):
        raise KeyboardInterrupt('Owned simulation launcher stopped')
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    run = args.run.resolve()
    workspace = args.workspace.resolve(strict=True)
    run.relative_to(workspace)
    run.mkdir(parents=True, exist_ok=False)
    for folder in ("logs","tmp","cache","cache/cuda","cache/torch","cache/hf","cache/triton","cache/numba","cache/mpl","cache/kit"):
        (run/folder).mkdir(exist_ok=True)
    spec = json.loads(args.spec.read_text())
    remote = spec.get("remote_run") or str(run)
    unit_prefix = str(spec.get("unit_prefix") or "mobilerua-sim")
    unit_description = f"{unit_prefix}:{run.name}"
    m = {**spec,"run_id":run.name,"owner":args.owner,"host":args.host,"gpu_uuid":args.gpu,
         "sharing_mode":"shared","status":"starting","workspace":spec.get("remote_workspace") or str(workspace),
         "run_dir":remote,"unit_prefix":unit_prefix,"unit_description":unit_description,
         "unit":f"{unit_prefix}-{args.gpu.removeprefix('GPU-')}-{run.name}-{uuid.uuid4().hex[:12]}.service"}
    adapter_root = m.get("adapter_root")
    if not adapter_root or not Path(adapter_root).is_absolute():
        raise ValueError("spec.adapter_root must name the external, versioned runtime adapters")
    ttl = int(m.get("runtime_seconds",1800))
    m["deadline"] = (datetime.now(timezone.utc)+timedelta(seconds=ttl)).isoformat()
    path = run/"task.json"
    path.write_text(json.dumps(m,indent=2)+"\n")
    ssh = SSH("root@"+args.host)
    def call(argv, timeout=90):
        return subprocess.run(ssh.command(ssh.host,shlex.join(argv)),env=ssh.environment,
                              text=True,capture_output=True,timeout=timeout)
    code = 1
    try:
        storage_script = r'''import json,pathlib,subprocess
p=pathlib.Path(WORKSPACE).resolve(strict=True)
mount=json.loads(subprocess.check_output(['findmnt','--json','--target',str(p)],text=True))
assert any(f.get('fstype') in ('nfs','nfs4') for f in mount['filesystems']),mount
print(json.dumps({'workspace':str(p),'mount':mount,'df':subprocess.check_output(['df','-hT',str(p)],text=True)}))'''.replace("WORKSPACE",repr(m['workspace']))
        storage = call(["python3", "-c", storage_script]); storage.check_returncode()
        m["workspace_mount"] = json.loads(storage.stdout)
        def inspect_host(host):
            peer = SSH("root@" + host)
            output = remote + ("/preflight.json" if host == args.host else "/preflight-" + host + ".json")
            program = "import pathlib,subprocess,os; p=pathlib.Path(" + repr(m['workspace']) + ").resolve(strict=True); assert subprocess.check_output(['findmnt','-n','-o','FSTYPE','-T',str(p)],text=True).strip() in ('nfs','nfs4'); os.execv('/usr/bin/python3',['/usr/bin/python3'," + repr(adapter_root + "/inspect_gpu.py") + ",'--output'," + repr(output) + "])"
            try:
                result = subprocess.run(peer.command(peer.host, shlex.join(['python3', '-c', program])),
                    env=peer.environment, text=True, capture_output=True, timeout=120)
                (run / ('logs/preflight-' + host + '.log')).write_text(result.stdout + result.stderr)
                return {'host': host, 'returncode': result.returncode, 'output': output}
            except Exception as error:
                return {'host': host, 'returncode': 1, 'error': str(error)}
            finally:
                peer.close()
        hosts = sorted(set(list(dict.fromkeys([*(spec.get('hosts') or ()), args.host]))))
        with ThreadPoolExecutor(max_workers=len(hosts)) as pool:
            m['host_preflights'] = list(pool.map(inspect_host, hosts))
        path.write_text(json.dumps(m, indent=2) + '\n')
        if next(item for item in m['host_preflights'] if item['host'] == args.host)['returncode']:
            raise RuntimeError("GPU preflight failed")
        candidates = json.loads((run/"preflight.json").read_text())["stable_candidates"]
        chosen = next((row for row in candidates if row["uuid"]==args.gpu),None)
        if not chosen or chosen["minimum_free_memory_mib"] < m["memory_budget_mib"]+5120:
            raise RuntimeError("GPU is unhealthy or lacks this task's budget")
        m.update(physical_gpu=chosen["index"],pci_bus_id=chosen["pci"],total_memory_mib=chosen["total_memory_mib"],
                 baseline_memory_mib=chosen["baseline_memory_mib"])
        samples = json.loads((run / "preflight.json").read_text())["samples"]
        m["preflight_evidence"] = remote + "/preflight.json"
        m["baseline_gpu_processes"] = [p for p in samples[-1]["processes"] if p["gpu"] == chosen["index"]]
        device_script=r'''import glob,json,pathlib,re
pci=PCI
domain,bus,device=pci.split(':');normal=f'{int(domain,16):04x}:{bus}:{device}'.lower()
info=pathlib.Path('/proc/driver/nvidia/gpus')/normal/'information'
minor=int(re.search(r'Device Minor:\s*(\d+)',info.read_text())[1])
nodes=['/dev/nvidia'+str(minor),'/dev/nvidiactl','/dev/nvidia-uvm','/dev/nvidia-uvm-tools','/dev/nvidia-modeset']
nodes += glob.glob('/dev/nvidia-caps/nvidia-cap*')
nodes += [str(p.resolve()) for p in pathlib.Path('/dev/dri/by-path').glob('pci-'+normal+'-*')]
print(json.dumps([p for p in nodes if pathlib.Path(p).exists()]))'''.replace("PCI",repr(chosen["pci"]))
        device = call(["python3","-c",device_script]);device.check_returncode()
        m["allowed_devices"] = json.loads(device.stdout)
        path.write_text(json.dumps(m,indent=2)+"\n")
        if args.preflight_only:
            m['purpose'] = 'read-only three-host preflight; no GPU process launched'
            path.write_text(json.dumps(m, indent=2) + '\n')
            code = 0
            return 0
        command=["systemd-run","--unit="+m["unit"],"--description="+m["unit_description"],"--wait","--collect",
            "--property=Type=exec","--property=KillMode=control-group","--property=TimeoutStopSec=45s",
            "--property=SendSIGKILL=yes","--property=RuntimeMaxSec="+str(ttl)+"s","--property=Restart=no",
            "--property=CPUQuota="+m.get("cpu_quota","1600%"),"--property=MemoryMax="+m.get("memory_max","128G"),
            "--property=WorkingDirectory="+remote,"--property=StandardOutput=append:"+remote+"/logs/stdout.log",
            "--property=StandardError=append:"+remote+"/logs/stderr.log","--property=DevicePolicy=closed",
            "--property=DeviceAllow=/dev/loop-control rw","--property=DeviceAllow=block-loop rwm"]
        command += ["--property=DeviceAllow="+node+" rw" for node in m["allowed_devices"]]
        env={"CUDA_VISIBLE_DEVICES":args.gpu,"SIM_RUN_ID":m["run_id"],"SIM_TASK_MANIFEST":remote+"/task.json",
            "SIM_TASK_WORKSPACE":m["workspace"],"SIM_OWNER":m["owner"],
            "PATH":adapter_root+"/bin:"+m["prefix"]+"/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
            "TMPDIR":remote+"/tmp","TMP":remote+"/tmp","TEMP":remote+"/tmp","XDG_CACHE_HOME":remote+"/cache",
            "CUDA_CACHE_PATH":remote+"/cache/cuda","TORCH_HOME":remote+"/cache/torch","HF_HOME":remote+"/cache/hf",
            "TRITON_CACHE_DIR":remote+"/cache/triton","NUMBA_CACHE_DIR":remote+"/cache/numba","MPLCONFIGDIR":remote+"/cache/mpl",
            "TORCH_EXTENSIONS_DIR":remote+"/cache/torch_extensions","TORCHINDUCTOR_CACHE_DIR":remote+"/cache/inductor",
            "XDG_CONFIG_HOME":remote+"/cache/config","XDG_DATA_HOME":remote+"/cache/data",
            "__GL_SHADER_DISK_CACHE_PATH":remote+"/cache/shader",
            "XDG_RUNTIME_DIR":remote+"/tmp","PYTHONDONTWRITEBYTECODE":"1","OMP_NUM_THREADS":"2","MKL_NUM_THREADS":"2","OPENBLAS_NUM_THREADS":"2"}
        if spec.get("manifest_env_key"):
            env[str(spec["manifest_env_key"])] = remote + "/task.json"
        if spec.get("run_id_env_key"):
            env[str(spec["run_id_env_key"])] = m["run_id"]
        command += ["--setenv="+key+"="+value for key,value in env.items()]
        entry=["/usr/bin/python3",adapter_root+"/gpu_task_entry.py"]
        if m.get("image"):
            extra=[]
            for mount in m.get('extra_mounts',[]):extra.extend([mount['kind'],mount['source'],mount['target']])
            entry=["/bin/bash",adapter_root+"/with_nas_env.sh",m["image"],m.get("image_prefix") or m["prefix"],*extra,*entry]
        result=call(command+entry,timeout=ttl+120)
        (run/"logs/launcher.log").write_text(result.stdout+result.stderr)
        (run/"exitcode").write_text(str(result.returncode)+"\n")
        code=result.returncode
    finally:
        from mobilerua.runtime.b1k.simulation.cleanup import cleanup_script
        cleanup = cleanup_script(remote+"/task.json")
        try:
            result=call(["python3","-c",cleanup],timeout=150)
            (run/"logs/cleanup.log").write_text(result.stdout+result.stderr)
            print(result.stdout,result.stderr,flush=True)
            if result.returncode:
                code=result.returncode
        finally:
            ssh.close()
    print(json.dumps({"run":str(run),"returncode":code}),flush=True)
    return code


if __name__=="__main__":
    raise SystemExit(main())
