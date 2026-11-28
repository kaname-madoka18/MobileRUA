#!/usr/bin/env python3
"""RAB 分层预检、离线执行器重放与原生仿真重放入口。"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import signal
import subprocess
import sys
import tarfile
import time


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))


def _write_json(path: Path, value) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".pending")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


def _frozen_source(output: Path, revision: str) -> tuple[Path, str, str]:
    commit = subprocess.check_output(
        ["git", "rev-parse", revision + "^{commit}"], cwd=ROOT, text=True
    ).strip()
    archive = output / "source.tar"
    with archive.open("xb") as stream:
        subprocess.run(["git", "archive", commit], cwd=ROOT, stdout=stream, check=True)
    destination = output / "source"
    destination.mkdir()
    with tarfile.open(archive) as stream:
        stream.extractall(destination, filter="data")
    return destination, commit, hashlib.sha256(archive.read_bytes()).hexdigest()


def _package_digest(source: Path) -> str:
    program = "from mobilerua.core.provenance import source_manifest; print(source_manifest()['source_sha256'])"
    return subprocess.check_output(
        [sys.executable, "-c", program],
        cwd=source,
        env=dict(os.environ, PYTHONPATH=str(source)),
        text=True,
    ).strip()


def _ssh_env(config: dict) -> dict[str, str]:
    env = os.environ.copy()
    dep = config["deployment"]
    env["SIM_SSH_USER"] = "root"
    if dep.get("ssh_identity"):
        env["SIM_SSH_IDENTITY"] = str(Path(dep["ssh_identity"]).expanduser())
    return env


def _preflight_hosts(config: dict, output: Path) -> dict:
    from mobilerua.config.rab import _mount_prefixes, remote_path
    from mobilerua.runtime.b1k.simulation.ssh_transport import SSH

    dep = config["deployment"]
    hosts = list(dep["hosts"])
    adapter_root = str(config["runtime"]["adapter_root"])
    remote_workspace = remote_path(Path(dep["workspace"]).expanduser().resolve())
    remote_out = remote_path(output.resolve())
    ssh_env = _ssh_env(config)
    old_environ = os.environ.copy()
    os.environ.update(ssh_env)

    def probe(host: str) -> dict:
        ssh = SSH("root@" + host)
        out_file = f"{remote_out}/host-preflight-{host}.json"
        prog = (
            "import pathlib,subprocess,os;"
            f"p=pathlib.Path({remote_workspace!r}).resolve(strict=True);"
            "assert subprocess.check_output(['findmnt','-n','-o','FSTYPE','-T',str(p)],text=True).strip() in ('nfs','nfs4');"
            f"os.execv('/usr/bin/python3',['/usr/bin/python3',{adapter_root + '/inspect_gpu.py'!r},'--output',{out_file!r}])"
        )
        res = subprocess.run(
            ssh.command(ssh.host, shlex.join(["python3", "-c", prog])),
            env=ssh.environment,
            text=True,
            capture_output=True,
            timeout=120,
        )
        (output / f"host-preflight-{host}.log").write_text(res.stdout + res.stderr)
        local_json = output / f"host-preflight-{host}.json"
        data = json.loads(local_json.read_text()) if local_json.is_file() else {}
        return {
            "host": host,
            "returncode": res.returncode,
            "stable_candidates": data.get("stable_candidates", []),
        }

    try:
        with ThreadPoolExecutor(max_workers=len(hosts)) as pool:
            reports = list(pool.map(probe, hosts))
    finally:
        os.environ.clear()
        os.environ.update(old_environ)

    budget = int(dep["memory_budget_mib"])
    pool_candidates = []
    for rep in reports:
        if rep["returncode"] != 0:
            continue
        for cand in rep["stable_candidates"]:
            if int(cand.get("minimum_free_memory_mib", 0)) >= budget + 5120:
                pool_candidates.append((int(cand["minimum_free_memory_mib"]), -int(cand["utilization_percent"]), rep["host"], cand))
    pool_candidates.sort(key=lambda item: (-item[0], -item[1]))
    chosen = None
    if pool_candidates:
        _, _, host, cand = pool_candidates[0]
        chosen = {"host": host, "gpu_uuid": cand["uuid"], "physical_gpu": cand["index"], "minimum_free_memory_mib": cand["minimum_free_memory_mib"]}
    summary = {"reports": reports, "required_free_mib": budget + 5120, "chosen": chosen}
    _write_json(output / "gpu-selection.json", summary)
    return summary


def cmd_check(args) -> int:
    from mobilerua.config.rab import validate_site
    from mobilerua.core.provenance import source_manifest

    cfg = validate_site(args.site)
    manifest = source_manifest()
    report = {
        "schema_version": 1,
        "simulator_source": cfg["simulator"]["resolved_source"],
        "simulator_revision": cfg["simulator"]["revision"],
        "environment_root": cfg["simulator"]["resolved_environment_root"],
        "robot_calibration": cfg["resolved_robot_calibration"],
        "manifest_files": len(manifest["files"]),
    }
    if args.preflight_hosts:
        out = (args.output or (ROOT / "outputs/rab-preflight-check")).resolve()
        out.mkdir(parents=True, exist_ok=True)
        report["gpu_selection"] = _preflight_hosts(cfg, out)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


def cmd_replay_offline(args) -> int:
    from mobilerua.config.rab import validate_site
    from mobilerua.evaluation.rab.replay import reference_manifest, replay_offline

    cfg = validate_site(args.site)
    sim_source = cfg["simulator"]["resolved_source"]
    cal = cfg["resolved_robot_calibration"]
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)

    results = []
    for task_dir in args.reference_task:
        ref = reference_manifest(task_dir)
        sub = output / Path(task_dir).name
        audit = replay_offline(ref, sub, simulator_source=sim_source, calibration_path=cal)
        results.append({k: v for k, v in audit.items() if k not in ("primitive_checks", "exchange_records")})
    summary = {
        "total": len(results),
        "passed": sum(1 for r in results if r["passed"]),
        "results": results,
    }
    _write_json(output / "offline-summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if summary["passed"] == summary["total"] else 1


def _terminate_proc(proc: subprocess.Popen | None, timeout_s: float) -> None:
    if proc is None or proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


def _wait_for_ready(ready_path: Path, sim_proc: subprocess.Popen, timeout_s: int, log_file: Path) -> None:
    with log_file.open("a") as log:
        log.write(f"[{datetime.now(timezone.utc).isoformat()}] Waiting for native ready: {ready_path}\n")
        log.flush()
    deadline = time.monotonic() + float(timeout_s)
    while True:
        rc = sim_proc.poll()
        if ready_path.parent.is_dir():
            try:
                list(os.scandir(ready_path.parent))
            except OSError:
                pass
        if ready_path.is_file():
            try:
                data = json.loads(ready_path.read_text())
            except (OSError, json.JSONDecodeError):
                data = None
            if isinstance(data, dict) and data.get("op") == "ready":
                with log_file.open("a") as log:
                    log.write(f"[{datetime.now(timezone.utc).isoformat()}] Native ready detected\n")
                return
        if rc is not None:
            raise RuntimeError(f"Simulation launcher exited before ready.json (returncode={rc})")
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Timed out waiting {timeout_s}s for {ready_path}")
        time.sleep(0.5)


def cmd_run_controller(args) -> int:
    from mobilerua.envs.rab.executor import Executor
    from mobilerua.evaluation.rab.replay import reference_manifest
    from mobilerua.runtime.rab.session import Session

    ref = reference_manifest(args.reference_task)
    native_dir = args.native_dir.resolve()
    controller_dir = args.controller_dir.resolve()
    controller_dir.mkdir(parents=True, exist_ok=False)
    tr_link = controller_dir / "transport"
    tr_link.symlink_to(native_dir / "transport", target_is_directory=True)
    _write_json(
        controller_dir / "deployment.local.json",
        {
            "transport": str(native_dir / "transport"),
            "transport_timeout_s": int(args.timeout_s),
            "family": ref["family"],
            "remote_controller": False,
            "robot_calibration": str(args.calibration.resolve()),
            "simulator_source": str(args.simulator_source.resolve()),
        },
    )
    session = Session(controller_dir)
    if ref.get("seeded_grasp_candidates"):
        session.state["grasp_candidates"] = deepcopy(ref["seeded_grasp_candidates"])
        session.record()
    executor = Executor(session)
    log_file = args.log.resolve()
    log_file.parent.mkdir(parents=True, exist_ok=True)
    primary_error = None
    try:
        for idx, item in enumerate(ref["primitives"], 1):
            if session.state["finished"]:
                with log_file.open("a") as log:
                    log.write(f"[{datetime.now(timezone.utc).isoformat()}] Native finished early before primitive {idx}\n")
                break
            res = executor.submit(item["code"], session.state["observation_id"])
            with log_file.open("a") as log:
                log.write(
                    f"[{datetime.now(timezone.utc).isoformat()}] {idx}/{len(ref['primitives'])} "
                    f"{item['code']} -> ok={res.get('ok')} status={res.get('status')} steps={res.get('actual_steps')} "
                    f"finished={session.state['finished']}\n"
                )
    except BaseException as exc:
        primary_error = exc
        with log_file.open("a") as log:
            log.write(f"[{datetime.now(timezone.utc).isoformat()}] Controller error: {type(exc).__name__}: {exc}\n")
        raise
    finally:
        if not session.state["closed"]:
            try:
                session.exchange({"op": "close"})
            except Exception as close_exc:
                with log_file.open("a") as log:
                    log.write(f"[{datetime.now(timezone.utc).isoformat()}] Close error: {type(close_exc).__name__}: {close_exc}\n")
                if primary_error is None:
                    raise
    return 0


def cmd_run_online_controller(args) -> int:
    from mobilerua.policies.rab import codex as rab_codex

    native_dir = args.native_dir.resolve()
    native_local = json.loads((native_dir / "deployment.local.json").read_text())
    controller_dir = args.controller_dir.resolve()
    controller_dir.mkdir(parents=True, exist_ok=False)
    (controller_dir / "transport").symlink_to(native_dir / "transport", target_is_directory=True)
    _write_json(
        controller_dir / "deployment.local.json",
        {
            "transport": str(native_dir / "transport"),
            "transport_timeout_s": int(args.timeout_s),
            "family": native_local["family"],
            "remote_controller": False,
            "robot_calibration": str(args.calibration.resolve()),
            "simulator_source": str(args.simulator_source.resolve()),
        },
    )
    log_file = args.log.resolve()
    log_file.parent.mkdir(parents=True, exist_ok=True)
    with log_file.open("a") as log:
        log.write(
            f"[{datetime.now(timezone.utc).isoformat()}] Starting online Codex policy: "
            f"model={args.model} effort={args.effort} sam={args.sam_endpoint or 'disabled'} "
            f"max_decisions={args.max_decisions} wall_seconds={args.wall_seconds}\n"
        )
    try:
        rc = int(
            rab_codex.run(
                controller_dir,
                model=args.model,
                effort=args.effort,
                sam_endpoint=args.sam_endpoint,
                max_decisions=int(args.max_decisions),
                codex_executable=args.codex_executable,
                wall_seconds=int(args.wall_seconds),
            )
        )
        with log_file.open("a") as log:
            log.write(f"[{datetime.now(timezone.utc).isoformat()}] Online Codex policy finished cleanly (rc={rc})\n")
        return rc
    except BaseException as exc:
        with log_file.open("a") as log:
            log.write(f"[{datetime.now(timezone.utc).isoformat()}] Online Codex policy error: {type(exc).__name__}: {exc}\n")
        raise


def _select_host_gpu(cfg: dict, output: Path, host: str | None, gpu: str | None, gpu_index: int) -> dict:
    if host and gpu:
        chosen = {"host": host, "gpu_uuid": gpu, "physical_gpu": int(gpu_index)}
        preflight = _preflight_hosts(cfg, output)
        for rep in preflight["reports"]:
            if rep["host"] == host:
                for cand in rep["stable_candidates"]:
                    if cand["uuid"] == gpu:
                        chosen["physical_gpu"] = int(cand["index"])
        return chosen
    selection = _preflight_hosts(cfg, output)
    chosen = selection["chosen"]
    if not chosen:
        raise RuntimeError("No healthy GPU meets RAB memory budget + 5120 MiB across all hosts")
    return chosen


def _launch_native_and_controller(
    cfg: dict,
    *,
    task: str,
    saved_episode: int,
    output: Path,
    revision: str,
    host: str | None,
    gpu: str | None,
    gpu_index: int,
    runtime_seconds: int,
    request_timeout_s: int,
    manifest_extra: dict,
    build_ctrl_cmd,
) -> int:
    from mobilerua.config.rab import _mount_prefixes, remote_path
    from mobilerua.runtime.b1k.simulation.ssh_transport import SSH

    coord_log = output / "coordinator.log"
    source, commit, archive_sha = _frozen_source(output, revision)
    pkg_sha = _package_digest(source)
    chosen = _select_host_gpu(cfg, output, host, gpu, gpu_index)

    dep = cfg["deployment"]
    remote_src = remote_path(source)
    remote_sim_src = remote_path(cfg["simulator"]["resolved_source"])
    remote_env = remote_path(cfg["simulator"]["resolved_environment_root"])
    native_dir = output / "native"
    native_dir.mkdir()
    for name in ("tmp", "cache", "logs", "home", "shm", "transport"):
        (native_dir / name).mkdir()
    frozen_cal = native_dir / "robot_calibration.json"
    shutil.copyfile(cfg["resolved_robot_calibration"], frozen_cal)
    remote_native = remote_path(native_dir)
    remote_cal = remote_path(frozen_cal)
    remote_locks = remote_path(output / "native-locks")
    (output / "native-locks").mkdir()

    native_cfg = {
        "source_root": remote_src,
        "simulator_source": remote_sim_src,
        "environment_root": remote_env,
        "run": remote_native,
        "runtime": f"{remote_native}/Runtime",
        "release": f"{remote_env}/sim/SavedConfigurations-0.2.17/release.json",
        "restored": f"{remote_native}/Restored",
        "native_cache": f"{remote_native}/native-cache",
        "native_output": f"{remote_native}/Runtime/short_tasks/agent_probe_v1/deployment_release/source/agent_runs/mobilerua/native",
        "robot_calibration": remote_cal,
        "sdk_site": str(cfg["runtime"]["sdk_site"]),
        "extra_site": f"{remote_env}/sim/.venv/lib/python3.11/site-packages",
        "python": f"{remote_env}/sim/.venv/bin/python",
        "python_lib": f"{remote_env}/sim/python311/lib",
        "system_lib": f"{remote_env}/sim/system-libs/usr/lib/x86_64-linux-gnu",
        "lock_root": remote_locks,
        "transport": f"{remote_native}/transport",
        "task": task,
        "host": chosen["host"],
        "owner": dep["owner"],
        "path_map": list(_mount_prefixes(dep)),
        "saved_episode": int(saved_episode),
        "gpu_index": int(chosen["physical_gpu"]),
        "allow_shared_gpu": True,
        "request_timeout_s": int(request_timeout_s),
        "recovery_shared_gpu": bool(dep.get("recovery_shared_gpu", True)),
        "atomic_shared_gpu": bool(dep.get("atomic_shared_gpu", True)),
        "cloth_shared_gpu": bool(dep.get("cloth_shared_gpu", True)),
        "memory_budget_mib": int(dep["memory_budget_mib"]),
        "owner": dep["owner"],
    }
    _write_json(native_dir / "deployment.json", native_cfg)

    extra_site = f"{remote_env}/sim/.venv/lib/python3.11/site-packages"
    sdk_site = str(cfg["runtime"]["sdk_site"])
    prepare_program = (
        "import sys,json\n"
        "from pathlib import Path\n"
        f"root=Path({remote_src!r});sim_src=Path({remote_sim_src!r});run=Path({remote_native!r})\n"
        f"sys.path[:0]=[str(root),str(sim_src/'src'),{extra_site!r},{sdk_site!r}]\n"
        "cfg=json.loads((run/'deployment.json').read_text())\n"
        "from mobilerua.sim.rab.setup import prepare_native\n"
        "prepare_native(cfg,run)\n"
    )
    adapter_root = str(cfg["runtime"]["adapter_root"]).rstrip("/")
    remote_ws = remote_path(Path(dep["workspace"]).expanduser().resolve())
    ssh_env = _ssh_env(cfg)
    old_env = os.environ.copy()
    os.environ.update(ssh_env)
    try:
        ssh = SSH("root@" + chosen["host"])
        prep_cmd = [
            "env",
            f"SIM_TASK_WORKSPACE={remote_ws}",
            "/bin/bash",
            f"{adapter_root}/with_nas_env.sh",
            remote_path(cfg["runtime"]["image"]),
            remote_path(cfg["runtime"]["prefix"]),
            f"{remote_env}/sim/.venv/bin/python",
            "-B",
            "-c",
            prepare_program,
        ]
        prep_res = subprocess.run(
            ssh.command(ssh.host, shlex.join(prep_cmd)),
            env=ssh.environment,
            text=True,
            capture_output=True,
            timeout=1800,
        )
        (output / "prepare.log").write_text(prep_res.stdout + prep_res.stderr)
        prep_res.check_returncode()
    finally:
        os.environ.clear()
        os.environ.update(old_env)

    native_local = json.loads((native_dir / "deployment.local.json").read_text())
    sim_spec = {
        "prefix": f"{remote_env}/sim/.venv",
        "adapter_root": adapter_root,
        "cwd": remote_src,
        "remote_workspace": remote_ws,
        "remote_run": remote_path(output.resolve() / "simulation"),
        "hosts": list(dep["hosts"]),
        "memory_budget_mib": int(dep["memory_budget_mib"]),
        "runtime_seconds": int(runtime_seconds),
        "cpu_quota": str(dep.get("cpu_quota", "1600%")),
        "memory_max": str(dep.get("memory_max", "96G")),
        "requires_vulkan_mapping": True,
        "expand_worker_paths": True,
        "commands": [[
            "/bin/bash",
            f"{adapter_root}/with_nas_env.sh",
            remote_path(cfg["runtime"]["image"]),
            remote_path(cfg["runtime"]["prefix"]),
            f"{remote_env}/sim/.venv/bin/python",
            "-B",
            "-u",
            "-m",
            "mobilerua.sim.rab.broker_cli",
            "--deployment",
            f"{remote_native}/deployment.json",
        ]],
        "environment": {
            "PYTHONPATH": f"{remote_src}:{remote_sim_src}/src:{extra_site}:{sdk_site}",
            "CUDA_HOME": "/usr/local/cuda-12.8",
            "PATH": "/usr/local/cuda-12.8/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
            "OMNI_KIT_ACCEPT_EULA": "YES",
            "PYTHONDONTWRITEBYTECODE": "1",
        },
        "sharing_mode": "shared",
        "source_commit": commit,
        "sdk_image": remote_path(cfg["runtime"]["image"]),
        "sdk_site": str(cfg["runtime"]["sdk_site"]),
    }
    for key in ("unit_prefix", "manifest_env_key", "run_id_env_key"):
        if dep.get(key):
            sim_spec[key] = dep[key]
    spec_path = output / "simulation-spec.json"
    _write_json(spec_path, sim_spec)

    manifest = {
        "schema_version": 1,
        "commit": commit,
        "package_sha256": pkg_sha,
        "archive_sha256": archive_sha,
        "task": task,
        "host": chosen["host"],
        "owner": dep["owner"],
        "path_map": list(_mount_prefixes(dep)),
        "saved_episode": int(saved_episode),
        "family": native_local["family"],
        "chosen_gpu": chosen,
        "simulator_revision": cfg["simulator"]["revision"],
        **manifest_extra,
    }
    _write_json(output / "reproduction-manifest.json", manifest)

    sim_dir = output / "simulation"
    sim_cmd = [
        sys.executable,
        "-m",
        "mobilerua.runtime.b1k.simulation.run_simulation_task",
        "--host",
        chosen["host"],
        "--gpu",
        chosen["gpu_uuid"],
        "--spec",
        str(spec_path),
        "--run",
        str(sim_dir),
        "--owner",
        dep["owner"],
        "--workspace",
        str(Path(dep["workspace"]).expanduser().resolve()),
    ]
    proc_env = {**os.environ, **ssh_env, "PYTHONPATH": str(source), "PYTHONUNBUFFERED": "1"}
    sim_proc = None
    ctrl_proc = None
    worker_timeout_s = int(cfg["agent"].get("worker_timeout_s", 2700))

    def _handle_sig(_signum, _frame):
        raise InterruptedError("RAB run cancelled")

    old_sigs = {s: signal.signal(s, _handle_sig) for s in (signal.SIGTERM, signal.SIGINT)}
    try:
        with (output / "simulation-launcher.log").open("w") as sim_log:
            sim_proc = subprocess.Popen(
                sim_cmd, cwd=source, env=proc_env, stdout=sim_log, stderr=subprocess.STDOUT
            )
            _wait_for_ready(native_dir / "transport" / "ready.json", sim_proc, worker_timeout_s, coord_log)
            ctrl_cmd = build_ctrl_cmd(source, native_dir, frozen_cal, worker_timeout_s, coord_log)
            ctrl_env = dict(os.environ, PYTHONPATH=str(source), PYTHONUNBUFFERED="1")
            with (output / "controller-stdout.log").open("w") as ctrl_out:
                ctrl_proc = subprocess.Popen(
                    ctrl_cmd, cwd=source, env=ctrl_env, stdout=ctrl_out, stderr=subprocess.STDOUT
                )
                while True:
                    ctrl_rc = ctrl_proc.poll()
                    if ctrl_rc is not None:
                        if ctrl_rc != 0:
                            raise RuntimeError(f"Frozen controller exited with code {ctrl_rc}")
                        returncode = sim_proc.wait(timeout=180)
                        break
                    sim_rc = sim_proc.poll()
                    if sim_rc is not None:
                        grace_deadline = time.monotonic() + 15.0
                        while time.monotonic() < grace_deadline and ctrl_proc.poll() is None:
                            time.sleep(0.5)
                        if ctrl_proc.poll() is None:
                            _terminate_proc(ctrl_proc, 10.0)
                            raise RuntimeError(f"Simulation launcher exited early with code {sim_rc}")
                        ctrl_rc = ctrl_proc.returncode
                        if ctrl_rc != 0:
                            raise RuntimeError(f"Frozen controller exited with code {ctrl_rc}")
                        if sim_rc != 0:
                            raise RuntimeError(f"Simulation launcher exited early with code {sim_rc}")
                        returncode = sim_rc
                        break
                    time.sleep(0.5)
    except BaseException:
        _terminate_proc(ctrl_proc, 15.0)
        _terminate_proc(sim_proc, 120.0)
        raise
    finally:
        for s, handler in old_sigs.items():
            signal.signal(s, handler)
    return returncode


def cmd_replay(args) -> int:
    from mobilerua.config.rab import validate_site
    from mobilerua.evaluation.rab.replay import audit_native_replay, reference_manifest

    cfg = validate_site(args.site)
    ref = reference_manifest(args.reference_task)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    _write_json(output / "primitive-reference.json", {k: v for k, v in ref.items() if k not in ("ready", "transport_exchanges")})

    def build_ctrl_cmd(source: Path, native_dir: Path, frozen_cal: Path, worker_timeout_s: int, coord_log: Path) -> list[str]:
        return [
            sys.executable,
            "-B",
            str(source / "scripts/evaluation/rab/reproduce.py"),
            "_run-controller",
            "--native-dir",
            str(native_dir),
            "--controller-dir",
            str(output / "controller"),
            "--reference-task",
            str(args.reference_task.resolve()),
            "--calibration",
            str(frozen_cal),
            "--simulator-source",
            str(cfg["simulator"]["resolved_source"]),
            "--timeout-s",
            str(worker_timeout_s),
            "--log",
            str(coord_log),
        ]

    returncode = _launch_native_and_controller(
        cfg,
        task=ref["task"],
        saved_episode=ref["saved_episode"],
        output=output,
        revision=args.revision,
        host=args.host,
        gpu=args.gpu,
        gpu_index=args.gpu_index,
        runtime_seconds=args.runtime_seconds,
        request_timeout_s=int(cfg["agent"].get("request_timeout_s", 900)),
        manifest_extra={"mode": "rab_native_primitive_replay", "source_reference": ref["source_task_dir"]},
        build_ctrl_cmd=build_ctrl_cmd,
    )
    audit = audit_native_replay(output, ref)
    audit["simulation_launcher_returncode"] = returncode
    _write_json(output / "reproduction-result.json", audit)
    print(json.dumps(audit, ensure_ascii=False, indent=2))
    return 0 if audit["passed"] and returncode == 0 else 1


def cmd_run(args) -> int:
    from mobilerua.config.rab import validate_site
    from mobilerua.evaluation.rab.online import audit_online_run

    cfg = validate_site(args.site)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)

    def build_ctrl_cmd(source: Path, native_dir: Path, frozen_cal: Path, worker_timeout_s: int, coord_log: Path) -> list[str]:
        cmd = [
            sys.executable,
            "-B",
            str(source / "scripts/evaluation/rab/reproduce.py"),
            "_run-online-controller",
            "--native-dir",
            str(native_dir),
            "--controller-dir",
            str(output / "controller"),
            "--calibration",
            str(frozen_cal),
            "--simulator-source",
            str(cfg["simulator"]["resolved_source"]),
            "--model",
            args.model,
            "--effort",
            args.effort,
            "--max-decisions",
            str(args.max_decisions),
            "--wall-seconds",
            str(args.wall_seconds),
            "--codex-executable",
            args.codex_executable,
            "--timeout-s",
            str(worker_timeout_s),
            "--log",
            str(coord_log),
        ]
        if args.sam_endpoint:
            cmd.extend(["--sam-endpoint", args.sam_endpoint])
        return cmd

    returncode = _launch_native_and_controller(
        cfg,
        task=args.task,
        saved_episode=args.saved_episode,
        output=output,
        revision=args.revision,
        host=args.host,
        gpu=args.gpu,
        gpu_index=args.gpu_index,
        runtime_seconds=args.runtime_seconds,
        request_timeout_s=args.request_timeout_s,
        manifest_extra={
            "mode": "rab_native_online_codex",
            "model": args.model,
            "effort": args.effort,
            "sam_enabled": bool(args.sam_endpoint),
            "wall_seconds": int(args.wall_seconds),
            "max_decisions": int(args.max_decisions),
        },
        build_ctrl_cmd=build_ctrl_cmd,
    )
    audit = audit_online_run(output)
    audit["simulation_launcher_returncode"] = returncode
    _write_json(output / "reproduction-result.json", audit)
    print(json.dumps(audit, ensure_ascii=False, indent=2))
    return 0 if audit["passed"] and returncode == 0 else 1


def cmd_collect_online(args) -> int:
    from mobilerua.evaluation.rab.online import audit_online_run

    audit = audit_online_run(args.run)
    print(json.dumps(audit, ensure_ascii=False, indent=2))
    return 0 if audit["passed"] else 1


def cmd_stop(args) -> int:
    from mobilerua.config.rab import remote_path, validate_site
    from mobilerua.runtime.b1k.simulation.cleanup import cleanup_script
    from mobilerua.runtime.b1k.simulation.ssh_transport import SSH

    cfg = validate_site(args.site)
    run = Path(args.run).expanduser().resolve(strict=True)
    task_path = run / "simulation" / "task.json"
    task = json.loads(task_path.read_text())
    script = cleanup_script(remote_path(task_path))
    ssh_env = _ssh_env(cfg)
    old_env = os.environ.copy()
    os.environ.update(ssh_env)
    try:
        ssh = SSH("root@" + task["host"])
        res = subprocess.run(
            ssh.command(ssh.host, shlex.join(["python3", "-c", script])),
            env=ssh.environment,
            text=True,
            capture_output=True,
            timeout=150,
        )
        print(res.stdout + res.stderr)
        return res.returncode
    finally:
        os.environ.clear()
        os.environ.update(old_env)


def cmd_collect(args) -> int:
    from mobilerua.evaluation.rab.replay import audit_native_replay, reference_manifest

    ref = reference_manifest(args.reference_task)
    audit = audit_native_replay(args.run, ref)
    print(json.dumps(audit, ensure_ascii=False, indent=2))
    return 0 if audit["passed"] else 1


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_check = sub.add_parser("check")
    p_check.add_argument("--site", type=Path, required=True)
    p_check.add_argument("--preflight-hosts", action="store_true")
    p_check.add_argument("--output", type=Path)

    p_off = sub.add_parser("replay-offline")
    p_off.add_argument("--site", type=Path, required=True)
    p_off.add_argument("--reference-task", type=Path, action="append", required=True)
    p_off.add_argument("--output", type=Path, required=True)

    p_rep = sub.add_parser("replay")
    p_rep.add_argument("--site", type=Path, required=True)
    p_rep.add_argument("--reference-task", type=Path, required=True)
    p_rep.add_argument("--output", type=Path, required=True)
    p_rep.add_argument("--revision", default="HEAD")
    p_rep.add_argument("--host")
    p_rep.add_argument("--gpu")
    p_rep.add_argument("--gpu-index", type=int, default=0)
    p_rep.add_argument("--runtime-seconds", type=int, default=1800)

    p_ctrl = sub.add_parser("_run-controller")
    p_ctrl.add_argument("--native-dir", type=Path, required=True)
    p_ctrl.add_argument("--controller-dir", type=Path, required=True)
    p_ctrl.add_argument("--reference-task", type=Path, required=True)
    p_ctrl.add_argument("--calibration", type=Path, required=True)
    p_ctrl.add_argument("--simulator-source", type=Path, required=True)
    p_ctrl.add_argument("--timeout-s", type=int, default=2700)
    p_ctrl.add_argument("--log", type=Path, required=True)

    p_run = sub.add_parser("run")
    p_run.add_argument("--site", type=Path, required=True)
    p_run.add_argument("--task", required=True)
    p_run.add_argument("--saved-episode", type=int, required=True)
    p_run.add_argument("--output", type=Path, required=True)
    p_run.add_argument("--revision", default="HEAD")
    p_run.add_argument("--model", default="gpt-6.2-sol")
    p_run.add_argument("--effort", default="medium")
    p_run.add_argument("--sam-endpoint")
    p_run.add_argument("--max-decisions", type=int, default=200)
    p_run.add_argument("--wall-seconds", type=int, default=1800)
    p_run.add_argument("--runtime-seconds", type=int, default=2400)
    p_run.add_argument("--request-timeout-s", type=int, default=1800)
    p_run.add_argument("--codex-executable", default="codex")
    p_run.add_argument("--host")
    p_run.add_argument("--gpu")
    p_run.add_argument("--gpu-index", type=int, default=0)

    p_on_ctrl = sub.add_parser("_run-online-controller")
    p_on_ctrl.add_argument("--native-dir", type=Path, required=True)
    p_on_ctrl.add_argument("--controller-dir", type=Path, required=True)
    p_on_ctrl.add_argument("--calibration", type=Path, required=True)
    p_on_ctrl.add_argument("--simulator-source", type=Path, required=True)
    p_on_ctrl.add_argument("--model", default="gpt-6.2-sol")
    p_on_ctrl.add_argument("--effort", default="medium")
    p_on_ctrl.add_argument("--sam-endpoint")
    p_on_ctrl.add_argument("--max-decisions", type=int, default=200)
    p_on_ctrl.add_argument("--wall-seconds", type=int, default=1800)
    p_on_ctrl.add_argument("--codex-executable", default="codex")
    p_on_ctrl.add_argument("--timeout-s", type=int, default=2700)
    p_on_ctrl.add_argument("--log", type=Path, required=True)

    p_stop = sub.add_parser("stop")
    p_stop.add_argument("--site", type=Path, required=True)
    p_stop.add_argument("--run", type=Path, required=True)

    p_col = sub.add_parser("collect")
    p_col.add_argument("--reference-task", type=Path, required=True)
    p_col.add_argument("--run", type=Path, required=True)

    p_col_on = sub.add_parser("collect-online")
    p_col_on.add_argument("--run", type=Path, required=True)

    args = parser.parse_args(argv)
    if args.command == "check":
        return cmd_check(args)
    if args.command == "replay-offline":
        return cmd_replay_offline(args)
    if args.command == "replay":
        return cmd_replay(args)
    if args.command == "_run-controller":
        return cmd_run_controller(args)
    if args.command == "run":
        return cmd_run(args)
    if args.command == "_run-online-controller":
        return cmd_run_online_controller(args)
    if args.command == "stop":
        return cmd_stop(args)
    if args.command == "collect-online":
        return cmd_collect_online(args)
    return cmd_collect(args)


if __name__ == "__main__":
    raise SystemExit(main())
