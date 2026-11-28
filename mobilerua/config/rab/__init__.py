"""RAB 配置加载、部署校验与外部官方仿真来源检查；不引入模拟器包。"""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import subprocess

import yaml


ROOT = Path(__file__).resolve().parents[3]
SIMULATOR_REVISION = "fa207f52d8da139f591f9dc590eb002c58f72383"
SIMULATOR_URL = "https://github.com/AetherLabsAI/RobotAgentBench.git"


def merge(base, updates):
    result = copy.deepcopy(base)
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def _configured_path(value, base):
    path = Path(value).expanduser()
    return path if path.is_absolute() else (base / path)


_ACTIVE_MOUNT_MAP: tuple[str | None, str | None] = (None, None)


def _mount_prefixes(deployment=None):
    spec = os.environ.get("MOBILERUA_PATH_MAP", "").strip()
    if spec and "=" in spec:
        local_root, remote_root = spec.split("=", 1)
        return local_root.rstrip("/"), remote_root.rstrip("/")
    if isinstance(deployment, dict) and deployment.get("workspace") and deployment.get("remote_workspace"):
        lp = list(Path(deployment["workspace"]).expanduser().parts)
        rp = list(Path(deployment["remote_workspace"]).expanduser().parts)
        while len(lp) > 1 and len(rp) > 1 and lp[-1] == rp[-1]:
            lp.pop(); rp.pop()
        if lp != rp:
            return str(Path(*lp)).rstrip("/"), str(Path(*rp)).rstrip("/")
    return _ACTIVE_MOUNT_MAP


def remote_path(path, *, deployment=None):
    """Map local workspace path to remote mount path when configured."""
    text = str(path)
    local_root, remote_root = _mount_prefixes(deployment)
    if local_root and remote_root and (text == local_root or text.startswith(local_root + "/")):
        return remote_root + text[len(local_root):]
    return text


def local_path(path, *, deployment=None):
    """Map remote mount path back to local workspace path when configured."""
    text = str(path)
    local_root, remote_root = _mount_prefixes(deployment)
    if local_root and remote_root and (text == remote_root or text.startswith(remote_root + "/")):
        return local_root + text[len(remote_root):]
    return text


def verify_simulator_source(path):
    """Verify the external official RobotAgentBench checkout matches pinned fa207f52."""
    source = Path(path).expanduser().resolve(strict=True)
    if not (source / "src" / "robotagentbench").is_dir():
        raise ValueError(f"Missing src/robotagentbench in simulator source: {source}")
    if not (source / "resources" / "assets-0.1.7.json").is_file():
        raise ValueError(f"Missing resources/assets-0.1.7.json in simulator source: {source}")
    if (source / ".git").exists():
        commit = subprocess.check_output(
            ["git", "-C", str(source), "rev-parse", "HEAD"], text=True, timeout=10
        ).strip()
        if commit != SIMULATOR_REVISION:
            raise ValueError(
                f"Expected RobotAgentBench revision {SIMULATOR_REVISION}, got {commit}"
            )
    return source


def load(path, *, _seen=()):
    path = _configured_path(path, ROOT).resolve(strict=True)
    if path in _seen:
        raise ValueError("Configuration inheritance cycle")
    config = yaml.safe_load(path.read_text())
    if not isinstance(config, dict):
        raise ValueError("An evaluation mapping is required")
    parent = config.pop("extends", None)
    if parent:
        config = merge(load(path.parent / parent, _seen=(*_seen, path)), config)
    config["config_path"] = str(path)
    if config.get("schema_version") != 1:
        raise ValueError("Unsupported RAB configuration schema")
    sim = config.get("simulator") or {}
    if sim.get("revision") != SIMULATOR_REVISION:
        raise ValueError(f"Simulator revision must equal {SIMULATOR_REVISION}")
    deployment = config.get("deployment") or {}
    if not deployment.get("owner"):
        raise ValueError("deployment.owner is required")
    if not deployment.get("remote_workspace") and deployment.get("workspace"):
        workspace = Path(deployment["workspace"]).expanduser().resolve()
        deployment["remote_workspace"] = remote_path(workspace, deployment=deployment)
    budget = deployment.get("memory_budget_mib")
    if type(budget) is not int or budget <= 0:
        raise ValueError("Positive integer required: deployment.memory_budget_mib")
    return config


def _entry_exists_on_nas(entry: Path, *, deployment=None) -> bool:
    if entry.exists():
        return True
    if entry.is_symlink():
        target = os.readlink(entry)
        local_root, remote_root = _mount_prefixes(deployment)
        if local_root and remote_root and target.startswith(remote_root + "/"):
            return Path(local_root + target[len(remote_root):]).exists()
    return False


def validate_site(site_path, profile_path=None):
    """Merge a RAB profile with a site deployment YAML and verify external paths."""
    profile_file = (
        Path(profile_path)
        if profile_path is not None
        else ROOT / "configs/rab/prepare-to-leave.yaml"
    )
    profile = load(profile_file)
    site = yaml.safe_load(Path(site_path).read_text())
    if not isinstance(site, dict) or site.get("schema_version") != 1:
        raise ValueError("An explicit deployment schema_version=1 is required")
    config = merge(profile, site)
    global _ACTIVE_MOUNT_MAP
    pair = _mount_prefixes(config.get("deployment"))
    if pair[0] and pair[1]:
        _ACTIVE_MOUNT_MAP = pair
    if config["simulator"].get("revision") != SIMULATOR_REVISION:
        raise ValueError(f"Expected RobotAgentBench revision {SIMULATOR_REVISION}")
    sim_source = verify_simulator_source(config["simulator"]["source"])
    env_root = Path(config["simulator"]["environment_root"]).expanduser().resolve(strict=True)
    for rel in (
        "sim/Assets-0.1.7",
        "sim/SavedConfigurations-0.2.17/release.json",
        "sim/.venv/bin/python",
        "sim/python311/bin/python",
    ):
        if not _entry_exists_on_nas(env_root / rel, deployment=config.get("deployment")):
            raise FileNotFoundError(f"Missing RobotAgentBench runtime entry: {env_root / rel}")
    runtime = config.get("runtime") or {}
    for key in ("image", "prefix"):
        p = Path(runtime[key]).expanduser()
        if not p.exists():
            raise FileNotFoundError(f"Missing runtime.{key}: {p}")
    cal_path = Path(
        config.get("robot_calibration")
        or (ROOT / "mobilerua/robots/agibot_g1/assets/robot_calibration.json")
    ).expanduser().resolve(strict=True)
    config["simulator"]["resolved_source"] = str(sim_source)
    config["simulator"]["resolved_environment_root"] = str(env_root)
    config["resolved_robot_calibration"] = str(cal_path)
    return config
