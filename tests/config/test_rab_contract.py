"""RAB 来源清单、包隔离与注册表契约测试。"""
import os
from pathlib import Path
import subprocess
import sys

import yaml

import mobilerua
from mobilerua.config.rab import SIMULATOR_REVISION, load
from mobilerua.core.provenance import source_manifest


ROOT = Path(__file__).resolve().parents[2]


def test_rab_package_provenance_and_no_legacy_imports():
    manifest = source_manifest()
    assert len(manifest["files"]) > 0
    forbidden = ("from src.", "import src.", "from primitives.", "import primitives.", "from deployment.")
    for path in sorted((ROOT / "mobilerua").rglob("*.py")):
        if "__pycache__" in path.parts or "rab" not in path.parts:
            continue
        text = path.read_text()
        for pat in forbidden:
            assert pat not in text, f"{path.relative_to(ROOT)} contains {pat}"


def test_rab_registered_and_light_import_avoids_pydantic(tmp_path):
    code = """
import importlib.abc, sys
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'pydantic' or fullname.startswith('pydantic.'):
            raise ImportError('coordinator dependency blocked')
sys.meta_path.insert(0, Block())
import mobilerua
assert 'rab' in mobilerua.list_environments()
assert 'pydantic' not in sys.modules
"""
    subprocess.run(
        [sys.executable, "-c", code],
        cwd=tmp_path,
        env=dict(os.environ, PYTHONPATH=str(ROOT)),
        check=True,
        timeout=20,
    )


def test_rab_profile_config_contract():
    cfg = load(ROOT / "configs/rab/prepare-to-leave.yaml")
    assert cfg["benchmark"] == "rab"
    assert cfg["action_dimensions"] == 22
    assert cfg["control_hz"] == 20
    assert cfg["selection"]["task"] == "prepare_to_leave"
    assert cfg["simulator"]["revision"] == SIMULATOR_REVISION

    broken = ROOT / "configs/rab/deployment.example.yaml"
    data = yaml.safe_load(broken.read_text())
    assert data["simulator"]["revision"] == SIMULATOR_REVISION
