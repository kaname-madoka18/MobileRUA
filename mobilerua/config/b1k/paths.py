"""Repository-local paths and explicitly configured runtime locations."""
from __future__ import annotations

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def repo_path(value):
    path = Path(os.path.expandvars(str(value))).expanduser()
    return path if path.is_absolute() else ROOT / path


def dependency_path(value, *, root=ROOT):
    """Resolve explicitly installed native dependencies without importing them."""
    mappings=json.loads(os.environ.get('B1K_DEPENDENCY_SOURCES','{}'))
    for prefix,folder in sorted(mappings.items(),key=lambda row:-len(row[0])):
        if value == prefix:
            return Path(folder).resolve(strict=True)
        if value.startswith(prefix+'/'):
            base=Path(folder).resolve(strict=True)
            path=(base/value[len(prefix)+1:]).resolve(strict=True)
            if not path.is_relative_to(base):raise ValueError('Dependency path escapes its root')
            return path
    return Path(root)/value




def cache_root():
    return repo_path(os.environ.get('HARNESS_CACHE_ROOT', 'cache'))


def curobo_python():
    return str(repo_path(os.environ.get('CUROBO_PYTHON', '../envs/curobo-v090/bin/python')))


def curobo_config():
    return dict(curobo_python=curobo_python(), curobo_cache_dir=str(cache_root() / 'curobo'),
        curobo_cuda_home=os.environ.get('CUDA_HOME', '/usr/local/cuda'))


def _path_mappings():
    mappings = json.loads(os.environ.get('HARNESS_PATH_MAP', '[]'))
    if os.environ.get('HARNESS_REMOTE_ROOT'):
        mappings = [[str(ROOT), os.environ['HARNESS_REMOTE_ROOT']], *mappings]
    return [(Path(a).expanduser(), Path(b).expanduser()) for a, b in mappings]


def _mapped(value, mappings):
    path = Path(value)
    for source, target in sorted(mappings, key=lambda pair: len(str(pair[0])), reverse=True):
        try:
            return target / path.relative_to(source)
        except ValueError:
            pass
    return path


def remote_path(value):
    return str(_mapped(value, _path_mappings()))


def local_path(value):
    path = Path(value)
    return path if path.exists() else _mapped(path, [(b, a) for a, b in _path_mappings()])


"""Compatibility exports; implementation belongs to its benchmark package."""
_COMPAT_EXPORTS = {'robot_urdf': 'mobilerua.robots.r1_pro.paths'}
def __getattr__(name):
    from importlib import import_module
    if name not in _COMPAT_EXPORTS:
        raise AttributeError(name)
    return getattr(import_module(_COMPAT_EXPORTS[name]), name)
