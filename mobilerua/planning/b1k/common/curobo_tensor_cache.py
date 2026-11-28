from mobilerua.config.b1k.paths import dependency_path
"""Keep the native tensor compiler's disk cache across isolated worker exits."""
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import sysconfig


def configure_tensor_compiler_cache(config, source_root):
    """Select disk paths only; PyTorch and Triton retain all native cache guards.

    This runs before importing the motion engine. Versioned, device-specific
    namespaces avoid mixing worker installations, while native graph/content
    keys still decide whether an artifact is reusable. Cache setup failure
    leaves the caller's private paths and normal compilation available.
    """
    report = dict(enabled=bool(config.get('curobo_tensor_compiler_cache', True)), active=False)
    if not report['enabled'] or config.get('curobo_mapper_only'):
        return report
    shared = config.get('curobo_tensor_compiler_cache_dir')
    if shared is None:
        root = config.get('curobo_compiled_cache_dir')
        if not root:
            return report
        shared = Path(root) / 'tensor_compiler'
    try:
        inventory = dependency_path('vendor/curobo/runtime_inventory.json', root=source_root)
        identity = dict(schema=1,
            runtime_inventory=hashlib.sha256(inventory.read_bytes()).hexdigest(),
            versions={name:importlib.metadata.version(name) for name in ('torch', 'triton')},
            python_abi=sysconfig.get_config_var('SOABI'), machine=platform.machine(),
            cuda_visible_devices=os.environ['CUDA_VISIBLE_DEVICES'])
        digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        folder = Path(shared) / digest
        paths = dict(TORCHINDUCTOR_CACHE_DIR=folder / 'inductor', TRITON_CACHE_DIR=folder / 'triton')
        for path in paths.values():
            path.mkdir(parents=True, exist_ok=True)
        # Keep native eligibility, hashing, locking, precision and opt-out flags.
        os.environ.update({name:str(path) for name,path in paths.items()})
        report.update(active=True, identity=identity, namespace=str(folder),
            paths={name:str(path) for name,path in paths.items()})
    except (OSError, KeyError, ValueError, importlib.metadata.PackageNotFoundError) as error:
        report['setup_error'] = repr(error)
    return report
