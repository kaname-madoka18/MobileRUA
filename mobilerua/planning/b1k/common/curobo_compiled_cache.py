"""Immutable Warp binaries shared between otherwise isolated worker caches."""
from functools import wraps
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
from mobilerua.config.b1k.paths import dependency_path
import platform
import sysconfig
import time
import uuid

from mobilerua.transport.b1k.file_io import read_text


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':')).encode()


def _atomic(path, data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name('.'+path.name+'.'+uuid.uuid4().hex)
    try:
        temporary.write_bytes(data)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


class CompiledArtifactCache:
    """Readers see complete immutable generations; writers never wait on a lock."""
    def __init__(self, root, identity):
        self.identity=dict(identity)
        self.root=Path(root)/_digest(_json(self.identity))

    def _entry(self, key):
        return self.root/_digest(_json(key))

    def restore(self, key, destination, names):
        entry=self._entry(key)
        manifest=json.loads(read_text(entry/'entry.json',refresh_parent=True))
        if manifest['identity']!=self.identity or manifest['key']!=key:
            raise ValueError('Compiled-cache identity mismatch')
        generation=manifest['generation']
        if Path(generation).name!=generation or generation in ('.','..'):
            raise ValueError('Invalid compiled-cache generation')
        buffers={}
        # Validate the complete pair before exposing either file to Warp.
        for name in names:
            if Path(name).name!=name:raise ValueError('Invalid compiled-cache filename')
            record=manifest['files'][name]
            data=(entry/generation/name).read_bytes()
            if len(data)!=record['bytes'] or _digest(data)!=record['sha256']:
                raise ValueError('Compiled-cache checksum mismatch: '+name)
            buffers[name]=data
        for name,data in buffers.items():
            # Private regular files let forced native rebuilds overwrite only
            # this worker's cache. Shared generations are never write targets.
            _atomic(Path(destination)/name,data)

    def publish(self, key, source, names):
        entry=self._entry(key);generation=uuid.uuid4().hex
        folder=entry/generation;folder.mkdir(parents=True)
        records={}
        for name in names:
            if Path(name).name!=name:raise ValueError('Invalid compiled-cache filename')
            data=(Path(source)/name).read_bytes()
            target=folder/name;target.write_bytes(data);target.chmod(0o444)
            records[name]=dict(bytes=len(data),sha256=_digest(data))
        # Last complete writer wins. Old generations remain valid for readers
        # that already opened the old pointer, including other NAS clients.
        _atomic(entry/'entry.json',_json(dict(identity=self.identity,key=key,
            generation=generation,files=records)))


def _identity(source_root, warp, context):
    source=Path(source_root)
    package=Path(warp.__file__).parent
    files=['config.py','_src/context.py','_src/build.py','_src/codegen.py']
    versions={name:importlib.metadata.version(name) for name in ('warp-lang','torch')}
    # RECORD also identifies the installed native compiler/binary distribution.
    record=importlib.metadata.distribution('warp-lang').read_text('RECORD') or ''
    runtime=context.runtime
    return dict(schema=1,curobo_inventory=_digest((dependency_path('vendor/curobo/runtime_inventory.json',root=source)).read_bytes()),
        versions=versions,warp_record=_digest(record.encode()),
        warp_implementation={name:_digest((package/name).read_bytes()) for name in files},
        warp_toolkit=str(runtime.toolkit_version),warp_driver=str(runtime.driver_version),
        python_abi=sysconfig.get_config_var('SOABI'),machine=platform.machine(),system=platform.system())


def install_warp_compiled_cache(root, source_root, event_path, *, warp_module=None,
                                module_type=None, identity=None):
    """Wrap only cold module compilation, never individual launches or solvers.

    Warp still decides whether to compile and loads/verifies its own binary.
    Cache failures are misses; native errors and return values are unchanged.
    """
    if warp_module is None:
        import warp as warp_module
    context=None
    if module_type is None:
        from warp._src import context
        module_type=context.Module
    original=module_type._compile
    if getattr(original,'_harness_compiled_cache',False):return
    cache=None

    def event(**fields):
        try:
            path=Path(event_path);path.parent.mkdir(parents=True,exist_ok=True)
            with path.open('a') as stream:stream.write(json.dumps(dict(at=time.time(),**fields))+'\n')
        except OSError:
            pass  # Diagnostic failure must not change a native solve.

    @wraps(original)
    def compile_module(module,device=None,output_dir=None,output_name=None,output_arch=None,
                       use_ptx=None,options=None):
        nonlocal cache
        call=lambda:original(module,device,output_dir,output_name,output_arch,use_ptx,options)
        if (device is None or not device.is_cuda or output_dir is None or output_name is None
                or options is None
                or not warp_module.config.cache_kernels or module.options.get('strip_hash',False)
                or options.get('verify_autograd_array_access',False)):
            return call()
        began=time.perf_counter();hit=False;error=None;key=None;names=None
        try:
            if cache is None:
                cache=CompiledArtifactCache(root,identity if identity is not None
                    else _identity(source_root,warp_module,context))
            block_dim=options['block_dim']
            names=(output_name,module._get_meta_name(block_dim=block_dim))
            key=dict(module_hash=module.get_module_hash(block_dim).hex(),
                arch=str(device.arch),binary=output_name,metadata=names[1],block_dim=block_dim)
            if not all((Path(output_dir)/name).is_file() for name in names):
                cache.restore(key,output_dir,names);hit=True
        except FileNotFoundError:
            pass
        except (OSError,ValueError,KeyError,TypeError) as problem:
            error=str(problem)
        restored=time.perf_counter()
        compiled=call()  # Native compilation/load errors propagate unchanged.
        finished=time.perf_counter();published=False
        if not hit and key is not None and names is not None:
            try:
                cache.publish(key,output_dir,names);published=True
            except (OSError,ValueError,KeyError,TypeError) as problem:
                error=str(problem)
        event(module=module.name,key=key,hit=hit,compiled=compiled,published=published,error=error,
            cache_root=None if cache is None else str(cache.root),
            restore_seconds=restored-began,native_seconds=finished-restored,
            publish_seconds=time.perf_counter()-finished)
        return compiled

    compile_module._harness_compiled_cache=True
    module_type._compile=compile_module
