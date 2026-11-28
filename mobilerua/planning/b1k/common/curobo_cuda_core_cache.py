"""Persist the pinned cuda.core compiler's CUBIN and template symbol mapping."""
from functools import lru_cache, wraps
import base64
import importlib.metadata
import json
import os
from pathlib import Path
from mobilerua.config.b1k.paths import dependency_path
import platform
import sysconfig
import time

from mobilerua.planning.b1k.common.curobo_compiled_cache import CompiledArtifactCache, _atomic, _digest, _json


# The adapter below preserves this runtime's exact ProgramOptions. A changed
# native implementation uses its own compiler until the adapter is reviewed.
_NATIVE_SHA256='726a5da9cb1db7ae16b706136a63c075158b08571fdaeab182a08490889e0835'
_ARTIFACTS=('kernel.cubin','symbols.json')


@lru_cache(maxsize=16)
def _cuda_header_tree(directory):
    """Fingerprint immutable toolkit includes once per worker, including aliases."""
    root=Path(directory)
    records=[]
    def visit(folder,ancestors):
        resolved=folder.resolve(strict=True)
        if resolved in ancestors:raise ValueError('Cyclic CUDA include directory')
        for path in sorted(folder.iterdir()):
            if path.is_dir():visit(path,ancestors|{resolved})
            elif path.is_file():records.append([str(path.relative_to(root)),_digest(path.read_bytes())])
    visit(root,set())
    if not records:raise ValueError('Empty CUDA include directory')
    return _digest(_json(records))


def _include_keys(include_dirs,kernel_root,native):
    automatic=[native.pathfinder.find_nvidia_header_directory(name) for name in ('cudart','nvrtc')]
    automatic=[Path(p).resolve() for p in automatic if p and Path(p).is_dir()]
    toolkit=os.environ.get('CUDA_HOME')
    toolkit=Path(toolkit).resolve() if toolkit else None
    keys=[]
    for value in [*include_dirs,*automatic]:
        path=Path(value).resolve()
        if path.is_relative_to(kernel_root):keys.append(dict(bundled=str(path.relative_to(kernel_root))))
        elif path in automatic or toolkit is not None and path.is_relative_to(toolkit):
            keys.append(dict(cuda_headers=_cuda_header_tree(str(path))))
        else:raise ValueError('Unidentified external include tree: '+str(path))
    return keys


def _identity(source_root):
    from cuda.bindings import driver,nvrtc
    source=Path(source_root)
    kernels=dependency_path('vendor/curobo/curobo/_src/curobolib/kernels',root=source)
    versions={name:importlib.metadata.version(name) for name in ('cuda-core','cuda-bindings','torch')}
    result,major,minor=nvrtc.nvrtcVersion()
    if int(result):raise ValueError('Cannot identify NVRTC version')
    result,driver_version=driver.cuDriverGetVersion()
    if int(result):raise ValueError('Cannot identify CUDA driver version')
    # Include actual transitive headers, rather than trusting only the inventory
    # or the native hash (which covers top-level .cu files only).
    headers={str(p.relative_to(kernels)):_digest(p.read_bytes())
        for p in sorted(kernels.rglob('*')) if p.suffix in ('.h','.hpp','.cuh','.cu')}
    if not headers:raise ValueError('Missing bundled CUDA kernel sources')
    return dict(schema=1,backend='cuda_core',
        curobo_inventory=_digest((dependency_path('vendor/curobo/runtime_inventory.json',root=source)).read_bytes()),
        implementation=_NATIVE_SHA256,headers=_digest(_json(headers)),versions=versions,
        nvrtc=[major,minor],driver=driver_version,
        python_abi=sysconfig.get_config_var('SOABI'),machine=platform.machine(),system=platform.system())


def _compile_object(owner,source_files,kernel_name,include_dirs,native,cuda):
    """Exact Program setup of the checksum-pinned native _compile_kernel."""
    source=owner._read_sources(source_files,include_dirs)
    includes=[str(p) for p in include_dirs]
    for library in ('cudart','nvrtc'):
        path=native.pathfinder.find_nvidia_header_directory(library)
        if path is not None and os.path.isdir(path):includes.append(path)
    if not any(os.path.exists(os.path.join(p,'nvrtc.h')) for p in includes):
        native.log_and_raise('CUDA NVRTC include directory not found, compilation may fail')
    options=dict(std='c++17',arch=owner.arch,include_path=includes,ftz=True,fma=True,
        prec_div=False,prec_sqrt=False,lineinfo=True,device_code_optimize=True)
    if native.cuda_debug_compile:
        options['debug']=True;del options['device_code_optimize']
    options=cuda.ProgramOptions(**options)
    try:
        program=cuda.Program(source,code_type='c++',options=options)
        module=program.compile('cubin',name_expressions=(kernel_name,))
        kernel=module.get_kernel(kernel_name)
        native.log_info(f'Successfully compiled kernel: {kernel_name}')
        return kernel,module
    except Exception as error:
        native.log_and_raise(f'Failed to compile kernel {kernel_name}: {error}')
        raise


def _symbol_mapping(mapping):
    # Preserve the exact str/bytes types: the pinned CUDA bindings require
    # lowered names as bytes even though their generated stub says str.
    def encode(value):
        if isinstance(value,bytes):return {'bytes':base64.b64encode(value).decode('ascii')}
        if isinstance(value,str):return {'text':value}
        raise ValueError('Invalid CUDA symbol mapping')
    return [[encode(name),encode(lowered)] for name,lowered in mapping.items()]


def _restore_symbols(records):
    def decode(value):
        if set(value)=={'bytes'}:return base64.b64decode(value['bytes'],validate=True)
        if set(value)=={'text'} and isinstance(value['text'],str):return value['text']
        raise ValueError('Invalid CUDA symbol mapping')
    return {decode(name):decode(lowered) for name,lowered in records}


def install_cuda_core_compiled_cache(root,source_root,event_path,*,kernel_module=None,
                                     cuda_module=None,identity=None,private_root=None):
    """Only cold compilations consult disk; native in-memory cache/sync stay intact."""
    if kernel_module is None:
        try:
            from curobo._src.curobolib.backends.cuda_core_backend import kernel_cache as kernel_module
        except ImportError:
            return False  # Other native backends do not need this adapter.
        try:
            if _digest(Path(kernel_module.__file__).read_bytes())!=_NATIVE_SHA256:return False
        except OSError:
            return False
    if cuda_module is None:
        try:
            from cuda import core as cuda_module
        except ImportError:
            return False
    kind=kernel_module.CudaCoreKernelCache
    original=kind._compile_kernel
    if getattr(original,'_harness_compiled_cache',False):return True
    source=Path(source_root).resolve()
    kernel_root=dependency_path('vendor/curobo/curobo/_src/curobolib/kernels',root=source)
    private=Path(private_root if private_root is not None else os.environ['CUROBO_CACHE_DIR'])/'cuda_core'
    cache=None

    def event(**fields):
        try:
            path=Path(event_path);path.parent.mkdir(parents=True,exist_ok=True)
            with path.open('a') as stream:stream.write(json.dumps(dict(at=time.time(),**fields))+'\n')
        except OSError:
            pass

    @wraps(original)
    def compile_kernel(owner,source_files,kernel_name,include_dirs,compile_flags):
        nonlocal cache
        began=time.perf_counter();error=None;key=None;folder=None
        try:
            # V2-Fast also supplies toolkit includes explicitly. Fingerprint
            # those and NVRTC/cudart's automatic headers; unknown trees bypass.
            includes=_include_keys(include_dirs,kernel_root,kernel_module)
            if cache is None:
                cache=CompiledArtifactCache(root,identity if identity is not None else _identity(source))
            # V2-Fast's in-memory key contains raw source bytes and absolute
            # paths. Persist the same content under snapshot-independent paths.
            sources=[[str(Path(p).resolve().relative_to(kernel_root)),_digest(Path(p).read_bytes())]
                for p in source_files]
            key=dict(native_sources=sources,
                kernel=kernel_name,arch=owner.arch,includes=includes,flags=list(compile_flags),
                debug=bool(kernel_module.cuda_debug_compile),symbols_format=2)
            folder=private/_digest(_json(key))
            cache.restore(key,folder,_ARTIFACTS)
            mapping=_restore_symbols(json.loads((folder/'symbols.json').read_text()))
            obj=cuda_module.ObjectCode.from_cubin((folder/'kernel.cubin').read_bytes(),symbol_mapping=mapping)
            result=obj.get_kernel(kernel_name)
        except FileNotFoundError:
            pass
        except Exception as problem:
            error=str(problem)  # Includes a stale/unsupported binary load: compile normally.
        else:
            event(kernel=kernel_name,key=key,hit=True,compiled=False,published=False,error=None,
                cache_root=str(cache.root),restore_seconds=time.perf_counter()-began,
                native_seconds=0.,publish_seconds=0.)
            return result
        restored=time.perf_counter()
        if key is None:
            # Fingerprinting/compatibility problems must not affect native solves.
            result=original(owner,source_files,kernel_name,include_dirs,compile_flags)
            module=None
        else:
            result,module=_compile_object(owner,source_files,kernel_name,include_dirs,kernel_module,cuda_module)
        finished=time.perf_counter();published=False
        if module is not None:
            try:
                code=module.code
                data=bytes(code) if isinstance(code,(bytes,bytearray)) else Path(code).read_bytes()
                _atomic(folder/'kernel.cubin',data)
                _atomic(folder/'symbols.json',_json(_symbol_mapping(module.symbol_mapping)))
                cache.publish(key,folder,_ARTIFACTS);published=True
            except Exception as problem:
                error=str(problem)
        event(kernel=kernel_name,key=key,hit=False,compiled=True,published=published,error=error,
            cache_root=None if cache is None else str(cache.root),restore_seconds=restored-began,
            native_seconds=finished-restored,publish_seconds=time.perf_counter()-finished)
        return result

    compile_kernel._harness_compiled_cache=True
    kind._compile_kernel=compile_kernel
    return True
