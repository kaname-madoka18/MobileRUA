"""B1K cuRobo worker assembly."""
import argparse
import json
from multiprocessing.connection import Listener
import os
from pathlib import Path
import traceback
from mobilerua.config.b1k.paths import ROOT
from mobilerua.planning.b1k.common.curobo_process import pin_runtime

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--socket', required=True)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--directory', type=Path, required=True)
    parser.add_argument('--urdf', required=True)
    parser.add_argument('--persistent',action='store_true')
    args = parser.parse_args()
    args.directory.mkdir(parents=True,exist_ok=True)
    config=json.loads(args.config.read_text())
    # Compiler modules may capture their environment on import. Select paths
    # before pin_runtime imports cuRobo/Torch, not after the engine is loaded.
    from mobilerua.planning.b1k.common.curobo_tensor_cache import configure_tensor_compiler_cache
    tensor_cache=configure_tensor_compiler_cache(config,ROOT)
    (args.directory/'tensor_compiler_cache.json').write_text(json.dumps(tensor_cache,indent=2)+'\n')
    runtime_source=pin_runtime()
    from mobilerua.planning.b1k.common.curobo_tensor_runtime import configure_tensor_execution
    tensor_execution=configure_tensor_execution(config)
    (args.directory/'tensor_execution.json').write_text(json.dumps(tensor_execution,indent=2)+'\n')
    (args.directory/'runtime_source.json').write_text(json.dumps(runtime_source,indent=2)+'\n')
    # Keep the CUDA runtime caches off the full /data volume and root disk.
    from curobo import runtime
    import curobo._src.runtime as internal_runtime
    cache = os.environ['CUROBO_CACHE_DIR']
    runtime.cache_dir = internal_runtime.cache_dir = cache
    from mobilerua.planning.b1k.common.curobo_transport import encode, decode
    if config.get('curobo_compiled_cache_dir'):
        from mobilerua.planning.b1k.common.curobo_compiled_cache import install_warp_compiled_cache
        install_warp_compiled_cache(config['curobo_compiled_cache_dir'],ROOT,
            args.directory/'compiled_cache.jsonl')
        from mobilerua.planning.b1k.common.curobo_cuda_core_cache import install_cuda_core_compiled_cache
        install_cuda_core_compiled_cache(config['curobo_compiled_cache_dir'],ROOT,
            args.directory/'cuda_core_compiled_cache.jsonl')
    mapper_only=bool(config.get('curobo_mapper_only'))
    if mapper_only:
        from mobilerua.perception.mapping.curobo_mapper import CuRoboMappingEngine
    else:
        from mobilerua.planning.b1k.curobo_engine import CuRoboEngine
    from mobilerua.planning.b1k.common.curobo_gc import StartupHeapGCFreeze
    startup_gc=StartupHeapGCFreeze(not mapper_only and
        config.get('curobo_gc_freeze_startup_heap', True))
    try:
        with startup_gc:
            if mapper_only:
                engine=CuRoboMappingEngine(config)
            else:
                engine=CuRoboEngine(config,args.directory,args.urdf)
            engine.report['runtime_source']=runtime_source
            engine.report['startup_gc']=startup_gc.report
            engine.report['tensor_compiler_cache']=tensor_cache
            engine.report['tensor_execution']=tensor_execution
            key = bytes.fromhex(os.environ.pop('CUROBO_IPC_KEY'))
            listener = Listener(args.socket, family='AF_UNIX', authkey=key)
            os.chmod(args.socket,0o600)
            try:
                running=True
                while running:
                    with listener.accept() as connection:
                        connection.send(dict(ready=True,persistent=args.persistent,**engine.report))
                        while True:
                            try:request = decode(connection.recv())
                            except (EOFError,ConnectionError):break
                            operation=request.get('operation')
                            if operation in ('close','shutdown'):
                                if operation=='shutdown':running=False
                                break
                            try:
                                result = engine.handle(request)
                                connection.send({'ok':True,'result':encode(result)})
                            except Exception as error:
                                traceback.print_exc()
                                try:connection.send({'ok':False,'error':f'{type(error).__name__}: {error}'})
                                except ConnectionError:break
                    if not args.persistent:break
            finally:
                listener.close()
                Path(args.socket).unlink(missing_ok=True)
    finally:
        (args.directory/'startup_gc.json').write_text(json.dumps(startup_gc.report,indent=2)+'\n')


if __name__ == "__main__":
    main()
