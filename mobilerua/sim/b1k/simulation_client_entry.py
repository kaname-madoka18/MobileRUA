"""Apply this repository's task-local Isaac binding and run its worker."""
from mobilerua.config.b1k.paths import ROOT
from contextlib import contextmanager
import argparse
import json
import os
from pathlib import Path
import runpy
import sys

@contextmanager
def prewarm_navigation(arguments,root):
    parser=argparse.ArgumentParser(add_help=False)
    parser.add_argument('--run',type=Path,required=True)
    options,_=parser.parse_known_args(arguments)
    request=options.run.resolve()/'request.json'
    config=json.loads(request.read_text())
    if config.get('localization_backend')=='orbslam3_rgbd':
        for name in ('orbslam3_executable','orbslam3_vocabulary'):
            value=config.get(name)
            path=Path(value) if value else None
            if path is None or not path.is_file() or not path.stat().st_size:
                raise FileNotFoundError(f'{name} is unavailable on this host: {value}; prepare using this checkout or configure HARNESS_REMOTE_ROOT')
            if name=='orbslam3_executable' and not os.access(path,os.X_OK):
                raise PermissionError(f'ORB executable is not executable on this host: {path}')
    command=None
    if config.get('motion_backend')=='curobo':
        output=Path(os.environ['SIM_WORKER_DIR'])/'navigation_prewarm'
        command=[sys.executable,'-m', 'mobilerua.evaluation.b1k.probes.prewarm_navigation',
            '--config',str(request),'--gpu',os.environ['SIM_PHYSICAL_GPU'],
            '--output',str(output)]
    from mobilerua.runtime.b1k.startup_prewarm import background_navigation_prewarm
    with background_navigation_prewarm(command):
        yield

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--entry',type=Path,required=True)
    parser.add_argument('arguments',nargs=argparse.REMAINDER)
    args=parser.parse_args()
    root=ROOT
    entry=args.entry.resolve(strict=True)
    if not entry.is_relative_to(root):parser.error('Entry must belong to this repository')
    if 'SIM_WORKER_DIR' not in os.environ:parser.error('An owned SIM_WORKER_DIR is required')
    sys.path.insert(0,str(root))
    arguments=args.arguments[1:] if args.arguments[:1]==['--'] else args.arguments
    run_parser=argparse.ArgumentParser(add_help=False)
    run_parser.add_argument('--run',type=Path,required=True)
    selected,_=run_parser.parse_known_args(arguments)
    config=json.loads((selected.run/'request.json').read_text())
    source_binding=None
    if config.get('simulator_revision'):
        from mobilerua.config.b1k import configure_simulator
        source_binding=configure_simulator(root,config['simulator_revision'],
            Path(os.environ['SIM_WORKER_DIR'])/'simulator_source.json')
        from mobilerua.robots.r1_pro.profile import dataset_overlay
        os.environ['OMNIGIBSON_DATA_PATH']=str(dataset_overlay(
            (root/'data/datasets').resolve(strict=True),selected.run/'runtime/robot_assets'))
    with prewarm_navigation(arguments,root):
        from mobilerua.sim.b1k.isaac_binding import install, defer_behavior_temp_cleanup
        install();defer_behavior_temp_cleanup()
        if source_binding is not None:
            actual={}
            for module,directory in source_binding['module_roots'].items():
                loaded=sys.modules.get(module)
                if loaded is not None:
                    origin=str(Path(loaded.__file__).resolve())
                    if not Path(origin).is_relative_to(directory):
                        raise RuntimeError('Loaded simulator module differs from its pinned source: '+module)
                    actual[module]=origin
            source_binding.update(loaded_module_origins=actual,python=sys.version,
                executable=sys.executable,data_path=os.environ['OMNIGIBSON_DATA_PATH'])
            (Path(os.environ['SIM_WORKER_DIR'])/'simulator_source.json').write_text(json.dumps(source_binding,indent=2)+'\n')
        sys.argv=[str(entry),*arguments]
        runpy.run_path(str(entry),run_name='__main__')

if __name__=='__main__':main()
