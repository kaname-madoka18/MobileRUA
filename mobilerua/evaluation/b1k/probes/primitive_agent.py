"""Submit Python cells to an existing physical-primitive episode; never starts simulation."""
from mobilerua.config.b1k.paths import ROOT
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import uuid
sys.path.insert(0,str(ROOT))
from mobilerua.config.b1k.paths import local_path
from mobilerua.transport.b1k.file_io import read_text
from mobilerua.transport.b1k.files import write_json
from mobilerua.commands.b1k.protocol import validate_action
from mobilerua.commands.b1k.cell_protocol import project_observed
import numpy as np


def read(path):
    try:return json.loads(read_text(path, refresh_parent=True))
    except FileNotFoundError:return {}


def localize(value):
    if isinstance(value,str):return str(local_path(value)) if value.startswith('/') and '\n' not in value else value
    if isinstance(value,dict):return {k:localize(v) for k,v in value.items()}
    if isinstance(value,list):return [localize(v) for v in value]
    return value


def cell_result(episode, identifier):
    result=read(episode/'primitives/results'/f'{identifier}.json') or dict(status='queued',request_id=identifier)
    native=read(episode/'result.json')
    if native.get('status') not in (None,'initializing','running') and result.get('status') in ('queued','running'):
        result=dict(result,cell_status=result['status'],status='error',
            error='Episode ended before cell reply: '+str(native.get('error',native['status'])),
            native_status=native['status'])
    return result


def _execute_frozen_cli(episode):
    """Keep submission validation bound to the same source as the live policy."""
    source=episode.resolve()/'source'
    if source==ROOT or not source.exists():return
    relative='mobilerua/evaluation/b1k/probes/primitive_agent.py'
    entry=source/relative
    expected=read(episode/'source_manifest.json').get('files',{}).get(relative)
    if not entry.is_file() or not expected or hashlib.sha256(entry.read_bytes()).hexdigest()!=expected:
        raise ValueError('Frozen episode CLI differs from its source manifest')
    env=os.environ.copy()
    env['PYTHONPATH']=os.pathsep.join(filter(None,(str(source),env.get('PYTHONPATH'))))
    os.execve(sys.executable,[sys.executable,str(entry),*sys.argv[1:]],env)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['observe','project','submit','result','cancel','finish'])
    parser.add_argument('--episode',type=Path,required=True)
    parser.add_argument('--code-file',type=Path)
    parser.add_argument('--request-id')
    parser.add_argument('--reason',default='agent finished')
    parser.add_argument('--pixel',type=int,nargs=2,metavar=('ROW','COL'))
    parser.add_argument('--frame',choices=['map','base'],default='map')
    args=parser.parse_args()
    _execute_frozen_cli(args.episode)
    root=args.episode.resolve()/'primitives'
    config=read(args.episode/'run_config.json')
    if not config.get('primitive_agent') or config.get('gt_grasp_enabled'):
        raise ValueError('Requires an existing physical primitive-agent episode with all GT operations off')
    observation=read(root/'observation.json')
    if args.action=='observe':
        result=dict(observation=observation,native_result=read(args.episode/'result.json'),
            controller_wait=read(root/'control_wait.json'))
    elif args.action=='project':
        if args.pixel is None:raise ValueError('--pixel ROW COL required')
        with np.load(root/'observed_head.npz',allow_pickle=False) as sensor:
            step=int(sensor['step'])
            if step!=observation['step']:raise ValueError('Projection snapshot differs from current observation')
            tf=sensor['base_from_camera']
            if args.frame=='map':tf=sensor['map_from_base']@tf
            result=project_observed(sensor['depth'],sensor['intrinsic'],tf,*args.pixel,frame=args.frame,step=step)
    elif args.action=='result':
        identifier=args.request_id or read(root/'request.json').get('request_id')
        if not identifier or not re.fullmatch(r'[A-Za-z0-9_-]{1,100}',identifier):raise ValueError('Invalid request id')
        result=cell_result(args.episode,identifier)
        result['observation']=observation
    else:
        if not observation.get('ready'):raise ValueError('Episode has not published its first observation')
        session=observation['session_id']
        if args.action=='submit':
            if read(args.episode/'result.json').get('status') not in (None,'running','initializing'):
                raise ValueError('Native episode has already ended')
            if args.code_file is None:raise ValueError('--code-file required')
            identifier=args.request_id or uuid.uuid4().hex
            if not re.fullmatch(r'[A-Za-z0-9_-]{1,100}',identifier):raise ValueError('Invalid request id')
            old=read(root/'request.json');oldresult=read(root/'results'/f'{old.get("request_id", "none")}.json')
            code=args.code_file.read_text()
            if config.get('primitive_action_only',True):validate_action(code)
            if old.get('request_id')==identifier:
                if old.get('code')!=code:raise ValueError('Request id reused with different code')
                result=oldresult or dict(status='queued',request_id=identifier)
            else:
                if old and oldresult.get('status') not in ('completed','error','cancelled'):
                    raise ValueError('Previous cell is still running; use result/cancel')
                request=dict(session_id=session,request_id=identifier,code=code,observed_step=observation['step'])
                write_json(root/'requests'/f'{identifier}.json',dict(**request,input=observation))
                write_json(root/'request.json',request)
                result=dict(status='queued',request_id=identifier)
        else:
            write_json(root/(args.action+'.json'),dict(session_id=session,reason=args.reason))
            result=dict(status='requested',action=args.action)
    print(json.dumps(localize(result),ensure_ascii=False))


if __name__=='__main__':main()
