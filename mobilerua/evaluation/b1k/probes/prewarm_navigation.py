"""Compile navigation topologies before physics starts, using the task cache."""
from mobilerua.config.b1k.paths import ROOT
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
import traceback
import numpy as np

sys.path.insert(0,str(ROOT))
from mobilerua.planning.b1k.curobo_client import CuRoboClient


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--config',type=Path,required=True)
    ap.add_argument('--gpu',type=int,required=True);ap.add_argument('--output',type=Path,required=True)
    a=ap.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    cfg=json.loads(a.config.read_text());cfg.pop('curobo_service',None)
    cfg.update(self_mask_gpu_physical_index=a.gpu,curobo_startup_timeout_seconds=300.,curobo_request_timeout_seconds=180.)
    urdf=ROOT/'mobilerua/robots/r1_pro/assets/profile/assets/models/r1pro/urdf/r1pro_8dof_hf250.urdf'
    report=dict(passed=False,scope='Synthetic empty-world topology warmup before the scene; no simulator actions or task score',
        simulator_actions=0,cache_dir=cfg['curobo_cache_dir'],profiles=[],source_sha256={
            str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in
            [*(ROOT / 'mobilerua').rglob('curobo_*.py'),Path(__file__)]})
    client=None;started=time.perf_counter()
    try:
        client=CuRoboClient(cfg,a.output/'worker',urdf)
        q=np.zeros(65);q[26:28]=q[53:55]=.05
        for arms in [(),('left',),('right',),('left','right')]:
            proxy=[dict(arm=arm,center=[0.,0.,0.],radius=.001,source='synthetic_topology_warmup_only') for arm in arms]
            client.call('update_world',occupied_keys=np.empty((0,3),np.int64),
                map_revision=('startup-warmup',arms),pose=[0.,0.,0.],held_objects=proxy)
            reply=client.call('body_plan',proprio=q.tolist(),pose=[0.,0.,0.],
                goal_pose=[.1,0.,.02],max_candidates=1,max_attempts=1)
            assert reply['status']=='planned',reply
            entry=dict(held_arms=list(arms),status=reply['status'],seconds=reply['compute_seconds'],
                model_prepare_seconds=reply.get('model_prepare_seconds'),attempts=reply.get('attempts'))
            report['profiles'].append(entry);print(json.dumps(entry),flush=True)
        report['passed']=True
    except BaseException as error:
        report.update(error=repr(error),traceback=traceback.format_exc());traceback.print_exc()
    finally:
        if client is not None:client.close()
        report['total_seconds']=time.perf_counter()-started
        log=a.output/'worker/worker.log'
        if log.exists():report['native_kernel_loads']=[line for line in log.read_text(errors='replace').splitlines()
            if 'Module _lm_solve_tiled_' in line]
        (a.output/'validation.json').write_text(json.dumps(report,indent=2)+'\n')
    return 0 if report['passed'] else 1


if __name__=='__main__':raise SystemExit(main())
