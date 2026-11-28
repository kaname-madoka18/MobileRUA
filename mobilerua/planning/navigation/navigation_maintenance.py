"""Explicit local, data-only navigation diagnostics; exceptions never end a rollout."""
import json
import math
from pathlib import Path
import numpy as np
from mobilerua.transport.b1k.files import write_json


def poll(policy,observation):
    if not policy.config.get('navigation_maintenance_enabled',policy.config.get('human_in_loop',False)):return
    root=Path(policy.directory);path=root/'navigation_maintenance_request.json'
    try:
        if not path.exists():return
        request=json.loads(path.read_text());identifier=request['request_id']
        if identifier==getattr(policy,'_navigation_maintenance_seen',None):return
        policy._navigation_maintenance_seen=identifier
        if request.get('session_id')!=policy.config['human_session_id']:raise ValueError('Session mismatch')
        kind=request['kind']
        if kind=='snapshot':
            state=policy.nav.curobo_client.call('diagnostic_snapshot')
            np.savez_compressed(root/'navigation_diagnostic.npz',
                occupied_keys=state['occupied_keys'],proprio=observation['proprio'],pose=policy.nav.pose,
                **({k:observation[k] for k in ('head_rgb','head_depth','head_intrinsic')}
                   if request.get('include_rgbd',False) else {}))
            result={k:v for k,v in state.items() if k!='occupied_keys'}
        elif kind=='set_mpc_frequency':
            hz=float(request['update_hz'])
            if not math.isfinite(hz) or not .5<=hz<=6.:raise ValueError('MPC frequency must be in [0.5,6] Hz')
            result=policy.nav.curobo_client.call('set_mpc_frequency',update_hz=hz)
            policy.config['curobo_mpc_update_hz']=hz
        else:raise ValueError('Unsupported maintenance request')
        write_json(root/'navigation_maintenance_result.json',dict(request_id=identifier,status='completed',result=result))
    except Exception as error:
        try:
            write_json(root/'navigation_maintenance_result.json',dict(
                request_id=locals().get('identifier'),status='error',error=f'{type(error).__name__}: {error}'))
        except OSError:pass
