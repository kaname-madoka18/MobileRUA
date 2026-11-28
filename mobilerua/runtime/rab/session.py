"""One public native session, immutable observations, confirmed target intent and timing."""
import base64
import hashlib
import json
from pathlib import Path
import time
from uuid import uuid4
import numpy as np
from mobilerua.transport.rab.files import write_json
from mobilerua.robots.agibot_g1.model import COMMANDS, G1Model
from mobilerua.transport.rab.transport import NativeTransport


def public_api(simulator_source=None):
    import os
    import sys
    try:
        from robotagentbench.interfaces.action_contract import public_observation, ORDER
    except ModuleNotFoundError:
        source = simulator_source or os.environ.get('RAB_SIMULATOR_SRC')
        if source:
            src_dir = str(Path(source).expanduser() / 'src')
            if src_dir not in sys.path:
                sys.path.insert(0, src_dir)
        from robotagentbench.interfaces.action_contract import public_observation, ORDER
    from robotagentbench.interfaces.mobile_base import validate, split_action
    return public_observation, ORDER, validate, split_action


class Session:
    @property
    def fixed_base(self):
        # Mobility is a published owner capability, not a scene-state lookup.
        return self.cfg.get('family')=='cloth'

    def __init__(self, run):
        self.run = Path(run).resolve()
        self.cfg = json.loads((self.run/'deployment.local.json').read_text())
        self.transport = NativeTransport(self.cfg['transport'],endpoint=self.cfg.get('transport_endpoint'),
            timeout=self.cfg.get('transport_timeout_s',900))
        self.path = self.run/'session.json'
        self.model = G1Model(self.run/'robot', self.cfg['robot_calibration'])
        self.validate_obs, self.order, self.validate_base, self.split = public_api(self.cfg.get('simulator_source'))
        if self.path.exists():
            self.state = json.loads(self.path.read_text())
            self.observation = self.validate_obs(json.loads((self.run/'observation.raw.json').read_text()))
        else:
            ready = self.transport.read()
            if self.cfg.get('remote_controller') and ready.get('controller_protocol') != 'mobilerua.rab.primitive.v1':
                raise ValueError('Expected the configured primitive controller endpoint')
            contract = ready['contract']
            if contract['control_hz'] != 20 or contract['action_order'] != self.order:
                raise ValueError('Requires original G1 raw22 / 20 Hz worker')
            self.observation = self.validate_obs(ready['observation'])
            if self.observation['step'] != 0:
                raise ValueError('Only a freshly admitted episode is accepted')
            self.state = dict(episode_id=self.observation['episode_id'], contract=contract,
                held={n:float(np.clip(self.observation['joints'][n], *contract['joint_limits'][n])) for n in COMMANDS},
                previous_base=dict(base_forward_m_s=0., base_yaw_rate_rad_s=0.),
                history=[], finished=False, closed=False, primitive_count=0)
            write_json(self.run/'initial_targets.json',self.state['held'])
            self.record()

    def record(self):
        obs = self.observation
        # Geometry tools and held-target updates can change state while keeping
        # the same immutable observation. Persist those updates without decoding
        # and rewriting its cameras, map and raw packet a second time.
        if (getattr(self,'_recorded_observation',None) is obs
                and getattr(self,'_recorded_step',None)==obs['step']):
            write_json(self.path,self.state)
            return
        image_identity=hashlib.sha256(''.join(obs['images'][c] for c in sorted(obs['images'])).encode()).hexdigest()[:16]
        identity = str(obs['episode_id'])+':'+str(obs['step'])+':'+image_identity
        digest = hashlib.sha256(identity.encode()).hexdigest()[:16]
        folder = self.run/'inputs'/f'{obs["step"]:06d}_{digest}'
        folder.mkdir(parents=True, exist_ok=True)
        images = {}
        for camera, encoded in obs['images'].items():
            path = folder/(camera+'.png')
            raw = base64.b64decode(encoded, validate=True)
            if path.exists() and path.read_bytes() != raw:
                raise ValueError('A frozen camera observation changed')
            path.write_bytes(raw)
            images[camera] = str(path)
        navigation = obs.get('navigation')
        if navigation is not None:
            from mobilerua.perception.mapping.rab.explored_floor import remember_floor
            self.state['map_floor_history'] = remember_floor(
                navigation, self.state.get('map_floor_history'), obs['episode_id'])
            path=folder/'navigation.png'
            path.write_bytes(base64.b64decode(navigation['map_png'], validate=True))
            images['navigation']=str(path)
        self.state.update(observation_id=identity, images=images, observation_directory=str(folder))
        measured=dict(step=obs['step'],time_s=obs['time_s'],joints=obs['joints'])
        history=self.state['history']
        if not history or history[-1]['step'] != obs['step']:
            history.append(measured)
        self.state['history']=history[-3:]
        write_json(self.run/'observation.raw.json', obs)
        write_json(folder/'public.json', {k:v for k,v in obs.items() if k!='images' and k!='navigation'})
        write_json(self.path, self.state)
        self._recorded_observation=obs
        self._recorded_step=obs['step']

    def exchange(self, request):
        if self.state['closed']:
            raise RuntimeError('Native session is closed')
        reply = self.transport.exchange(request)
        if reply.get('op') == 'closed':
            self.state['closed']=True
            write_json(self.run/'native_closed.private.json', reply)
            write_json(self.path, self.state)
            return reply
        if 'observation' not in reply:
            raise RuntimeError('Native host returned no current observation')
        self.observation=self.validate_obs(reply['observation'])
        if self.cfg.get('remote_controller'):
            self.state.update(reply['controller_state'])
        self.state['finished']=bool(reply.get('episode_finished'))
        self.record()
        return reply

    def observe(self):
        return self.exchange(dict(op='observe'))

    def execute(self, rows):
        if self.state['finished']:
            return dict(actions_executed=0,episode_finished=True)
        if not 1 <= len(rows) <= self.state['contract']['max_tool_steps']:
            raise ValueError('Invalid native chunk length')
        previous=dict(self.state['previous_base'])
        for row in rows:
            targets, base=self.split(row)
            if self.fixed_base and any(base.values()):
                raise ValueError('Native fixed-base owner requires zero base velocity; use upper-body controls')
            previous=self.validate_base(base,previous)
            for n,v in targets.items():
                low,high=self.state['contract']['joint_limits'][n]
                if not low<=v<=high:
                    raise ValueError('Target outside native joint limit: '+n)
        from mobilerua.planning.rab.self_collision import SelfCollisionError, rejection
        collision=self.model.self_collision.path(self.observation['joints'],COMMANDS,
            [row[:len(COMMANDS)] for row in rows])
        if collision:
            raise SelfCollisionError(rejection(collision))
        # An explicitly requested recovery/hold remains executable. Inspect
        # its progress at short boundaries while the last measured fault is
        # active; a healthy session keeps the original batching and actions.
        if self.state.get('joint_tracking'):
            total = 0
            for offset in range(0, len(rows), 10):
                reply = self._execute_chunk(rows[offset:offset+10])
                total += reply['actions_executed']
                if self.state['finished']:
                    break
            return dict(reply, actions_executed=total)
        return self._execute_chunk(rows)

    def _execute_chunk(self, rows):
        request=dict(op='execute_actions',request_id=str(uuid4()),episode_id=self.state['episode_id'],
                     expected_step=self.observation['step'],actions=rows)
        start=self.observation['step']
        reply=self.exchange(request)
        executed=reply.get('actions_executed')
        if type(executed) is not int or not 0<=executed<=len(rows):
            raise RuntimeError('Invalid native execution count')
        if self.observation['step'] != start+executed:
            raise RuntimeError('Native step and action acknowledgement differ')
        if executed:
            targets,base=self.split(rows[executed-1])
            self.state.update(held=targets,previous_base=base)
            from mobilerua.runtime.rab.tracking import tracking_feedback, TrackingDeviation
            feedback = tracking_feedback(self.observation, targets, self.state['contract']['joint_limits'])
            # Explicit None also clears an older warning in the remote client's
            # state merge after a successful recovery.
            self.state['joint_tracking'] = feedback
            self.record()
            if feedback and not self.state['finished']:
                raise TrackingDeviation(feedback)
        return reply

    def velocities(self):
        history=self.state['history']
        if len(history)<2:
            raise ValueError('Joint velocity unavailable; obtain two confirmed control frames')
        a,b=history[-2:]
        dt=(b['step']-a['step'])/20.
        if dt<=0:
            raise ValueError('No confirmed simulation-time interval')
        return {n:(b['joints'][n]-a['joints'][n])/dt for n in COMMANDS}
