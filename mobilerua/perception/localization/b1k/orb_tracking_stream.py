"""Latest-only RGB-D feed, independent of the controller's request/reply pipe.

Only public sensor observations and measured body velocities cross this mailbox.
Mailbox publication never waits for tracking or dense fusion. Standalone
rollouts may separately pause the simulator at the controller reply boundary.
"""
from collections import deque
from pathlib import Path
import math
import os
import pickle
import tempfile
import threading
import time

import numpy as np
from mobilerua.robots.r1_pro.base_frame import pose_matrix, observed_base_attitude, planar_pose


def integrate(pose, samples):
    pose = np.asarray(pose, float).copy()
    for _, velocity in samples:
        x, y, w = velocity
        a = pose[2]
        c, s = math.cos(a), math.sin(a)
        pose[:2] += np.array([c*x-s*y, s*x+c*y]) / 30.
        pose[2] = math.atan2(math.sin(a+w/30.), math.cos(a+w/30.))
    return pose


def transform(pose, observation=None):
    return pose_matrix(pose,observed_base_attitude(observation))


class TrackingPublisher:
    """One writer, one pending frame, one atomic file in the task's temporary root."""
    def __init__(self, *, root=None):
        if root is None:root=os.environ.get('TMPDIR') or tempfile.gettempdir()
        self.directory = tempfile.TemporaryDirectory(prefix='b1k-orb-feed-', dir=root)
        self.path = Path(self.directory.name) / 'latest.pkl'
        self.motion = deque(maxlen=1800)
        self.torso_motion = deque(maxlen=1800)
        self.condition = threading.Condition()
        self.pending = None
        self.stopped = False
        self.stats = dict(offered=0, written=0, replaced=0, errors=0)
        self.thread = threading.Thread(target=self._run, name='orb-rgbd-publisher', daemon=True)
        self.thread.start()

    def offer(self, observation, step):
        self.motion.append((int(step), tuple(float(v) for v in observation['proprio'][:3])))
        q = np.asarray(observation['proprio'])
        self.torso_motion.append((int(step), q[57:61].tolist(), q[61:65].tolist()))
        if 'head_depth' not in observation or 'head_intrinsic' not in observation:
            return
        packet = dict(step=int(step), obs={key: observation[key] for key in
            ('head_rgb','head_depth','head_intrinsic','proprio')},
            motion_samples=list(self.motion), torso_samples=list(self.torso_motion),
            published=time.monotonic())
        if 'base_virtual_joint_positions' in observation:
            packet['obs']['base_virtual_joint_positions']=np.asarray(observation['base_virtual_joint_positions'],float).copy()
        if 'gripper_holding' in observation:
            packet['obs']['gripper_holding']=np.asarray(observation['gripper_holding'],bool).copy()
        with self.condition:
            if self.stopped:
                return
            self.stats['offered'] += 1
            self.stats['replaced'] += self.pending is not None
            self.pending = packet
            self.condition.notify()

    def _run(self):
        while True:
            with self.condition:
                self.condition.wait_for(lambda: self.stopped or self.pending is not None)
                if self.stopped:
                    return
                packet, self.pending = self.pending, None
            try:
                pending = self.path.with_suffix('.pending')
                with pending.open('wb') as stream:
                    pickle.dump(packet, stream, protocol=5)
                pending.replace(self.path)
                self.stats['written'] += 1
            except Exception as error:
                self.stats['errors'] += 1
                self.stats['last_error'] = f'{type(error).__name__}: {error}'

    def close(self):
        with self.condition:
            self.stopped = True
            self.pending = None
            self.condition.notify()
        self.thread.join(timeout=2.)
        if not self.thread.is_alive():
            self.directory.cleanup()

    def navigation_allowed(self, step):
        try:
            with self.path.with_name('tracking_status.pkl').open('rb') as source:
                status = pickle.load(source)
            return bool(status['allowed'] and 0 <= step-status['step'] <= 15)
        except (OSError, EOFError, KeyError, pickle.UnpicklingError):
            return False


class ORBTrackingStream:
    """One native/EGL owner thread; dense results are sampled at 2 Hz.

    Tracking keeps running while the policy thread reprojects/fuses old voxels.
    Results use latest-only slots; map changes and cumulative pose corrections
    are retained in the next dense result even if an intermediate slot is lost.
    """
    def __init__(self, path, odometry, kinematics, result_filter, *, period_steps=15,
                 tracking_period_steps=3, on_close=None, record_images=False, torso_gate=None):
        self.path, self.odometry = Path(path), odometry
        self.kinematics, self.result_filter = kinematics, result_filter
        self.period_steps, self.tracking_period_steps = period_steps, tracking_period_steps
        self.on_close, self.record_images = on_close, record_images
        self.torso_gate = torso_gate
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.latest = self.completed = None
        self.tracking_results = deque(maxlen=64)
        self.dense_results = deque(maxlen=8)
        self.pending_corrections = deque()
        self.thread = None
        self.stats = dict(tracked=0, dense=0, replaced_dense=0, errors=0, velocity_gaps=0,
                          torso_paused=0)

    @property
    def busy(self):
        return self.thread is not None and not self.stop.is_set()

    def start(self):
        if self.thread is None:
            self.thread = threading.Thread(target=self._run, name='orb-rgbd-tracking', daemon=True)
            self.thread.start()

    def take(self, step=None, *, mapping_allowed=True):
        """Deliver and acknowledge deltas through the selected dense frame.

        The recipient must retain these deltas even if it later replaces the
        RGB-D capture. Future-frame corrections never leak into an older take.
        """
        with self.lock:
            candidates = [item for item in self.tracking_results if step is None or item['step'] <= step]
            latest = candidates[-1] if candidates else None
            captures = [item for item in self.dense_results if mapping_allowed
                        and (step is None or item['capture']['capture_step'] <= step)]
            completed = captures[-1] if captures else None
            if completed is not None:
                through = completed['capture']['capture_step']
                updates = {}
                epoch_updates = {}
                pending_changed = pending_reset = False
                while self.pending_corrections and self.pending_corrections[0][0] <= through:
                    pending = self.pending_corrections.popleft()
                    _, epoch, batch, changed, reset, registered = pending[:6]
                    context = pending[6] if len(pending) > 6 else {}
                    context_key = (epoch, context.get('map_id'), context.get('anchor_reference_capture_step'))
                    if registered:
                        epoch_updates.setdefault(context_key, {}).update((item['capture_step'], item) for item in batch)
                    if epoch == completed['result']['metadata'].get('map_epoch'):
                        if registered:
                            updates.update((item['capture_step'], item) for item in batch)
                        pending_changed |= changed
                        pending_reset |= reset
                # Copy metadata: queued/native result objects remain immutable.
                completed = dict(completed, result=dict(completed['result']),
                    correction_batches=[dict(map_epoch=context[0], map_registered=True,
                        **({} if context[1:] == (None,None) else dict(map_id=context[1],
                            anchor_reference_capture_step=context[2])),
                        capture_pose_updates=list(batch.values()))
                        for context, batch in epoch_updates.items() if batch])
                completed['result']['metadata'] = dict(completed['result']['metadata'],
                    capture_pose_updates=list(updates.values()), capture_pose_updates_count=len(updates),
                    map_changed=bool(completed['result']['metadata'].get('map_changed') or pending_changed),
                    map_reset=bool(completed['result']['metadata'].get('map_reset') or pending_reset))
                self.dense_results = deque((item for item in self.dense_results
                    if item['capture']['capture_step'] > through), maxlen=8)
        return latest, completed

    def _publish_status(self, step, allowed):
        pending = self.path.with_name('tracking_status.pending')
        with pending.open('wb') as output:
            pickle.dump(dict(step=step,allowed=bool(allowed)),output,protocol=5)
        pending.replace(self.path.with_name('tracking_status.pkl'))

    def _run(self):
        last_step = last_dense = None
        last_signature = None
        pose = np.zeros(3)
        pending_change = False
        last_native_metadata = {}
        velocity_anchor_valid = False
        delivered_epoch = None
        try:
            while not self.stop.is_set():
                try:
                    stat = self.path.stat()
                    signature = (stat.st_ino, stat.st_mtime_ns)
                    if signature == last_signature:
                        self.stop.wait(.004)
                        continue
                    with self.path.open('rb') as source:
                        packet = pickle.load(source)
                    last_signature = signature
                    step = int(packet['step'])
                    if last_step is not None and step-last_step < self.tracking_period_steps:
                        self.stop.wait(.004)
                        continue
                    history = [] if last_step is None else [(s,v) for s,v in packet['motion_samples'] if s>last_step]
                    gap = last_step is not None and [s for s,_ in history] != list(range(last_step+1,step+1))
                    if gap:
                        self.stats['velocity_gaps'] += 1
                        velocity_anchor_valid = False
                        # An incomplete velocity interval cannot establish a new
                        # world anchor. Stop until the next complete interval.
                        with self.lock:
                            self.latest = dict(step=step, error='tracking_velocity_history_gap')
                            self.tracking_results.append(self.latest)
                        self._publish_status(step,False)
                        last_step = step
                        continue
                    pose = integrate(pose, history)
                    observation = packet['obs']
                    fk = self.kinematics.camera_fk('head', np.asarray(observation['proprio'])[57:61])
                    gate = self.torso_gate
                    if gate is not None:
                        for s, joints, velocities in packet.get('torso_samples', []):
                            if gate.last_step is None or s > gate.last_step:
                                gate.sample(joints, velocities, s)
                        if gate.last_step is None or step > gate.last_step:
                            gate.update(observation['proprio'], step)
                    if gate is not None and not gate.report['allowed']:
                        # FK and current depth remain available for a grasp;
                        # neither a native TrackRGBD call nor dense fusion runs.
                        # Continue integrating every measured base interval.
                        capture = dict(capture_step=step, obs=observation, base_from_camera=fk,
                            mapping_capture=False, payload_capture=True,
                            prediction_map_from_base=transform(pose,observation), submitted=packet['published'])
                        prepared = self.result_filter(capture, dict(depth=observation['head_depth'],
                            intrinsic=observation['head_intrinsic']))
                        metadata = dict(last_native_metadata, mapping_paused=True,
                            mapping_capture=False, pose_source='public_velocity_while_torso_away',
                            selection='velocity_prediction_without_visual_fix',visual_fix_current=False,
                            torso_slam_gate=dict(gate.report), capture_pose_updates=[],
                            map_changed=False, map_reset=False,
                            localization_ok=velocity_anchor_valid)
                        with self.lock:
                            self.latest = dict(step=step, map_from_base=transform(pose,observation),
                                metadata=metadata, obs={k:observation[k] for k in ('base_virtual_joint_positions',) if k in observation},self_visibility=prepared.get('self_visibility'),
                                finished=time.monotonic())
                            self.tracking_results.append(self.latest)
                        self._publish_status(step, metadata.get('localization_ok', False))
                        last_step = step
                        self.stats['torso_paused'] += 1
                        continue
                    dense = last_dense is None or step-last_dense >= self.period_steps
                    started = time.monotonic()
                    capture = dict(capture_step=step, obs=observation, base_from_camera=fk,
                        mapping_capture=dense,
                        prediction_map_from_base=transform(pose,observation), submitted=packet['published'])
                    prepared = dict(depth=observation['head_depth'], intrinsic=observation['head_intrinsic'])
                    prepared = self.result_filter(capture, prepared)
                    visibility = prepared.get('self_visibility')
                    result = self.odometry.update(None, step, fk, transform(pose,observation),
                        gt_observation=observation,
                        gt_pixel_mask=None if visibility is None else visibility['mask'], mapping_capture=dense)
                    result['self_visibility'] = visibility
                    metadata = result['metadata']
                    velocity_anchor_valid = bool(metadata.get('localization_ok',False))
                    last_native_metadata = dict(metadata, mapping_paused=False,
                        **({} if gate is None else dict(torso_slam_gate=dict(gate.report))))
                    t = np.asarray(result['map_from_base'])
                    pose = planar_pose(t,observation)
                    pending_change |= bool(metadata.get('map_changed') or metadata.get('map_reset'))
                    # A map transition forces a dense snapshot, so a new epoch
                    # is observable without waiting for the next fusion tick.
                    actual_dense = bool(metadata.get('mapping_capture', dense))
                    latest = dict(step=step, map_from_base=transform(pose,observation), metadata={key:value for key,value in
                        metadata.items() if key != 'capture_pose_updates'},obs={k:observation[k] for k in ('base_virtual_joint_positions',) if k in observation}, finished=time.monotonic())
                    with self.lock:
                        epoch = metadata.get('map_epoch', 0)
                        if delivered_epoch is not None and epoch != delivered_epoch:
                            self.tracking_results.clear()
                            self.dense_results.clear()
                            self.pending_corrections.clear()
                        delivered_epoch = epoch
                        self.latest = latest
                        self.tracking_results.append(latest)
                        if actual_dense:
                            self.pending_corrections.append((step, metadata.get('map_epoch'),
                                metadata.get('capture_pose_updates', []),
                                bool(metadata.get('map_changed')), bool(metadata.get('map_reset')),
                                bool(metadata.get('map_registered', False)),
                                {key:metadata.get(key) for key in ('map_id','anchor_reference_capture_step')}))
                            metadata['map_changed'] |= pending_change
                            pending_change = False
                            if self.record_images:
                                from PIL import Image
                                folder = self.odometry.output_dir.parent/'observations'
                                folder.mkdir(exist_ok=True)
                                Image.fromarray(observation['head_rgb']).save(folder/f'capture_{step:06d}_head.jpg',quality=95)
                            self.stats['replaced_dense'] += len(self.dense_results)==self.dense_results.maxlen
                            self.dense_results.append(dict(capture=capture, result=result, started=started, finished=time.monotonic()))
                            last_dense = step
                            self.stats['dense'] += 1
                    last_step = step
                    self._publish_status(step,metadata.get('localization_ok',False))
                    self.stats['tracked'] += 1
                except FileNotFoundError:
                    self.stop.wait(.01)
                except Exception as error:
                    self.stats['errors'] += 1
                    velocity_anchor_valid = False
                    with self.lock:
                        self.latest = dict(step=locals().get('step',0), error=f'{type(error).__name__}: {error}')
                        self.tracking_results.append(self.latest)
                    try:
                        self._publish_status(locals().get('step',0),False)
                    except OSError:
                        pass
                    # Never retry a partly consumed native frame/timestamp.
                    last_step = locals().get('step', last_step)
                    self.stop.wait(.02)
        finally:
            try:
                self.odometry.close()
            finally:
                if self.on_close is not None:
                    self.on_close()

    def close(self):
        self.stop.set()
        if self.thread is None:
            self.odometry.close()
            if self.on_close is not None:
                self.on_close()
        else:
            self.thread.join(timeout=.2)
