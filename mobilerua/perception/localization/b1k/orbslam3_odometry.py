"""Metric ORB-SLAM3 RGB-D camera tracking with public articulated-camera FK."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tempfile
import time

import numpy as np

from mobilerua.perception.localization.b1k.gt_depth import array_sha256, validate_gt_geometry
from mobilerua.perception.localization.orbslam3_native import NativeORB, write_settings


POSE_TRANSLATION_LIMIT_M = 0.10
POSE_YAW_LIMIT_RAD = np.deg2rad(5.)
POSE_DISAGREEMENTS_BEFORE_RESET = 12


def rigid(value):
    transform = np.asarray(value, float)
    if (transform.shape != (4, 4) or not np.isfinite(transform).all()
            or not np.allclose(transform[3], [0, 0, 0, 1], atol=1e-5)
            or not np.allclose(transform[:3, :3].T @ transform[:3, :3], np.eye(3), atol=1e-4)
            or not np.isclose(np.linalg.det(transform[:3, :3]), 1., atol=1e-4)):
        raise ValueError('A finite rigid 4x4 transform is required')
    return transform.copy()


def planar(value, base_attitude=(0.,0.,0.)):
    """Constrain visual x/y/yaw while retaining the observed passive base axes."""
    from mobilerua.robots.r1_pro.base_frame import pose_matrix
    value=rigid(value)
    rotation=pose_matrix([0.,0.,0.],base_attitude)[:3,:3].T@value[:3,:3]
    yaw=np.arctan2(rotation[1,0],rotation[0,0])
    return pose_matrix([value[0,3],value[1,3],yaw],base_attitude)


def tum_cameras(rows):
    """Vectorized official TUM decoding; validate quaternions once per batch."""
    rows = np.asarray(rows, float)
    if rows.ndim != 2 or rows.shape[1] != 8 or not np.isfinite(rows).all():
        raise ValueError('Trajectory rows must contain eight finite values')
    q = rows[:, 4:]
    norm = np.linalg.norm(q, axis=1)
    if np.any(np.abs(norm - 1.) > 1e-3):
        raise ValueError('Trajectory quaternion must be normalized')
    x, y, z, w = (q / norm[:, None]).T
    result = np.broadcast_to(np.eye(4), (len(rows), 4, 4)).copy()
    result[:, :3, :3] = np.stack([
        1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w),
        2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w),
        2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)], axis=1).reshape(-1,3,3)
    result[:, :3, 3] = rows[:, 1:4]
    return result


def tum_camera(row):
    return tum_cameras(np.asarray(row, float).reshape(1, 8))[0]


class ORBRGBDOdometry:
    def __init__(self, config, output_dir, *, native_factory=None):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.config = dict(config)
        self.record_rgbd_archives=bool(config.get('record_rgbd_archives',not config.get('human_in_loop',False)))
        self.native_factory = native_factory or NativeORB
        self.native = None
        self._runtime_directory = None
        self.intrinsic = self.shape = None
        self.anchor = None
        self.map_id = None
        self.map_generation = None
        self.map_from_base = np.eye(4)
        self.last_step = None
        self.map_epoch = 0
        self._captures = {}
        self._first_capture_step = None
        self._first_camera_initial_map_pose = None
        self._last_change_index = None
        self._pose_snapshot_revision = 0
        self._closed = False
        self._map_contexts = {}
        self._retired_contexts = []
        self._map_registered = True
        self._fast_anchor = None
        self._snapshot_pending = True
        self._trajectory_origin_keyframe_id = None
        self._pose_disagreements = 0
        self._native_reset_pending = False

    def _retire_local_frame(self):
        self.anchor = self._fast_anchor = None
        self._first_capture_step = self._first_camera_initial_map_pose = None
        self._captures = {}
        self._map_registered = False
        self._map_contexts.clear()
        self._retired_contexts.clear()
        self._snapshot_pending = True
        self._trajectory_origin_keyframe_id = None
        self._pose_disagreements = 0
        self._native_reset_pending = False
        self.map_epoch += 1

    def _switch_map(self, current_id, native_reset, generation=None):
        """Every native reset/map switch starts an isolated local coordinate frame.

        A map ID may be reused by ResetActiveMap. A later return to a known
        Atlas map is also a new local frame here: no old geometry is stitched
        using a velocity prediction or a remembered adapter anchor.
        """
        changed = self.map_id is not None and current_id != self.map_id
        generation_changed = (generation is not None and self.map_generation is not None
                              and generation != self.map_generation)
        reset = changed or generation_changed or (self._first_capture_step is not None and native_reset)
        if not reset:
            return False, False
        self._retire_local_frame()
        return True, False

    def _pose_disagrees(self, visual, prediction, diagnostic):
        # Only compare within an established local frame. After an epoch change
        # the prediction still belongs to the previous map.
        if self._fast_anchor is None:
            return False
        translation = float(np.linalg.norm(visual[:2, 3] - prediction[:2, 3]))
        # Both poses have the same measured roll and pitch, which cancel here.
        rotation = prediction[:3, :3].T @ visual[:3, :3]
        yaw = abs(float(np.arctan2(rotation[1, 0], rotation[0, 0])))
        diagnostic.update(translation_disagreement_m=translation, yaw_disagreement_rad=yaw)
        if translation < POSE_TRANSLATION_LIMIT_M and yaw < POSE_YAW_LIMIT_RAD:
            return False
        diagnostic['status'] = 'pose_disagreement'
        return True

    def _pose_snapshot(self, step, expected_map_id, prediction):
        """Return only poses supported by this epoch and one official snapshot.

        Export normalizes by the current map's first keyframe, unlike TrackRGBD.
        Our first tracked capture can differ from that first keyframe. Its unique
        timestamp registers the fixed map-from-export-world transform once.
        No raw TrackRGBD pose participates in this conversion.
        """
        diagnostic = dict(status='unavailable', snapshot_step=step,
            pose_convention='fixed map_from_trajectory_world @ official first_keyframe_camera_from_camera',
            live_export_each_tracked_capture=False)
        began = time.monotonic()
        try:
            rows = np.asarray(self.native.trajectory(), float)
            if rows.size == 0:
                diagnostic['status'] = 'empty_trajectory'
                return None, [], diagnostic
            if rows.ndim != 2 or rows.shape[1] != 8 or not np.isfinite(rows).all():
                raise ValueError('Trajectory must be a finite Nx8 array')
            generation = getattr(self.native, 'trajectory_map_generation', None)
            if generation is not None and generation != self.map_generation:
                diagnostic['status'] = 'snapshot_generation_mismatch'
                return None, [], diagnostic
            snapshot_map = getattr(self.native, 'trajectory_map_id', None)
            if snapshot_map is not None and snapshot_map != expected_map_id:
                diagnostic.update(status='snapshot_map_mismatch', snapshot_map_id=snapshot_map,
                                  expected_map_id=expected_map_id)
                return None, [], diagnostic
            origin = getattr(self.native, 'trajectory_origin_keyframe_id', None)
            previous_origin = self._trajectory_origin_keyframe_id
            diagnostic.update(origin_keyframe_id=origin, snapshot_map_id=snapshot_map)
            if origin is not None and previous_origin is not None and origin != previous_origin:
                # An Atlas merge can retain map_id/generation while changing
                # SaveTrajectoryTUM's first keyframe, hence its export frame.
                # Retire the old frame instead of mixing partially corrected
                # sealed submaps with captures in a newly normalized origin.
                capture = self._captures[step]
                self._retire_local_frame()
                self._captures[step] = capture
                self._first_capture_step = step
                from mobilerua.robots.r1_pro.base_frame import pose_matrix
                self._first_camera_initial_map_pose = (pose_matrix([0., 0., 0.],
                    capture['base_attitude']) @ capture['base_from_camera'])
                diagnostic.update(coordinate_frame_reset=True,
                                  previous_origin_keyframe_id=previous_origin)
            self._trajectory_origin_keyframe_id = origin
            placeholders = getattr(self.native, 'trajectory_placeholders', None)
            if placeholders is not None:
                placeholders = np.asarray(placeholders)
                if placeholders.dtype != np.bool_ or placeholders.shape != (len(rows),):
                    raise ValueError('Aligned native placeholder provenance is required')
                diagnostic['native_pose_placeholders_ignored'] = int(placeholders.sum())
                rows = rows[~placeholders]
            poses = {}
            ignored = 0
            for row in rows:
                capture_step = int(round(float(row[0]) * 30.)) + 1
                capture = self._captures.get(capture_step)
                if capture is None or abs(float(row[0]) - capture['timestamp']) > 1e-6:
                    ignored += 1
                    continue
                if capture_step in poses:
                    diagnostic.update(status='ambiguous_timestamp', capture_step=capture_step)
                    return None, [], diagnostic
                poses[capture_step] = row
            missing = sorted(set(self._captures) - set(poses))
            diagnostic.update(rows=len(rows), matched_captures=len(poses), ignored_rows=ignored,
                missing_capture_steps=missing[:64], missing_capture_count=len(missing),
                missing_capture_steps_truncated=len(missing) > 64)
            if step not in poses:
                diagnostic['status'] = 'current_capture_missing'
                return None, [], diagnostic
            decoded = tum_cameras(np.stack(list(poses.values())))
            poses = dict(zip(poses, decoded))
            first = poses.get(self._first_capture_step)
            if self.anchor is None and first is None:
                diagnostic['status'] = 'first_camera_origin_ambiguous'
                return None, [], diagnostic
            anchor = (self.anchor if self.anchor is not None else
                      self._first_camera_initial_map_pose @ np.linalg.inv(first))
            updates = []
            steps = sorted(poses)
            cameras = np.stack([poses[key] for key in steps])
            inverse_fk = np.stack([self._captures[key]['camera_from_base'] for key in steps])
            raw_bases = anchor @ cameras @ inverse_fk
            bases=np.stack([planar(raw_bases[i],self._captures[key].get('base_attitude',(0.,0.,0.)))
                            for i,key in enumerate(steps)])
            candidate = bases[steps.index(step)]
            if self._pose_disagrees(candidate, prediction, diagnostic):
                return None, [], diagnostic
            missing_pose = np.full((4,4), np.nan)
            previous = np.stack([self._captures[key].get('pose', missing_pose)
                                 for key in steps])
            changed_rows = np.flatnonzero(~np.all(np.isfinite(previous) &
                (np.abs(previous-bases) <= 1e-9), axis=(1,2)))
            for index in changed_rows:
                capture_step, base = steps[index], bases[index]
                fk = self._captures[capture_step]['base_from_camera']
                updates.append(dict(capture_step=capture_step, map_from_base=base.tolist(),
                                    map_from_camera=(base @ fk).tolist()))
                self._captures[capture_step]['pose'] = base
            self.anchor = anchor
            self._pose_snapshot_revision += 1
            diagnostic.update(status='ok', revision=self._pose_snapshot_revision,
                              first_capture_step=self._first_capture_step,
                              current_official_camera_pose=poses[step].tolist())
            return self._captures[step]['pose'].copy(), updates, diagnostic
        except Exception as error:
            diagnostic.update(status='trajectory_error', error=f'{type(error).__name__}: {error}')
            return None, [], diagnostic
        finally:
            diagnostic['snapshot_seconds'] = time.monotonic() - began

    def update(self, image_path, step, base_from_camera, proprio_prediction_map_from_base,
               *, gt_observation, gt_pixel_mask=None, mapping_capture=True):
        if self._closed:
            raise RuntimeError('ORB odometry is closed')
        step = int(step)
        if self.last_step is not None and step <= self.last_step:
            raise ValueError('ORB captures must have strictly increasing steps')
        depth, intrinsic, confidence = validate_gt_geometry(gt_observation)
        camera_fk = rigid(base_from_camera)
        from mobilerua.robots.r1_pro.base_frame import observed_base_attitude
        base_attitude=observed_base_attitude(gt_observation)
        prediction = planar(proprio_prediction_map_from_base,base_attitude)
        rgb = np.asarray(gt_observation['head_rgb'])
        if rgb.dtype != np.uint8 or rgb.shape != (*depth.shape, 3):
            raise ValueError('ORB requires the original uint8 RGB sensor frame')
        mask = np.zeros(depth.shape, bool) if gt_pixel_mask is None else np.asarray(gt_pixel_mask, bool)
        if mask.shape != depth.shape:
            raise ValueError('ORB self mask must match the RGB-D capture')
        native_depth = np.where((confidence > 0) & ~mask, depth, 0).astype(np.float32)
        native_rgb = rgb.copy()
        native_rgb[mask] = 255
        archive=None
        if self.record_rgbd_archives and mapping_capture:
            folder = self.output_dir.parent / 'gt_depth'
            folder.mkdir(exist_ok=True)
            archive = folder / f'capture_{step:06d}.npz'
            if archive.exists():
                raise ValueError('GT capture archive already exists')
            pending = archive.with_suffix('.pending.npz')
            np.savez_compressed(pending, head_rgb=rgb, head_depth=depth, head_intrinsic=intrinsic,
                head_confidence=confidence, proprio=gt_observation['proprio'], base_from_camera=camera_fk,
                self_mask=mask, capture_step=step)
            pending.replace(archive)
        if self.native is None:
            self.intrinsic, self.shape = intrinsic.copy(), depth.shape
            settings = write_settings(self.output_dir / 'settings.yaml', intrinsic,
                depth.shape[1], depth.shape[0], fps=self.config.get('orbslam3_tracking_hz',self.config.get('localization_update_hz', 2.)))
            # Native TUM files live beside these settings. Keep all of them in
            # the caller's task TMPDIR, or inside its output directory when no
            # TMPDIR is configured. An invalid task path must fail explicitly.
            directory = tempfile.TemporaryDirectory(prefix='b1k-orbslam3-',
                dir=os.environ.get('TMPDIR') or self.output_dir)
            try:
                runtime_settings = Path(directory.name) / 'settings.yaml'
                runtime_settings.write_bytes(settings.read_bytes())
                self._runtime_directory = directory
                self.native = self.native_factory(self.config['orbslam3_executable'],
                    self.config['orbslam3_vocabulary'], runtime_settings, self.output_dir / 'native.log')
            except BaseException:
                directory.cleanup()
                self._runtime_directory = None
                raise
        elif depth.shape != self.shape or not np.allclose(intrinsic, self.intrinsic, atol=1e-7, rtol=0):
            raise ValueError('ORB sensor calibration changed during a persistent session')
        began = time.monotonic()
        timestamp = max(0, step - 1) / 30.
        try:
            reply = self.native.track(native_rgb, native_depth, timestamp)
        except Exception:
            # A transport/native error can consume a frame without delivering
            # its tracking transition. Re-establish the live/export alignment
            # from a same-timestamp official snapshot before mapping resumes.
            self._snapshot_pending = True
            if not self._native_reset_pending:
                self._pose_disagreements = 0
            raise
        self.last_step = step
        state = int(reply['tracking_state'])
        valid = bool(reply.get('tracking_ok')) and state == 2 and reply.get('T_camera_from_slam') is not None
        if not valid:
            # Relocalization can succeed in the same map without a change-index
            # edge. The pre-loss fast anchor must not authorize new geometry.
            self._snapshot_pending = True
        current_id = reply.get('map_id')
        generation = reply.get('map_generation')
        reset, restored = self._switch_map(current_id, bool(reply.get('map_reset')), generation)
        self.map_generation = generation
        mapping_capture = bool(mapping_capture or reset or self._first_capture_step is None)
        change_index = reply.get('map_change_index')
        index_changed = (change_index is not None and self._last_change_index is not None
                         and change_index != self._last_change_index)
        changed = bool(reply.get('map_changed')) or reset or index_changed
        self._snapshot_pending |= changed
        mapping_capture = bool(mapping_capture or (valid and self._snapshot_pending))
        chosen = np.eye(4) if reset else prediction
        slam_camera = None
        updates = []
        trajectory_diagnostic = dict(status='tracking_unavailable', snapshot_seconds=0.)
        fusion_allowed = False
        if self._native_reset_pending:
            # The old map remains quarantined until TrackRGBD reports its edge.
            trajectory_diagnostic['status'] = 'waiting_for_requested_map_reset'
        elif valid:
            slam_camera = np.linalg.inv(rigid(reply['T_camera_from_slam']))
            if self._first_capture_step is None:
                # Retain the first observation's prediction even if export is
                # temporarily incomplete; a later snapshot must not reanchor it
                # using a later robot position. It need not be the first KF.
                from mobilerua.robots.r1_pro.base_frame import pose_matrix
                self._first_camera_initial_map_pose = ((pose_matrix([0.,0.,0.],base_attitude) if self.map_epoch else prediction) @ camera_fk)
                self._first_capture_step = step
            if mapping_capture:
                self._captures[step] = dict(timestamp=timestamp, base_attitude=base_attitude.copy(),base_from_camera=camera_fk.copy(),
                                            camera_from_base=np.linalg.inv(camera_fk))
            if self._snapshot_pending or self._fast_anchor is None:
                snapshot_pose, updates, trajectory_diagnostic = self._pose_snapshot(step, current_id, prediction)
                if trajectory_diagnostic.get('coordinate_frame_reset'):
                    reset = changed = True
                    from mobilerua.robots.r1_pro.base_frame import pose_matrix
                    chosen = pose_matrix([0., 0., 0.], base_attitude)
                if snapshot_pose is not None:
                    chosen = snapshot_pose
                    self._snapshot_pending = False
                    # Official export and TrackRGBD use different origins.
                    # Align the fast stream at the exact same timestamp, then
                    # refresh it only after official optimization/map changes.
                    self._fast_anchor = chosen @ camera_fk @ np.linalg.inv(slam_camera)
                    # This establishes this epoch's local frame from an actual
                    # official visual pose and same-frame public FK. It makes
                    # no claim of registration to any preceding local frame.
                    self._map_registered = True
                    fusion_allowed = self._map_registered
            elif self._fast_anchor is not None:
                candidate = planar(self._fast_anchor @ slam_camera @ np.linalg.inv(camera_fk),base_attitude)
                trajectory_diagnostic = dict(status='fast_pose_registered_to_dense_snapshot', snapshot_seconds=0.)
                if not self._pose_disagrees(candidate, prediction, trajectory_diagnostic):
                    chosen = candidate
                    fusion_allowed = self._map_registered
                    if mapping_capture:
                        self._pose_snapshot_revision += 1
                        self._captures[step]['pose'] = chosen.copy()
                        updates = [dict(capture_step=step, map_from_base=chosen.tolist(),
                                        map_from_camera=(chosen @ camera_fk).tolist())]
        if trajectory_diagnostic['status'] == 'pose_disagreement':
            self._snapshot_pending = True
            self._captures.pop(step, None)
            self._pose_disagreements += 1
            if self._pose_disagreements >= POSE_DISAGREEMENTS_BEFORE_RESET:
                try:
                    self.native.reset_active_map()
                except (OSError, RuntimeError) as error:
                    trajectory_diagnostic['reset_request_error'] = str(error)
                else:
                    self._native_reset_pending = True
        elif not self._native_reset_pending:
            self._pose_disagreements = 0
        self.map_id = current_id
        self._last_change_index = change_index
        localized = bool(valid and self._map_registered and self._fast_anchor is not None
                         and not self._snapshot_pending)
        reason = ('orb_submap_unregistered' if not self._map_registered else
                  'orb_tracking_ok' if localized else
                  'orb_trajectory_' + trajectory_diagnostic['status'] if valid else
                  'orb_initializing' if state in (0, 1) else 'orb_tracking_lost')
        metadata = dict(step=step, source='ORB-SLAM3 RGB-D + public camera FK',
            selection='visual' if localized else 'velocity_prediction_without_visual_fix', reason=reason,
            visual_fix_current=localized,
            tracking_state=state, tracking_ok=valid, map_id=current_id, map_epoch=self.map_epoch,
            map_generation=generation,
            trajectory_origin_keyframe_id=self._trajectory_origin_keyframe_id,
            coordinate_frame='epoch_local_base_origin' if self.map_epoch else 'episode_initial_local',
            coordinate_frame_reset=bool(self.map_epoch),
            local_frame_valid=localized, cross_map_registered=False,
            registration_scope='current_local_epoch_only',
            anchor_source='first_valid_official_camera_pose_and_same_frame_public_FK',
            map_reset=reset, map_changed=changed,
            map_registered=self._map_registered, localization_ok=localized,
            map_restored=restored, retained_submaps=len(self._map_contexts)+len(self._retired_contexts),
            mapping_capture=mapping_capture,
            map_change_index=change_index, keyframes=reply.get('keyframes'),
            capture_pose_updates=updates, capture_pose_updates_count=len(updates),
            capture_pose_revision=self._pose_snapshot_revision,
            capture_pose_updates_scope='changed captures only; stream retains pending corrections until take delivery',
            trajectory_diagnostic=trajectory_diagnostic,
            pose_disagreements=self._pose_disagreements,
            native_reset_pending=self._native_reset_pending,
            fusion_allowed=fusion_allowed, timestamp=timestamp,
            tracking_seconds=reply.get('tracking_seconds', time.monotonic() - began),
            native=reply, base_from_camera=camera_fk.tolist(),
            T_slam_from_camera=None if slam_camera is None else slam_camera.tolist(),
            T_map_from_slam=None,
            T_map_from_first_camera=None if self.anchor is None else self.anchor.tolist(),
            T_map_from_trajectory_world=None if self.anchor is None else self.anchor.tolist(),
            anchor_reference_capture_step=self._first_capture_step,
            raw_slam_pose_usage='fast pose aligned at the latest official optimization snapshot; history corrected on map changes',
            prediction_map_from_base=prediction.tolist(), map_from_base=chosen.tolist(),
            velocity_usage='public measured base velocity predicts the capture pose and interpolates it to application time',
            gt_geometry=dict(source='GT_depth_original', modality='depth_linear', units='metres optical z',
                intrinsic_source='same head sensor intrinsic_matrix',
                archive=None if archive is None else str(archive.relative_to(self.output_dir.parent)),
                archive_recorded=archive is not None,
                archive_sha256=None if archive is None else hashlib.sha256(archive.read_bytes()).hexdigest(),
                depth_sha256=array_sha256(depth), intrinsic_sha256=array_sha256(intrinsic),
                rgb_sha256=array_sha256(rgb), self_mask_sha256=array_sha256(mask),
                native_rgb_sha256=array_sha256(native_rgb), native_depth_sha256=array_sha256(native_depth)))
        self.map_from_base = chosen
        # Pose deltas belong to the in-memory adoption message.
        # Repeating it in every per-capture archive would grow disk use quadratically.
        persisted_metadata = {key: value for key, value in metadata.items()
                              if key != 'capture_pose_updates'}
        (self.output_dir / f'odometry_{step:09d}.json').write_text(
            json.dumps(persisted_metadata, ensure_ascii=False, indent=2) + '\n')
        return dict(map_from_base=chosen, depth=depth if fusion_allowed and mapping_capture else None, intrinsic=intrinsic,
                    confidence=confidence, metadata=metadata)

    def close(self):
        if self._closed:
            return
        self._closed = True
        try:
            if self.native is not None:
                # QUIT waits for optimization and caches its final official TUM
                # export; trajectory() after close only reads that native cache.
                self.native.close()
                trajectory = np.asarray(self.native.trajectory(), float).reshape(-1, 8)
                pending = self.output_dir / 'final_trajectory.pending.npz'
                np.savez_compressed(pending, trajectory=trajectory,
                    pose_convention='official TUM first-keyframe-origin camera pose; quaternion xyzw')
                pending.replace(self.output_dir / 'final_trajectory.npz')
        finally:
            if self._runtime_directory is not None:
                self._runtime_directory.cleanup()
                self._runtime_directory = None
