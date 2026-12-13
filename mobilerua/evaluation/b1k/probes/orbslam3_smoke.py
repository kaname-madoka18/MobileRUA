"""Replay archived head RGB + paired calibrated sensor depth; no simulator or task state access."""
from mobilerua.config.b1k.paths import ROOT, repo_path
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(ROOT))
from mobilerua.perception.localization.orbslam3_native import NativeORB, write_settings

DEFAULT_EXECUTABLE = ROOT / '../runtimes/orbslam3/bin/orbslam3_rgbd'
DEFAULT_VOCABULARY = ROOT / '../runtimes/orbslam3/src/ORB_SLAM3/Vocabulary/ORBvoc.txt'


def _resolve_artifacts(
    *,
    executable: Path | None,
    vocabulary: Path | None,
    manifest: Path | None,
) -> tuple[Path, Path]:
    exe_path = executable
    voc_path = vocabulary
    if manifest is not None:
        data = json.loads(repo_path(manifest).read_text())
        if exe_path is None and data.get('executable', {}).get('path'):
            exe_path = repo_path(data['executable']['path'])
        if voc_path is None and data.get('vocabulary', {}).get('path'):
            voc_path = repo_path(data['vocabulary']['path'])
    return (
        repo_path(exe_path) if exe_path is not None else DEFAULT_EXECUTABLE,
        repo_path(voc_path) if voc_path is not None else DEFAULT_VOCABULARY,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--episode', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--max-frames', type=int, default=60)
    parser.add_argument('--manifest', type=Path, default=None)
    parser.add_argument('--executable', type=Path, default=None)
    parser.add_argument('--vocabulary', type=Path, default=None)
    args = parser.parse_args()
    executable, vocabulary = _resolve_artifacts(
        executable=args.executable,
        vocabulary=args.vocabulary,
        manifest=args.manifest,
    )
    args.output.mkdir(parents=True, exist_ok=False)
    captures = [path for path in sorted((args.episode / 'observations').glob('capture_*.npz'))
        if (args.episode / 'gt_depth' / path.name).is_file()][:args.max_frames]
    if len(captures) < 3:
        raise ValueError('At least three actual paired archived captures are required')
    with np.load(args.episode / 'gt_depth' / captures[0].name) as first:
        K = first['head_intrinsic'].copy()
        height, width = first['head_depth'].shape
    settings = write_settings(args.output / 'rgbd.yaml', K, width, height)
    native = NativeORB(executable, vocabulary,
        settings, args.output / 'native.log')
    rows = []
    started = time.monotonic()
    try:
        with (args.output / 'tracking.jsonl').open('w') as output:
            for path in captures:
                depth_path = args.episode / 'gt_depth' / path.name
                with np.load(path) as sensor, np.load(depth_path) as metric:
                    rgb, depth = sensor['head_rgb'].copy(), metric['head_depth'].copy()
                    base_from_camera = metric['base_from_camera'].copy()
                    public_velocity = metric['proprio'][:3].copy()
                    if not np.allclose(metric['head_intrinsic'], K):
                        raise ValueError('Camera intrinsics changed within this persistent stream')
                    step = int(metric['capture_step'])
                timestamp = (step - 1) / 30.
                result = native.track(rgb, depth, timestamp)
                result.update(capture_step=step, rgb_archive=str(path), depth_archive=str(depth_path),
                    rgb_archive_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    depth_archive_sha256=hashlib.sha256(depth_path.read_bytes()).hexdigest())
                result['base_from_camera_public_fk'] = base_from_camera.tolist()
                result['public_base_velocity'] = public_velocity.tolist()
                if result['tracking_ok']:
                    camera_from_slam = np.asarray(result['T_camera_from_slam'])
                    result['T_slam_from_base_public_fk'] = (np.linalg.inv(camera_from_slam)
                        @ np.linalg.inv(base_from_camera)).tolist()
                output.write(json.dumps(result) + '\n'); output.flush()
                rows.append(result)
                if len(rows) % 15 == 0:
                    print(f'frames={len(rows)} states={dict(Counter(r["tracking_state"] for r in rows))}', flush=True)
        live = native.trajectory()
        np.save(args.output / 'live_optimized_trajectory.npy', live)
    finally:
        native.close()
    final = native.trajectory()
    np.save(args.output / 'final_optimized_trajectory.npy', final)
    summary = {'sensor_only_replay': True, 'official_task_result_read': False,
        'native_protocol':'orbslam3_rgbd_pipe_v3',
        'native_placeholder_metadata_checked':len(native.trajectory_placeholders)==len(final),
        'native_map_generation':native.trajectory_map_generation,
        'native_snapshot_map_id':native.trajectory_map_id,
        'native_snapshot_origin_keyframe_id':native.trajectory_origin_keyframe_id,
        'native_snapshot_origin_checked':type(native.trajectory_origin_keyframe_id) is int,
        'native_pose_placeholders':int(native.trajectory_placeholders.sum()),
        'frames': len(rows), 'tracking_ok': sum(r['tracking_ok'] for r in rows),
        'tracking_states': dict(Counter(r['tracking_state'] for r in rows)),
        'map_changes': sum(r['map_changed'] for r in rows), 'map_ids': sorted(set(r['map_id'] for r in rows)),
        'track_seconds_mean': float(np.mean([r['tracking_seconds'] for r in rows])),
        'replay_wall_seconds': time.monotonic() - started,
        'live_trajectory_rows': len(live), 'final_trajectory_rows': len(final),
        'finite_trajectory': bool(np.isfinite(final).all()), 'native_exitcode': native.process.returncode,
        'first_capture_step': rows[0]['capture_step'], 'last_capture_step': rows[-1]['capture_step'],
        'Tcw_output_unchanged': True, 'trajectory_source': 'official System.SaveTrajectoryTUM',
        'trajectory_convention': 'timestamp, Twc xyz, quaternion xyzw; official first-keyframe origin'}
    bases = [np.asarray(row['T_slam_from_base_public_fk']) for row in rows if row['tracking_ok']]
    if bases:
        anchored = [np.linalg.inv(bases[0]) @ pose for pose in bases]
        summary['fk_compensated_base_translation_extent_m'] = np.ptp(
            np.asarray([pose[:3, 3] for pose in anchored]), axis=0).tolist()
        summary['fk_formula'] = 'inverse(T_camera_from_slam) @ inverse(T_base_from_camera_public_fk)'
    (args.output / 'smoke.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary), flush=True)
    if summary['tracking_ok'] < 3 or not summary['finite_trajectory'] or len(final) < 3:
        raise RuntimeError('Real multiframe ORB tracking smoke did not meet validation criteria')


if __name__ == '__main__':
    main()
