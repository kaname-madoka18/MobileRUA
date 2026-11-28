"""Persistent, sensor-only RGB-D pipe bridge to the official ORB-SLAM3 library."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import select
import struct
import subprocess
import threading
import time

import numpy as np


def write_settings(path, K, width, height, fps=30):
    intrinsic = np.asarray(K, float)
    if (intrinsic.shape != (3, 3) or not np.isfinite(intrinsic).all()
            or intrinsic[0, 0] <= 0 or intrinsic[1, 1] <= 0
            or width <= 0 or height <= 0 or not math.isfinite(fps) or fps <= 0 or int(fps) != fps):
        raise ValueError('Finite calibrated pinhole intrinsics and positive dimensions/fps are required')
    # Stereo.b is ORB's virtual RGB-D baseline for its close/far feature split.
    text = f'''%YAML:1.0
File.version: "1.0"
Camera.type: "PinHole"
Camera1.fx: {intrinsic[0, 0]:.12f}
Camera1.fy: {intrinsic[1, 1]:.12f}
Camera1.cx: {intrinsic[0, 2]:.12f}
Camera1.cy: {intrinsic[1, 2]:.12f}
Camera1.k1: 0.0
Camera1.k2: 0.0
Camera1.p1: 0.0
Camera1.p2: 0.0
Camera1.k3: 0.0
Camera.width: {int(width)}
Camera.height: {int(height)}
Camera.fps: {int(fps)}
Camera.RGB: 1
Stereo.ThDepth: 40.0
Stereo.b: 0.1
RGBD.DepthMapFactor: 1.0
ORBextractor.nFeatures: 1000
ORBextractor.scaleFactor: 1.2
ORBextractor.nLevels: 8
ORBextractor.iniThFAST: 20
ORBextractor.minThFAST: 7
Viewer.KeyFrameSize: 0.05
Viewer.KeyFrameLineWidth: 1.0
Viewer.GraphLineWidth: 0.9
Viewer.PointSize: 2.0
Viewer.CameraSize: 0.08
Viewer.CameraLineWidth: 3.0
Viewer.ViewpointX: 0.0
Viewer.ViewpointY: -0.7
Viewer.ViewpointZ: -1.8
Viewer.ViewpointF: 500.0
'''
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


class NativeORB:
    def __init__(self, executable, vocabulary, settings, log_path):
        self._lock = threading.Lock()
        self._buffer = b''
        self._closed = False
        self._last_timestamp = None
        self._last_map_generation = None
        self._trajectory = np.empty((0, 8), float)
        self.trajectory_placeholders = np.empty(0, bool)
        self.trajectory_map_generation = None
        self.trajectory_map_id = None
        self.trajectory_origin_keyframe_id = None
        self.timeout = 120.
        path = Path(log_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._log = path.open('ab', buffering=0)
        self._reply_fd, write_fd = os.pipe()
        try:
            self.process = subprocess.Popen([str(executable), str(vocabulary), str(settings), str(write_fd)],
                stdin=subprocess.PIPE, stdout=self._log, stderr=self._log, pass_fds=(write_fd,), bufsize=0)
        except BaseException:
            os.close(self._reply_fd)
            self._log.close()
            raise
        finally:
            os.close(write_fd)
        try:
            ready = self._reply()
            if ready.get('protocol') != 'orbslam3_rgbd_pipe_v3' or not ready.get('ready'):
                raise RuntimeError('Native ORB did not confirm its RGB-D protocol')
        except BaseException:
            self.process.kill()
            self.process.wait(timeout=10)
            os.close(self._reply_fd)
            self._log.close()
            self._closed = True
            raise

    def _reply(self):
        deadline = time.monotonic() + self.timeout
        while b'\n' not in self._buffer:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not select.select([self._reply_fd], [], [], max(0, remaining))[0]:
                raise TimeoutError('Native ORB response timed out; inspect its log')
            data = os.read(self._reply_fd, 65536)
            if not data:
                raise RuntimeError('Native ORB response pipe closed; inspect its log')
            self._buffer += data
        line, self._buffer = self._buffer.split(b'\n', 1)
        value = json.loads(line)
        if 'error' in value:
            raise RuntimeError('Native ORB: ' + value['error'])
        return value

    def _send(self, payload):
        if self._closed:
            raise RuntimeError('Native ORB is closed')
        # Unbuffered FileIO.write may be short for a large pipe payload.
        remaining = memoryview(payload)
        while remaining:
            written = self.process.stdin.write(remaining)
            if not written:
                raise RuntimeError('Native ORB command pipe closed')
            remaining = remaining[written:]
        return self._reply()

    def track(self, rgb_uint8_RGB, depth_float32_m, timestamp):
        rgb = np.asarray(rgb_uint8_RGB)
        depth = np.asarray(depth_float32_m)
        timestamp = float(timestamp)
        if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError('RGB must be uint8 HxWx3 in RGB channel order')
        if depth.dtype != np.float32 or depth.shape != rgb.shape[:2]:
            raise ValueError('Depth must be matching float32 metres')
        if not math.isfinite(timestamp):
            raise ValueError('Timestamp must be finite')
        clean = np.ascontiguousarray(np.where(np.isfinite(depth) & (depth > 0), depth, 0), dtype='<f4')
        height, width = depth.shape
        with self._lock:
            if self._last_timestamp is not None and timestamp <= self._last_timestamp:
                raise ValueError('ORB timestamps must strictly increase')
            header = struct.pack('<4sIId', b'RGBD', width, height, timestamp)
            result = self._send(header + np.ascontiguousarray(rgb).tobytes() + clean.tobytes())
            self._last_timestamp = timestamp
        generation = result.get('map_generation')
        if (type(generation) is not int or generation < 0
                or (self._last_map_generation is not None and generation < self._last_map_generation)):
            raise RuntimeError('Native ORB map generation must be a monotonic nonnegative integer')
        self._last_map_generation = generation
        pose = result.get('T_camera_from_slam')
        if pose is not None:
            transform = np.asarray(pose, float)
            if transform.shape != (4, 4) or not np.isfinite(transform).all():
                raise RuntimeError('Native ORB returned an invalid Tcw')
        return result

    def reset_active_map(self):
        """Request a reset that takes effect on the next TrackRGBD call."""
        with self._lock:
            if self._send(b'RSET').get('reset_requested') is not True:
                raise RuntimeError('Native ORB did not acknowledge the active-map reset')

    def trajectory(self):
        """Official optimized TUM Twc history; rows are time, xyz, quaternion xyzw."""
        with self._lock:
            if not self._closed:
                result = self._send(b'TRAJ')
                self._set_trajectory(result)
            return self._trajectory.copy()

    def _set_trajectory(self, result):
        rows = np.asarray(result['trajectory'], float).reshape(-1, 8)
        flags = result.get('pose_placeholders')
        if (not isinstance(flags, list) or len(flags) != len(rows)
                or any(type(flag) is not bool for flag in flags)):
            raise RuntimeError('Native ORB trajectory lacks aligned placeholder provenance')
        generation = result.get('map_generation')
        if type(generation) is not int or generation < 0:
            raise RuntimeError('Native ORB snapshot map generation is required')
        map_id, origin = result.get('map_id'), result.get('origin_keyframe_id')
        if type(map_id) is not int or map_id < 0:
            raise RuntimeError('Native ORB snapshot map identity is required')
        if not (type(origin) is int and origin >= 0) and not (not len(rows) and origin is None):
            raise RuntimeError('Native ORB snapshot origin keyframe identity is required')
        self._trajectory = rows
        self.trajectory_placeholders = np.asarray(flags, bool)
        self.trajectory_map_generation = generation
        self.trajectory_map_id = map_id
        self.trajectory_origin_keyframe_id = origin

    def close(self):
        with self._lock:
            if self._closed:
                return
            try:
                result = self._send(b'QUIT')
                self._set_trajectory(result)
                self.process.wait(timeout=15)
            except BaseException:
                self.process.kill()
                self.process.wait(timeout=10)
                raise
            finally:
                self._closed = True
                self.process.stdin.close()
                os.close(self._reply_fd)
                self._log.close()
