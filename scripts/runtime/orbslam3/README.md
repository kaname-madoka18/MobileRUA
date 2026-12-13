# ORB-SLAM3 RGB-D Runtime (`orbslam3_rgbd_pipe_v3`)

MobileRUA uses an isolated subprocess binary (`orbslam3_rgbd_native`) wrapping patched upstream **ORB-SLAM3** (`GPLv3`) over stdin/pipe IPC so MIT-licensed MobileRUA stays cleanly decoupled from GPLv3 upstream source and never hardcodes SLAM state into task logic.

## Upstream Revisions

- **ORB-SLAM3**: `https://github.com/UZ-SLAMLab/ORB_SLAM3` @ `4452a3c4ab75b1cde34e5505a36ec3f9edcdc4c4`
- **Pangolin**: `https://github.com/stevenlovegrove/Pangolin` @ `3667bb76edcc3e4111d2bee7935ce204f04026d9`
- **Local patch**: [`orbslam3.patch`](orbslam3.patch) applies minimal C++17 fixes, a `-DBUILD_ORB_EXAMPLES=OFF` option, read-only Atlas metadata getters, and atomic active-map `SaveTrajectoryTUM(..., placeholders, origin_keyframe_id, snapshot_map_id)` exports.

## Protocol Overview (`orbslam3_rgbd_pipe_v3`)

[`rgbd_pipe.cc`](rgbd_pipe.cc) is launched as `orbslam3_rgbd <ORBvoc.txt> <settings.yaml> <reply_fd>` and communicates line-delimited JSON replies over `<reply_fd>`:

1. **Startup**: emits `{"ready":true,"protocol":"orbslam3_rgbd_pipe_v3"}`.
2. **`RGBD` command**: `<4s I I d>` header (`"RGBD"`, `width`, `height`, `timestamp`) + `uint8` `HxWx3` RGB + `float32` `HxW` depth (m); returns `tracking_state`, `tracking_ok`, `map_changed`, `map_reset`, `map_id`, `map_generation`, `map_change_index`, `keyframes`, `T_camera_from_slam`.
3. **`TRAJ` command**: exports the active Atlas map TUM trajectory with aligned `pose_placeholders`, `map_generation`, `map_id`, and `origin_keyframe_id` under the map update lock.
4. **`RSET` / `QUIT`**: diagnostic active-map reset or clean shutdown + final trajectory snapshot.

See [`mobilerua/perception/localization/orbslam3_native.py`](../../../mobilerua/perception/localization/orbslam3_native.py) for the Python client implementation and [`manifest.example.json`](manifest.example.json) for the manifest schema verified by `load_deployment`.

## Build & Verify Workflow

### Prerequisites

Install system build dependencies (Ubuntu/Debian):

```bash
sudo apt-get update && sudo apt-get install -y \
  build-essential cmake git pkg-config \
  libopencv-dev libeigen3-dev libboost-serialization-dev \
  libglew-dev libepoxy-dev libegl1-mesa-dev libgl1-mesa-dev libssl-dev
```

If you do not have `sudo` privileges on the build host, unpack Debian/Ubuntu packages into `<runtime-dir>/sysroot` without touching system packages:

```bash
bash scripts/runtime/orbslam3/prepare_sysroot_deps.sh \
  --runtime-dir "${MOBILERUA_WORKSPACE:-/opt/mobilerua}/runtimes/orbslam3"
```

### 1. Build Pangolin, patched ORB-SLAM3, and `orbslam3_rgbd_native`

```bash
bash scripts/runtime/orbslam3/build.sh \
  --runtime-dir "${MOBILERUA_WORKSPACE:-/opt/mobilerua}/runtimes/orbslam3"
```

Pass `--sysroot <dir>` if your extracted `.deb` sysroot lives elsewhere, or `--orb-source` / `--pangolin-source` to reuse pre-cloned upstream checkouts.

### 2. Replay real RGB-D captures

Provide any recorded episode directory containing `observations/capture_*.npz` and `gt_depth/capture_*.npz`:

```bash
python -m mobilerua.evaluation.b1k.probes.orbslam3_smoke \
  --episode /path/to/recorded-rgbd-episode \
  --executable "${MOBILERUA_WORKSPACE:-/opt/mobilerua}/runtimes/orbslam3/bin/orbslam3_rgbd" \
  --vocabulary "${MOBILERUA_WORKSPACE:-/opt/mobilerua}/runtimes/orbslam3/src/ORB_SLAM3/Vocabulary/ORBvoc.txt" \
  --output "${MOBILERUA_WORKSPACE:-/opt/mobilerua}/outputs/b1k/orbslam3-smoke"
```

### 3. Generate and verify `manifest.json`

```bash
python scripts/runtime/orbslam3/record_manifest.py \
  --runtime-dir "${MOBILERUA_WORKSPACE:-/opt/mobilerua}/runtimes/orbslam3" \
  --report "${MOBILERUA_WORKSPACE:-/opt/mobilerua}/outputs/b1k/orbslam3-smoke/smoke.json"
```

Then point `runtime.orbslam3_manifest` in `configs/b1k/deployment.local.yaml` to `${MOBILERUA_WORKSPACE:-/opt/mobilerua}/runtimes/orbslam3/manifest.json` and run `python scripts/evaluation/b1k/reproduce.py check --site configs/b1k/deployment.local.yaml`.
