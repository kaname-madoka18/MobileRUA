# BEHAVIOR-1K (B1K) Guide

MobileRUA evaluates the Galaxea **R1 Pro v2** embodiment on **BEHAVIOR-1K (`OmniGibson v3.9.1`)** using 26 literal observation-grounded primitives, ORB-SLAM3 RGB-D localization with calibrated RGB-D sensor depth mapping, and cuRobo motion planning.

All paths below follow the canonical workspace layout (`/opt/mobilerua`, `$MOBILERUA_WORKSPACE`) documented in the top-level [README](../../README.md).

## Prerequisites

1. **BEHAVIOR-1K `v3.9.1`** at `/opt/mobilerua/simulators/behavior-1k` (commit `26f2c7ef7b9cf96bd0414f81e1e751e493762779`) and EULA-gated dataset root `/opt/mobilerua/datasets/behavior-1k` (`behavior-1k-assets`, `omnigibson-robot-assets`, `2026-challenge-task-instances`, `omnigibson.key` downloaded via BEHAVIOR-1K `./setup.sh --dataset`).
2. **External R1 Pro asset bundle** (`mobilerua/robots/r1_pro/asset_manifest.json`, bundle digest `7618912ffa74a8686e8708778a704cc4ba9fa2921ac556ce1b9be4c0f4af3859`) hosted on [`MobileRUA/MobileRUA-Dataset`](https://huggingface.co/datasets/MobileRUA/MobileRUA-Dataset/tree/main/assets/r1_pro) and cached at `/opt/mobilerua/assets/r1_pro/7618912ffa74a8686e8708778a704cc4ba9fa2921ac556ce1b9be4c0f4af3859`.
3. **CUDA motion, IK & SLAM runtimes** (built via `bash scripts/runtime/setup_envs.sh --workspace /opt/mobilerua` or per-component scripts below):
   - Python 3.11 simulator runtime at `/opt/mobilerua/envs/behavior-py311` (`NumPy < 2`, optional squashfs `/opt/mobilerua/runtimes/behavior-py311.squashfs`)
   - Patched `cuRobo 0.9.0` Python at `/opt/mobilerua/envs/curobo-v090/bin/python` + patched source tree at `/opt/mobilerua/runtimes/curobo-v090` (bound via `runtime.dependency_sources["vendor/curobo"]`; see [`scripts/runtime/curobo/README.md`](../../scripts/runtime/curobo/README.md))
   - R1 Pro IK (`cuRobo 0.7.8`) & RGB-D geometry Python at `/opt/mobilerua/envs/r1pro-ik/bin/python` (overlay onto or merged into `envs/behavior-py311`; see [`scripts/runtime/r1pro_ik/README.md`](../../scripts/runtime/r1pro_ik/README.md))
   - `ORB-SLAM3` deployment manifest at `/opt/mobilerua/runtimes/orbslam3/manifest.json` (built and verified via [`scripts/runtime/orbslam3/README.md`](../../scripts/runtime/orbslam3/README.md))
   - Remote GPU task runner tools at `/opt/mobilerua/tools/sim_runner`

## Python Runtime Setup (`curobo-v090` & `r1pro-ik`)

MobileRUA isolates patched `cuRobo v0.9.0` (`NumPy >= 2`) from `OmniGibson + cuRobo v0.7.8` grasp IK (`NumPy < 2`):

```bash
# Build all B1K runtime components under /opt/mobilerua:
bash scripts/runtime/setup_envs.sh --workspace /opt/mobilerua

# Or run the individual runtime builders directly:
bash scripts/runtime/curobo/build.sh \
  --env-dir /opt/mobilerua/envs/curobo-v090 \
  --source-dir /opt/mobilerua/runtimes/curobo-v090

bash scripts/runtime/r1pro_ik/build.sh \
  --base-python /opt/mobilerua/envs/behavior-py311/bin/python \
  --env-dir /opt/mobilerua/envs/r1pro-ik
# Or merge into writable behavior-py311 for strictly 2 Python environments:
# bash scripts/runtime/r1pro_ik/build.sh --into-python /opt/mobilerua/envs/behavior-py311/bin/python
```

Note: In `configs/b1k/deployment.local.yaml`, ensure `runtime.dependency_sources["vendor/curobo"]` points to `/opt/mobilerua/runtimes/curobo-v090`.

## ORB-SLAM3 v3 Runtime Setup

Build the `orbslam3_rgbd_pipe_v3` native subprocess wrapper against pinned upstream ORB-SLAM3 (`4452a3c4`) and Pangolin (`3667bb76`), replay real RGB-D captures, and generate `manifest.json` (see [`scripts/runtime/orbslam3/README.md`](../../scripts/runtime/orbslam3/README.md) for apt or rootless `.deb` sysroot dependencies):

```bash
bash scripts/runtime/orbslam3/build.sh \
  --runtime-dir /opt/mobilerua/runtimes/orbslam3

python -m mobilerua.evaluation.b1k.probes.orbslam3_smoke \
  --episode /path/to/recorded-rgbd-episode \
  --executable /opt/mobilerua/runtimes/orbslam3/bin/orbslam3_rgbd \
  --vocabulary /opt/mobilerua/runtimes/orbslam3/src/ORB_SLAM3/Vocabulary/ORBvoc.txt \
  --output /opt/mobilerua/outputs/b1k/orbslam3-smoke

python scripts/runtime/orbslam3/record_manifest.py \
  --runtime-dir /opt/mobilerua/runtimes/orbslam3 \
  --report /opt/mobilerua/outputs/b1k/orbslam3-smoke/smoke.json
```

## External Robot Asset Setup

Download the redistributable R1 Pro external asset bundle (`7618912ffa74a8686e8708778a704cc4ba9fa2921ac556ce1b9be4c0f4af3859`) from [`MobileRUA/MobileRUA-Dataset`](https://huggingface.co/datasets/MobileRUA/MobileRUA-Dataset/tree/main/assets/r1_pro), unpack it into `/opt/mobilerua/assets/r1_pro`, and bind it into `/opt/mobilerua/MobileRUA`:

```bash
mkdir -p /opt/mobilerua/assets/r1_pro && cd /opt/mobilerua/assets/r1_pro
curl -L -o r1pro-assets-7618912ffa74a8686e8708778a704cc4ba9fa2921ac556ce1b9be4c0f4af3859.tar.gz \
  https://huggingface.co/datasets/MobileRUA/MobileRUA-Dataset/resolve/main/assets/r1_pro/r1pro-assets-7618912ffa74a8686e8708778a704cc4ba9fa2921ac556ce1b9be4c0f4af3859.tar.gz
tar -xzf r1pro-assets-7618912ffa74a8686e8708778a704cc4ba9fa2921ac556ce1b9be4c0f4af3859.tar.gz

cd /opt/mobilerua/MobileRUA
python -m mobilerua.robots.r1_pro.asset_cache bind \
  --root /opt/mobilerua/assets/r1_pro/7618912ffa74a8686e8708778a704cc4ba9fa2921ac556ce1b9be4c0f4af3859
```

*(Optional: if seeding from a local directory instead of the Hugging Face archive, run `python -m mobilerua.robots.r1_pro.asset_cache populate --source-root <seed-dir> --cache-directory /opt/mobilerua/assets/r1_pro` before binding.)*

All bound asset paths remain untracked via `.gitignore` and excluded from sdist/wheel builds via `MANIFEST.in`.

## Running Evaluations

### 1. Site Configuration & GPU Validation

Copy `configs/b1k/deployment.example.yaml` to `configs/b1k/deployment.local.yaml` (gitignored via `*.local.yaml`), adjust `deployment.hosts` and `deployment.owner`, and run GPU validation:

```bash
python -m mobilerua.runtime.b1k.cli validate \
  --config configs/b1k/deployment.local.yaml \
  --run /opt/mobilerua/outputs/b1k/gpu-validation \
  --force
```

Then run the read-only deployment readiness check before launching simulator rollouts:

```bash
python scripts/evaluation/b1k/reproduce.py check \
  --site configs/b1k/deployment.local.yaml
```

### 2. Closed-Loop Evaluation & Recorded Replay

```bash
# Launch online closed-loop evaluation (e.g., task001 picking_up_trash)
python scripts/evaluation/b1k/reproduce.py run \
  --site configs/b1k/deployment.local.yaml \
  --output /opt/mobilerua/outputs/b1k/eval-task001

# Deterministic replay of a recorded primitive trajectory
python scripts/evaluation/b1k/reproduce.py replay \
  --site configs/b1k/deployment.local.yaml \
  --reference-job /path/to/reference-job \
  --output /opt/mobilerua/outputs/b1k/replay
```
