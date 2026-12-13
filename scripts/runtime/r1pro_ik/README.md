# R1 Pro Grasp IK & RGB-D Runtime (`r1pro-ik` / cuRobo v0.7.8)

MobileRUA B1K separates **simulation + grasp IK/RGB-D geometry (`NumPy < 2`)** from **cuRobo v0.9.0 motion planning (`NumPy >= 2`)**:

1. **Stack 1 (`behavior-py311` + `r1pro-ik`)**: OmniGibson / Isaac Sim, RGB-D local geometry (`warp-lang`, `scikit-image`, `trimesh`), and grasp IK (`nvidia_curobo==0.7.8`, pinned `NVlabs/curobo` commit `d64c4b005459db10c5dd867d8b30a87d5bda9bdb`) under `NumPy < 2`.
2. **Stack 2 (`curobo-v090`)**: Patched NVIDIA cuRobo `v0.9.0` for whole-body navigation, TrajOpt/MPC, and collision checking under [`scripts/runtime/curobo/README.md`](../curobo/README.md).

Because [`ik_filter_worker.py`](../../../mobilerua/robots/r1_pro/geometry/ik_filter_worker.py) clears `PYTHONPATH` before starting cuRobo v0.7.8 worker subprocesses, `curobo v0.7.8` never collides with the cuRobo `v0.9.0` tree used by `envs/curobo-v090`.

## Build Modes

### Option A — Merge into writable `behavior-py311` (strict 2-env setup)

When `$MOBILERUA_WORKSPACE/envs/behavior-py311` is writable, install cuRobo `v0.7.8` and the RGB-D geometry dependencies directly into it and set both `runtime.prefix` and `runtime.ik_python` (to `<prefix>/bin/python`) in `configs/b1k/deployment.local.yaml`:

```bash
bash scripts/runtime/r1pro_ik/build.sh \
  --into-python "${MOBILERUA_WORKSPACE:-/opt/mobilerua}/envs/behavior-py311/bin/python"
```

### Option B — Overlay `--system-site-packages` venv (shared/read-only simulator image)

When `behavior-py311` is read-only or shared via squashfs, build a thin overlay venv inheriting OmniGibson & PyTorch without touching the base prefix:

```bash
bash scripts/runtime/r1pro_ik/build.sh \
  --base-python "${MOBILERUA_WORKSPACE:-/opt/mobilerua}/envs/behavior-py311/bin/python" \
  --env-dir "${MOBILERUA_WORKSPACE:-/opt/mobilerua}/envs/r1pro-ik"
```

### Option C — Standalone IK / RGB-D virtualenv

Build `envs/r1pro-ik` standalone with Python 3.11 before installing Isaac Sim:

```bash
bash scripts/runtime/r1pro_ik/build.sh \
  --env-dir "${MOBILERUA_WORKSPACE:-/opt/mobilerua}/envs/r1pro-ik" \
  --python python3.11
```

Pass `--cuda-arch-list "8.0;8.6;8.9;9.0;12.0"` (or target architecture such as `8.0` / `8.9` / `12.0`) if building without an active CUDA device.
