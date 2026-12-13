# cuRobo v0.9.0 Runtime (`curobo-v090`)

MobileRUA uses NVIDIA **cuRobo `v0.9.0`** (upstream revision `42498cf4e7d0d6fbd4ef9fbcec1243c00c888a83`) with a small, explicit set of local patches for:

- **Shared `SceneCollision` injection & finite TrajOpt fallback** (`curobo/_src/motion/motion_planner.py`) so external target-exclusion and feasibility scenes share one collision checker instance without dropping failed PRM candidates early.
- **Exact integer voxel metadata** (`curobo/_src/geom/data/data_voxel.py`) using `VoxelGrid.get_grid_shape()` instead of float32 dimension division.
- **Physical-time dense B-spline resampling** (`bspline_interpolation.cuh`, `bspline_kernel.cuh`) so non-integer knot/output step ratios preserve physical trajectory timing.
- **Device-side upper-triangle self-collision enumeration** (`curobo/_src/robot/types/self_collision_params.py`) avoiding slow CPU loops while preserving exact pair ordering.

Because `curobo` v0.9.0 requires newer `numpy`/`cuda-core` versions than Isaac Sim / OmniGibson (`numpy < 2`), MobileRUA runs cuRobo v0.9.0 in its own isolated Python environment (`envs/curobo-v090`) and binds the patched source tree via `runtime.dependency_sources["vendor/curobo"]`.

## Build & Verify

```bash
bash scripts/runtime/curobo/build.sh \
  --env-dir "${MOBILERUA_WORKSPACE:-/opt/mobilerua}/envs/curobo-v090" \
  --source-dir "${MOBILERUA_WORKSPACE:-/opt/mobilerua}/runtimes/curobo-v090"
```

This script:
1. Clones `NVlabs/curobo` at `42498cf4e7d0d6fbd4ef9fbcec1243c00c888a83` into `--source-dir`.
2. Applies [`curobo_v090.patch`](curobo_v090.patch) and generates `<source-dir>/runtime_inventory.json` via [`record_inventory.py`](record_inventory.py).
3. Creates `--env-dir`, installs `torch==2.7.0` (`cu128`), `curobo[cu12]`, `scipy`, and `pytest`, and runs `pin_runtime()` + patch smoke verification.

In `configs/b1k/deployment.local.yaml`, point `runtime.curobo_python` and `runtime.dependency_sources["vendor/curobo"]` to the built paths:

```yaml
runtime:
  curobo_python: /opt/mobilerua/envs/curobo-v090/bin/python
  dependency_sources:
    vendor/curobo: /opt/mobilerua/runtimes/curobo-v090
```

Then run GPU validation (`mobilerua.runtime.b1k.cli validate ...`) before running `reproduce.py check`.
