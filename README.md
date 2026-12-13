<div align="center">

# MobileRUA: An Agent Framework for Household Mobile Manipulation

[![Code](https://img.shields.io/badge/Code-Available-2ea44f?logo=github)](#installation)
[![Demo](https://img.shields.io/badge/Demo-Video-2ea44f?logo=youtube)](#demo)
[![Project Page](https://img.shields.io/badge/Project%20Page-Available-2ea44f?logo=googlechrome&logoColor=white)](https://kaname-madoka18.github.io/mobilerua-page/)
[![Dataset](https://img.shields.io/badge/Dataset-Hugging%20Face-yellow?logo=huggingface&logoColor=black)](https://huggingface.co/datasets/MobileRUA/MobileRUA-Dataset/tree/main)
[![arXiv](https://img.shields.io/badge/arXiv-2612.14377-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2612.14377)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776ab?logo=python&logoColor=white)](#installation)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

</div>

<p align="center">
  <img src="assets/teaser.png" alt="MobileRUA: An Agent Framework for Household Mobile Manipulation" width="100%" />
</p>

**MobileRUA** is an open-source embodied agent framework for long-horizon household mobile manipulation. By pairing **multi-scale spatial prompts** (online SLAM BEV, reachability masks, and 3D grasp previews) with **hierarchical goal- and motion-level primitives**, MobileRUA enables generalist agents to navigate, manipulate, and recover across multi-room household environments. It provides unified embodiment control, RGB / RGB-D perception and mapping, motion planning, and evaluation runners for **Galaxea R1 Pro (BEHAVIOR-1K)** and **AgiBot G1 (RobotAgentBench)**, achieving **0.5485 Mean Q-Score** and **42.0% Success Rate** across all 100 BEHAVIOR-1K tasks and **70.49 Avg.** on RobotAgentBench.

---

## Demo

https://github.com/user-attachments/assets/0afcba0f-4836-445a-89d7-5eee6884f162

*Closed-loop grasp planning, 3D SLAM navigation, and multi-room household manipulation rollouts in BEHAVIOR-1K.*

---

## Release Plan

| Stage | Deliverable | Status | Resource Link |
| :--- | :--- | :--- | :--- |
| **Stage 1** | 📦 **Core Framework & Embodiment Controllers** (BEHAVIOR-1K R1 Pro v2 & RobotAgentBench AgiBot G1) | ✅ Released | [Repository Structure](#repository-structure) |
| **Stage 1** | 🎬 **Demo Video** | ✅ Released | [Demo](#demo) |
| **Stage 1** | 🌐 **Project Page** | ✅ Released | [MobileRUA Project Page](https://kaname-madoka18.github.io/mobilerua-page/) |
| **Stage 2** | 🗂️ **Evaluation Trajectories & Asset Mirror** (Hugging Face dataset & external asset bundle) | ✅ Released | [MobileRUA/MobileRUA-Dataset](https://huggingface.co/datasets/MobileRUA/MobileRUA-Dataset/tree/main) |
| **Stage 3** | 📄 **Technical Paper** | ✅ Released | [arXiv:2612.14377](https://arxiv.org/abs/2612.14377) |

---

## One-Click AI Agent Setup & Run Prompt

Copy and paste the prompt below into your coding agent (**Codex**, **Claude Code**, **Cursor**, or **Antigravity**) inside `/opt/mobilerua` to bootstrap the package, verify offline tests, prepare your simulation workspace, and launch an evaluation:

````text
Set up and run MobileRUA in this workspace following the repository's canonical layout (/opt/mobilerua):

1. Locate or clone MobileRUA at /opt/mobilerua/MobileRUA, create a Python 3.10+ virtual environment, install `pip install -e ".[all,test]"`, and run `pytest -q tests` to verify all offline unit and contract checks pass.
2. Inspect what simulator and asset directories already exist under /opt/mobilerua (specifically simulators/behavior-1k, datasets/behavior-1k, assets/r1_pro, simulators/robot-agent-bench, envs/behavior-py311, envs/curobo-v090, runtimes/curobo-v090, envs/r1pro-ik, runtimes/orbslam3, and checkpoints/sam3.pt). Ask me once for any missing external datasets/EULA-gated simulator installs, target SSH host/GPU settings, and which benchmark (B1K or RAB) and task I want to run.
3. For B1K, build any missing runtime environments (`envs/curobo-v090` + patched `runtimes/curobo-v090`, `envs/r1pro-ik` overlaid onto or merged into `envs/behavior-py311`, and `runtimes/orbslam3`) with `bash scripts/runtime/setup_envs.sh --workspace /opt/mobilerua` (or per-component `scripts/runtime/{curobo,r1pro_ik,orbslam3}/build.sh`), replay recorded RGB-D frames via `orbslam3_smoke` + `scripts/runtime/orbslam3/record_manifest.py`, and bind the external R1 Pro asset cache (`mobilerua.robots.r1_pro.asset_cache`).
4. Copy the matching `configs/<b1k|rab>/deployment.example.yaml` to `deployment.local.yaml`, update only local overrides (`runtime.curobo_python`, `runtime.ik_python`, `runtime.dependency_sources.vendor/curobo`, `runtime.orbslam3_manifest`, host/GPU fields) without modifying tracked files.
5. For B1K, run `python -m mobilerua.runtime.b1k.cli validate --config configs/b1k/deployment.local.yaml --run /opt/mobilerua/outputs/b1k/gpu-validation --force`, point `runtime.curobo_manifest` to the generated manifest, verify `python scripts/evaluation/b1k/reproduce.py check --site configs/b1k/deployment.local.yaml` returns `passed: true`, and launch `scripts/evaluation/b1k/reproduce.py run`.
6. For RAB, start `python -m mobilerua.perception.rab.sam3_server --source-root /opt/mobilerua --checkpoint /opt/mobilerua/checkpoints/sam3.pt --log-dir /opt/mobilerua/outputs/rab/sam3-logs --host 127.0.0.1 --port 8123`, export `RAB_SAM3_URL=http://127.0.0.1:8123`, and launch `scripts/evaluation/rab/reproduce.py run`.
7. Report the exact output directory, native task score/success, and verify all GPU processes are cleanly released afterwards.
````

---

## Key Features & Benchmark Matrix

| Capability | BEHAVIOR-1K (`b1k`) | RobotAgentBench (`rab`) |
| :--- | :--- | :--- |
| **Embodiment** | Galaxea R1 Pro v2 (`8-DOF` arms, `4-DOF` torso, holonomic base, `±20 N` finger effort) | AgiBot G1 (`22-DOF` action space at `20 Hz`) |
| **Action / Observation** | `27-D` actions at `30 Hz`, `65-D` proprioception, head + left/right wrist RGB-D + BEV | `22-D` actions at `20 Hz`, `34-joint` proprioception & base state, calibrated head + left/right wrist RGB (+ benchmark-provided explored 2D map for room tasks) |
| **Primitive Interface** | 26 literal primitives via sandboxed persistent cell runtime (`mobilerua/commands/b1k/cell_runtime/`) | 15 literal primitives (`mobilerua/commands/rab/protocol.py`) |
| **Localization & Mapping** | ORB-SLAM3 RGB-D odometry + CUDA/Torch voxel mapping | Measured base pose + benchmark-provided frustum-revealed 2D navigation map (`room` tasks); calibrated multi-view RGB ray triangulation & support planes + HTTP SAM3 segmentation |

---

## Installation

Create an isolated Python `3.10+` environment and install MobileRUA with optional benchmark extras:

```bash
git clone https://github.com/kaname-madoka18/MobileRUA.git /opt/mobilerua/MobileRUA
cd /opt/mobilerua/MobileRUA

python -m venv .venv && source .venv/bin/activate
pip install --upgrade pip

pip install -e ".[all,test]"   # Full core + B1K + RAB + pytest dependencies
# Or install per benchmark:
# pip install -e ".[b1k]"      # BEHAVIOR-1K + R1 Pro dependencies only
# pip install -e ".[rab]"      # RobotAgentBench + AgiBot G1 dependencies only
```

Run the offline CPU test suite:

```bash
pytest -q tests
```

> Tests requiring the external R1 Pro asset bundle or upstream `RobotAgentBench` checkout skip cleanly until those external assets are bound below.

---

## Simulation Environment Build Tutorial

MobileRUA keeps large external simulators, CUDA planning runtimes, and binary robot meshes outside Git and uses one unified workspace layout under `$MOBILERUA_WORKSPACE` (default `/opt/mobilerua`). **Every path in [`configs/b1k/deployment.example.yaml`](configs/b1k/deployment.example.yaml), [`configs/b1k/evaluation/defaults.yaml`](configs/b1k/evaluation/defaults.yaml), [`configs/rab/deployment.example.yaml`](configs/rab/deployment.example.yaml), [`docs/guides/b1k.md`](docs/guides/b1k.md), [`docs/guides/rab.md`](docs/guides/rab.md), and [`.env.example`](.env.example) matches this directory layout 1:1:**

```text
/opt/mobilerua/                              # $MOBILERUA_WORKSPACE
├── MobileRUA/                               # This repository
├── simulators/
│   ├── behavior-1k/                         # Pinned BEHAVIOR-1K v3.9.1 (26f2c7ef)
│   └── robot-agent-bench/                   # Pinned RobotAgentBench (fa207f52)
├── datasets/
│   └── behavior-1k/                         # behavior-1k-assets, omnigibson-robot-assets, challenge tasks, omnigibson.key
├── assets/
│   └── r1_pro/<bundle_sha256>/              # Content-addressed R1 Pro external asset cache
├── envs/
│   ├── behavior-py311/                      # Python 3.11 simulator runtime prefix (OmniGibson / Isaac Sim, NumPy < 2)
│   ├── curobo-v090/                         # Patched cuRobo 0.9.0 CUDA planner virtualenv (NumPy >= 2)
│   ├── r1pro-ik/                            # Optional overlay venv for R1 Pro IK (cuRobo 0.7.8) + RGB-D deps (NumPy < 2)
│   └── robot-agent-bench/                   # RobotAgentBench runtime assets (Assets-0.1.7, SavedConfigurations-0.2.17)
├── runtimes/
│   ├── behavior-py311.squashfs              # Optional container squashfs image for remote workers
│   ├── curobo-v090/                         # Patched cuRobo 0.9.0 source tree + generated runtime_inventory.json
│   └── orbslam3/manifest.json               # Prebuilt ORB-SLAM3 shared runtime & manifest
├── tools/
│   └── sim_runner/                          # GPU task admission & monitoring wrapper (`inspect_gpu.py`, `gpu_task_entry.py`)
├── checkpoints/
│   └── sam3.pt                              # SAM3 segmentation checkpoint for RAB online evaluation
└── outputs/                                 # Evaluation logs, GPU validation manifests, videos, and caches
```

### 1. Bootstrap Workspace Layout & Shared Simulator Prefix

```bash
export MOBILERUA_WORKSPACE=/opt/mobilerua
mkdir -p "$MOBILERUA_WORKSPACE"/{simulators,datasets,assets/r1_pro,envs,runtimes/orbslam3,tools/sim_runner,checkpoints,outputs}
```

MobileRUA B1K intentionally uses **two Python dependency stacks** because NVIDIA cuRobo `v0.9.0` (`NumPy >= 2` + `cuda-core`) cannot share a Python prefix with Isaac Sim / OmniGibson + grasp IK (`cuRobo v0.7.8` + `NumPy < 2`):

- **Stack 1 — Simulator + R1 Pro Grasp IK (`NumPy < 2`)**: `$MOBILERUA_WORKSPACE/envs/behavior-py311` (OmniGibson / Isaac Sim) plus `nvidia_curobo==0.7.8` and RGB-D geometry dependencies (`scikit-image`, `warp-lang`, `trimesh`, `yourdfpy`). When `envs/behavior-py311` is writable you can merge them directly via `--into-python` (strictly **2 environments total**); when `envs/behavior-py311` is read-only/squashfs, create a thin overlay venv at `envs/r1pro-ik` via `--base-python`.
- **Stack 2 — Patched cuRobo `v0.9.0` Planner (`NumPy >= 2`)**: `$MOBILERUA_WORKSPACE/envs/curobo-v090` paired with `$MOBILERUA_WORKSPACE/runtimes/curobo-v090` (created automatically by [`scripts/runtime/curobo/build.sh`](scripts/runtime/curobo/build.sh)).

Copy [`.env.example`](.env.example) to `.env` if you override paths via environment variables.

### 2. BEHAVIOR-1K (`b1k`) Simulators, Assets & CUDA Planners

1. **Clone pinned BEHAVIOR-1K (`OmniGibson v3.9.1`) and prepare `envs/behavior-py311` + datasets**:
   ```bash
   git clone https://github.com/StanfordVL/BEHAVIOR-1K.git "$MOBILERUA_WORKSPACE/simulators/behavior-1k"
   git -C "$MOBILERUA_WORKSPACE/simulators/behavior-1k" checkout 26f2c7ef7b9cf96bd0414f81e1e751e493762779

   cd "$MOBILERUA_WORKSPACE/simulators/behavior-1k"
   conda create -y --prefix "$MOBILERUA_WORKSPACE/envs/behavior-py311" python=3.11 pip "setuptools>=71,<81" wheel -c conda-forge
   conda activate "$MOBILERUA_WORKSPACE/envs/behavior-py311"
   # Review & accept the NVIDIA Isaac Sim EULA and BEHAVIOR Data Bundle license:
   ./setup.sh --omnigibson --bddl --joylo --primitives --eval --confirm-no-conda --cuda-version 12.8
   ```
   Place `behavior-1k-assets`, `omnigibson-robot-assets`, `2026-challenge-task-instances`, and `omnigibson.key` under `$MOBILERUA_WORKSPACE/datasets/behavior-1k` and link `data/datasets` inside the repo using a **relative** symlink target:
   ```bash
   mkdir -p "$MOBILERUA_WORKSPACE/MobileRUA/data"
   ln -s ../../datasets/behavior-1k "$MOBILERUA_WORKSPACE/MobileRUA/data/datasets"
   # Or create the relative link automatically from your local site config:
   # python -m mobilerua.runtime.b1k.cli assets link --config configs/b1k/deployment.local.yaml
   ```

2. **Populate and bind the R1 Pro external asset cache**:
   ```bash
   cd /opt/mobilerua/MobileRUA
   python -m mobilerua.robots.r1_pro.asset_cache populate \
     --source-root /path/to/r1pro-asset-seed \
     --cache-directory "$MOBILERUA_WORKSPACE/assets/r1_pro"

   python -m mobilerua.robots.r1_pro.asset_cache bind \
     --root "$MOBILERUA_WORKSPACE/assets/r1_pro/7618912ffa74a8686e8708778a704cc4ba9fa2921ac556ce1b9be4c0f4af3859"
   ```

3. **Build patched `cuRobo 0.9.0`, `R1 Pro IK (cuRobo 0.7.8)`, and `ORB-SLAM3 v3`**:
   Run the unified setup script (see [`scripts/runtime/curobo/README.md`](scripts/runtime/curobo/README.md), [`scripts/runtime/r1pro_ik/README.md`](scripts/runtime/r1pro_ik/README.md), and [`scripts/runtime/orbslam3/README.md`](scripts/runtime/orbslam3/README.md)):
   ```bash
   # Build all three runtimes at once (uses --ik-mode overlay when envs/behavior-py311 exists):
   bash scripts/runtime/setup_envs.sh --workspace "$MOBILERUA_WORKSPACE"

   # Or build per-component (use --ik-mode merge if envs/behavior-py311 is writable and you want 2 envs total):
   # bash scripts/runtime/curobo/build.sh --env-dir "$MOBILERUA_WORKSPACE/envs/curobo-v090" --source-dir "$MOBILERUA_WORKSPACE/runtimes/curobo-v090"
   # bash scripts/runtime/r1pro_ik/build.sh --base-python "$MOBILERUA_WORKSPACE/envs/behavior-py311/bin/python" --env-dir "$MOBILERUA_WORKSPACE/envs/r1pro-ik"
   # # Or merged into behavior-py311 directly:
   # # bash scripts/runtime/r1pro_ik/build.sh --into-python "$MOBILERUA_WORKSPACE/envs/behavior-py311/bin/python"
   # bash scripts/runtime/orbslam3/build.sh --runtime-dir "$MOBILERUA_WORKSPACE/runtimes/orbslam3"
   ```
   If using a writable `behavior-py311` with `--ik-mode merge`, set `runtime.ik_python` in `configs/b1k/deployment.local.yaml` to `$MOBILERUA_WORKSPACE/envs/behavior-py311/bin/python`. Ensure `runtime.dependency_sources.vendor/curobo` points to `$MOBILERUA_WORKSPACE/runtimes/curobo-v090`.

4. **Verify ORB-SLAM3 on recorded RGB-D captures, record manifest & run GPU validation**:
   Verify the built `orbslam3_rgbd_pipe_v3` binary on recorded RGB-D captures to generate `$MOBILERUA_WORKSPACE/runtimes/orbslam3/manifest.json` (see [`scripts/runtime/orbslam3/README.md`](scripts/runtime/orbslam3/README.md) if rebuilding ORB-SLAM3 individually with `--sysroot`):
   ```bash
   python -m mobilerua.evaluation.b1k.probes.orbslam3_smoke \
     --episode /path/to/recorded-rgbd-episode \
     --executable "$MOBILERUA_WORKSPACE/runtimes/orbslam3/bin/orbslam3_rgbd" \
     --vocabulary "$MOBILERUA_WORKSPACE/runtimes/orbslam3/src/ORB_SLAM3/Vocabulary/ORBvoc.txt" \
     --output "$MOBILERUA_WORKSPACE/outputs/b1k/orbslam3-smoke"

   python scripts/runtime/orbslam3/record_manifest.py \
     --runtime-dir "$MOBILERUA_WORKSPACE/runtimes/orbslam3" \
     --report "$MOBILERUA_WORKSPACE/outputs/b1k/orbslam3-smoke/smoke.json"
   ```
   Then copy [`configs/b1k/deployment.example.yaml`](configs/b1k/deployment.example.yaml) to `configs/b1k/deployment.local.yaml`, run GPU validation, and verify pre-flight readiness:
   ```bash
   python -m mobilerua.runtime.b1k.cli validate \
     --config configs/b1k/deployment.local.yaml \
     --run "$MOBILERUA_WORKSPACE/outputs/b1k/gpu-validation" \
     --force

   python scripts/evaluation/b1k/reproduce.py check \
     --site configs/b1k/deployment.local.yaml
   ```

### 3. RobotAgentBench (`rab`) Simulator & SAM3 Server

1. **Clone pinned RobotAgentBench and stage runtime assets**:
   ```bash
   git clone https://github.com/AetherLabsAI/RobotAgentBench.git "$MOBILERUA_WORKSPACE/simulators/robot-agent-bench"
   git -C "$MOBILERUA_WORKSPACE/simulators/robot-agent-bench" checkout fa207f52d8da139f591f9dc590eb002c58f72383
   ```
   Ensure `$MOBILERUA_WORKSPACE/envs/robot-agent-bench` contains `sim/Assets-0.1.7`, `sim/SavedConfigurations-0.2.17/release.json`, `sim/.venv/bin/python`, and `sim/python311/bin/python`.
   Re-run CPU tests with full native RAB replay enabled:
   ```bash
   RAB_SIMULATOR_SOURCE="$MOBILERUA_WORKSPACE/simulators/robot-agent-bench" pytest -q tests
   ```

2. **Configure SAM3 and site YAML**:
   Place `sam3.pt` at `$MOBILERUA_WORKSPACE/checkpoints/sam3.pt` and copy [`configs/rab/deployment.example.yaml`](configs/rab/deployment.example.yaml) to `configs/rab/deployment.local.yaml`:
   ```bash
   python -m mobilerua.perception.rab.sam3_server \
     --source-root "$MOBILERUA_WORKSPACE" \
     --checkpoint "$MOBILERUA_WORKSPACE/checkpoints/sam3.pt" \
     --log-dir "$MOBILERUA_WORKSPACE/outputs/rab/sam3-logs" \
     --host 127.0.0.1 --port 8123
   export RAB_SAM3_URL=http://127.0.0.1:8123
   ```

---

## Repository Structure

```text
MobileRUA/
├── assets/              # Framework overview teaser figure
├── mobilerua/
│   ├── core/            # Environment registry, contracts, interfaces, provenance
│   ├── config/          # Benchmark configuration loaders and workspace path resolution
│   ├── commands/        # Literal primitive parsers, validators, sandboxed cell runtime
│   ├── robots/          # First-party R1 Pro (tools/control/geometry) & AgiBot G1 models
│   ├── manipulation/    # B1K R1ProControl and RAB manipulation execution
│   ├── perception/      # Affordance overlays, ORB-SLAM3 odometry, mapping, SAM3 server/client
│   ├── planning/        # cuRobo planners, base navigation/MPC, RAB kinematic planners
│   ├── envs/            # B1K PrimitivePolicy/backend, RAB executor, task specs
│   ├── policies/        # Codex App Server harnesses, prompts, filesystem sandboxes, skills
│   ├── runtime/         # Evaluation CLIs, episode runners, simulation task launchers
│   ├── sim/             # B1K & RAB simulator workers and compatibility bindings
│   ├── transport/       # Atomic file queues, IPC, single-flight RPC
│   └── evaluation/      # Replay, prompt parity, GPU validation & gate verification
├── configs/             # B1K & RAB evaluation profiles, planner configs, prompts, examples
├── scripts/             # B1K & RAB evaluation, replay, and prompt-parity entrypoints
├── docs/                # Architecture overview and benchmark setup/run guides
├── LICENSES/            # Third-party license texts and attribution notices
└── tests/               # Offline CPU unit, contract, parity, and replay test suite
```

## Guides & Documentation

- [Architecture Overview](docs/guides/architecture.md)
- [BEHAVIOR-1K (B1K) Setup & Evaluation Guide](docs/guides/b1k.md)
- [RobotAgentBench (RAB) Setup & Evaluation Guide](docs/guides/rab.md)

## Citation

If you find MobileRUA useful in your research, please consider citing:

```bibtex
@misc{song2026mobilerua,
  title={MobileRUA: An Agent Framework for Household Mobile Manipulation},
  author={Zetian Song and Yijin Wang and Qize Yu and Yue Chen and Minghua He and Wenxuan Song and Hongming Chen and Yan Qin and Lianrui Fan and Haocheng Tang and Lihui Niu and Shiyu Huang and Haoang Li and Ping Luo and Jiaqi Zhang and Siwei Ma and Wen Gao},
  year={2026},
  eprint={2612.14377},
  archivePrefix={arXiv},
  primaryClass={cs.RO},
  url={https://arxiv.org/abs/2612.14377},
}
```

## Acknowledgements

MobileRUA builds upon open-source simulation benchmarks, motion planners, and vision toolkits from the robotics community, including [BEHAVIOR-1K](https://github.com/StanfordVL/BEHAVIOR-1K), [RobotAgentBench](https://github.com/AetherLabsAI/RobotAgentBench), cuRobo, ORB-SLAM3, [SAM3](https://github.com/facebookresearch/sam3), and Apache-2.0 cell/kinematics utilities from PyRUA-Lean.

## Third-Party Notices & License

MobileRUA is released under the [MIT License](LICENSE). See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and [`CONTRIBUTING.md`](CONTRIBUTING.md) for third-party notices and contribution guidelines.
