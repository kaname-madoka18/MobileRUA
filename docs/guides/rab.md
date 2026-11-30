# RobotAgentBench (RAB) Guide

MobileRUA supports **AgiBot G1** (`22-DOF` action space at `20 Hz`) across 15 literal primitives using calibrated camera rays, decoupled SAM3 segmentation, bounded DLS-IK trajectory optimization, and shared-GPU native simulation workers.

All paths below follow the canonical workspace layout (`/opt/mobilerua`, `$MOBILERUA_WORKSPACE`) documented in the top-level [README](../../README.md).

## Prerequisites

1. **RobotAgentBench** checkout pinned at `fa207f52d8da139f591f9dc590eb002c58f72383` under `/opt/mobilerua/simulators/robot-agent-bench`.
2. **RobotAgentBench runtime environment & assets** (`Assets-0.1.7`, `SavedConfigurations-0.2.17`) under `/opt/mobilerua/envs/robot-agent-bench` and Python 3.11 runtime at `/opt/mobilerua/envs/behavior-py311`.
3. **Site deployment YAML** copied from `configs/rab/deployment.example.yaml` to gitignored `configs/rab/deployment.local.yaml`.
4. **Decoupled SAM3 HTTP server** (`mobilerua.perception.rab.sam3_server`) backed by `/opt/mobilerua/checkpoints/sam3.pt` for online closed-loop runs.

## Running Evaluations

Start the SAM3 segmentation endpoint on your inference GPU and launch an evaluation task:

```bash
python -m mobilerua.perception.rab.sam3_server \
  --source-root /opt/mobilerua \
  --checkpoint /opt/mobilerua/checkpoints/sam3.pt \
  --log-dir /opt/mobilerua/outputs/rab/sam3-logs \
  --host 127.0.0.1 --port 8123

export RAB_SAM3_URL=http://127.0.0.1:8123

python scripts/evaluation/rab/reproduce.py run \
  --site configs/rab/deployment.local.yaml \
  --task select_snack \
  --saved-episode 12 \
  --sam-endpoint "$RAB_SAM3_URL" \
  --output /opt/mobilerua/outputs/rab/eval-select-snack
```

## Deterministic Replay

Replay a saved reference episode with the native simulator or offline on CPU:

```bash
python scripts/evaluation/rab/reproduce.py replay \
  --site configs/rab/deployment.local.yaml \
  --reference-task /path/to/rab-reference-run \
  --output /opt/mobilerua/outputs/rab/native-replay

python scripts/evaluation/rab/reproduce.py replay-offline \
  --site configs/rab/deployment.local.yaml \
  --reference-task /path/to/rab-reference-run \
  --output /opt/mobilerua/outputs/rab/offline-replay
```
