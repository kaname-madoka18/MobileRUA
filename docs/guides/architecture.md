# MobileRUA Architecture

MobileRUA organizes observation-driven mobile manipulation around explicit contracts between frozen foundation models, deterministic whole-body/embodiment controllers, and external simulator runtimes.

## Design Principles

1. **First-Party Embodiment Stack**: All Galaxea R1 Pro (8-DOF arm + 4-DOF torso + omnidirectional base + force-controlled fingers) and AgiBot G1 (22-DOF mobile bimanual) kinematics, geometry, and primitive tools live directly under `mobilerua/robots/`.
2. **Literal Primitive Interface**: High-level policies interact exclusively through typed, bounded primitive calls evaluated over synchronized public observations (`head` / wrist RGB or RGB-D, proprioception, and online or benchmark-provided mapping/localization), rather than privileged simulator state or code generation.
3. **Zero-Model Reproducibility**: Every rollout archives exact prompt text, image hashes, public state snapshots, primitive sequences, and native action trajectories so CPU offline audits and simulator replays can verify parity without spending model tokens.
4. **Light Core Imports**: Importing top-level `mobilerua` does not eagerly import `PyYAML`, `pydantic`, `numpy`, or simulator packages, allowing thin runtime workers and isolated Python virtual environments to bind only the subsystems they execute.

## Package Layout

```text
mobilerua/
├── core/            # Environment registry, interfaces, provenance, and light contracts
├── config/          # Benchmark configuration loaders, workspace path resolution, and defaults
├── commands/        # Literal primitive parsers and validators (b1k, rab)
├── robots/          # First-party robot stacks (r1_pro tools/control/geometry, agibot_g1)
├── manipulation/    # B1K R1ProControl and RAB manipulation planners
├── perception/      # Affordance overlays, ORB-SLAM3 RGB-D odometry, voxel mapping, SAM3 client/server
├── planning/        # cuRobo manipulation/navigation adapters and RAB kinematic planners
├── envs/            # B1K PrimitivePolicy/backend, RAB executor, task instructions & BDDL metadata
├── policies/        # Codex App Server runners, prompt templates, filesystem sandboxes, skills
├── runtime/         # Evaluation runners, CLI orchestrators, worker launchers, resource cleanup
├── sim/             # B1K Isaac/OmniGibson workers & RAB broker/native workers
├── transport/       # Atomic JSON/binary IPC, single-flight RPC, file queues
└── evaluation/      # Offline deterministic replay, prompt parity auditors, GPU validation gates
```
