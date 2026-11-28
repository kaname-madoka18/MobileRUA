# Third-Party Notices

MobileRUA incorporates or integrates interfaces with the following third-party projects and assets:

- **PyRUA-Lean**: Sandboxed cell execution runtime (`mobilerua/commands/b1k/cell_runtime/`), RAB bounded DLS-IK/kinematics (`mobilerua/manipulation/rab/`), and silhouette/SAM3 geometry utilities (`mobilerua/perception/rab/`) licensed under Apache-2.0 (see [LICENSES/Apache-2.0.txt](LICENSES/Apache-2.0.txt) and [LICENSES/PyRUA-Lean.NOTICE](LICENSES/PyRUA-Lean.NOTICE)).
- **BEHAVIOR-1K (`v3.9.1`)** and **OmniGibson**: External physics & rendering benchmark simulator for B1K tasks.
- **RobotAgentBench (`fa207f52`)**: External benchmark simulator, saved initial scenes, and AgiBot G1 model definitions (`mobilerua/robots/agibot_g1/assets/LICENSE.RobotAgentBench`).
- **cuRobo**, **ORB-SLAM3**, and **SAM3**: External CUDA motion planning, RGB-D visual SLAM, and zero-shot segmentation runtimes referenced via explicit site configuration.
