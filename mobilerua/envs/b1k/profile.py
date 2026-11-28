"""B1K physical defaults and repository-relative resource declarations."""
BENCHMARK = 'b1k'
CONTROL_HZ = 30
CONTROL_INTERVAL_STEPS = 1
# Finger roots are 23.11 mm behind the generated EEF origin along EEF +z.
# The default grasp centre is 10 mm forward of those roots, between the fingers.
TCP_OFFSET_EEF_M = -0.01311
WAYPOINT_POSITION_TOLERANCE_M = .025
WAYPOINT_ORIENTATION_TOLERANCE_RAD = .08
ROBOT_URDF = 'mobilerua/robots/r1_pro/assets/profile/assets/models/r1pro/urdf/r1pro_8dof_hf250.urdf'
CUROBO_WORKER = 'mobilerua.planning.b1k.curobo_process'
TASK_CATALOG = 'configs/b1k/task_catalog.json'
TASK_DESCRIPTIONS = 'mobilerua/envs/b1k/tasks/descriptions'
