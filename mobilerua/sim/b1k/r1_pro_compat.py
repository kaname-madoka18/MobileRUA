"""Exact simulator compatibility hooks from the pinned RoboHarness launcher."""
import functools
import os

_SYNCHRONOUS_RENDER_ARGS = (
    "--/app/asyncRendering=false",
    "--/app/asyncRenderingLowLatency=false",
    "--/omni/replicator/asyncRendering=false",
    # Emergency workers increase cross-thread fiber resumption and reproduce
    # the BaseMutex ownership crash. The normal worker pool remains large
    # enough for Replicator's render graph to initialize.
    "--/plugins/carb.tasking.plugin/stuckCheckSeconds=0",
    # These settings disable extension and MDL reload only. OmniClient still
    # installs texture watches: a byte-identical JPEG mtime change reproduced
    # the carb.assets mutex abort on 2026-09-30. main() additionally applies
    # the exact-binary native subscription workaround before Kit startup.
    "--/app/extensions/fsWatcherEnabled=false",
    "--/app/material/disableMdlReload=true",
)

def evaluator_extra_args(limit: int | None = None) -> list[str]:
    args = list(_SYNCHRONOUS_RENDER_ARGS)
    # ``limit_cpu_threads`` is consumed by Isaac Sim's SimulationApp.  It
    # appends both Carbonite ``threadCount`` and omni.tbb's
    # ``maxThreadCount`` exactly once during _start_app; adding either here
    # would produce duplicate command-line settings whose precedence depends
    # on Kit version.  Keep this helper limited to settings not synthesized by
    # SimulationApp itself.
    use_omni_job = os.environ.get(
        "BEHAVIOR_EVAL_TEST_USE_OMNI_JOB",
        "0",
    )
    if use_omni_job not in {"0", "1"}:
        raise ValueError("BEHAVIOR_EVAL_TEST_USE_OMNI_JOB must be 0 or 1")
    args.append(
        "--/plugins/carb.tasking.plugin/useOmniJob="
        + ("true" if use_omni_job == "1" else "false")
    )
    return args


def install_prepared_usd_cache(usd_object_cls) -> bool:
    """Avoid decrypting/exporting the same object again in prebuild + load."""

    original = usd_object_cls._prepare_to_load
    if getattr(original, "_eval_test_prepared_usd_cache", False):
        return False

    @functools.wraps(original)
    def cached_prepare(obj, *args, **kwargs):
        cached = getattr(obj, "_eval_test_prepared_usd_path", None)
        if cached and os.path.isfile(cached):
            return cached
        prepared = original(obj, *args, **kwargs)
        obj._eval_test_prepared_usd_path = prepared
        return prepared

    cached_prepare._eval_test_prepared_usd_cache = True
    usd_object_cls._prepare_to_load = cached_prepare
    return True


def install_effort_gripper_no_op_compat(
    controller_cls,
    compute_backend,
) -> bool:
    """Provide the neutral goal omitted by stock v3.9.1 effort grippers."""

    original_goal = controller_cls.compute_no_op_goal
    if getattr(original_goal, "_eval_test_effort_no_op_compat", False):
        return False

    original_command = controller_cls._compute_no_op_command

    @functools.wraps(original_goal)
    def compatible_goal(controller, controller_idx):
        if controller._mode != "binary" and controller._motor_type == "effort":
            return {"target": compute_backend.zeros(controller.command_dim)}
        return original_goal(controller, controller_idx)

    @functools.wraps(original_command)
    def compatible_command(controller, controller_idx):
        if controller._mode != "binary" and controller._motor_type == "effort":
            return compute_backend.zeros(controller.command_dim)
        return original_command(controller, controller_idx)

    compatible_goal._eval_test_effort_no_op_compat = True
    compatible_command._eval_test_effort_no_op_compat = True
    controller_cls.compute_no_op_goal = compatible_goal
    controller_cls._compute_no_op_command = compatible_command
    return True


def install_eager_assisted_grasp_quat2mat(transform_utils_module) -> bool:
    """Avoid a first-grasp TorchInductor compile without changing the math."""

    current = transform_utils_module.quat2mat
    if getattr(current, "_eval_test_eager_assisted_grasp", False):
        return False
    eager = getattr(current, "_torchdynamo_orig_callable", None)
    if not callable(eager):
        return False
    eager._eval_test_eager_assisted_grasp = True
    transform_utils_module.quat2mat = eager
    return True
