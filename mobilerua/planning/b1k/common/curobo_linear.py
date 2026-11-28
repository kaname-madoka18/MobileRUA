"""A native Cartesian line cost without an intermediate-path acceptance gate."""


def linear_pose_criteria(start, target, *, position_projector=None, orientation_free=False):
    import torch
    from curobo._src.cost.tool_pose_criteria import ToolPoseCriteria, PoseErrorFrame
    from curobo._src.types.device_cfg import DeviceCfg

    start = start.reshape(-1, 3)[0]
    target = torch.as_tensor(target, device=start.device, dtype=start.dtype)
    delta = target - start
    norm = torch.linalg.vector_norm(delta)
    unit = torch.where(norm > 0,
        delta / norm.clamp_min(torch.finfo(delta.dtype).tiny), torch.zeros_like(delta))
    identity = torch.eye(3, device=start.device, dtype=start.dtype)
    # With a zero-length displacement this becomes a stay-at-position cost.
    # Along a nonzero line only perpendicular displacement has a path cost.
    projector = identity - unit[:, None] * unit[None, :]
    return ToolPoseCriteria(
        terminal_position_projector=position_projector,
        terminal_rotation_projector=torch.zeros_like(identity) if orientation_free else identity,
        path_position_projector=projector,
        path_position_axis_scale=torch.ones(3, device=start.device, dtype=start.dtype),
        path_rotation_projector=torch.zeros_like(identity),
        enforce_path_tolerance=False,
        error_frame=PoseErrorFrame.WORLD,
        device_cfg=DeviceCfg(device=start.device, dtype=start.dtype))
