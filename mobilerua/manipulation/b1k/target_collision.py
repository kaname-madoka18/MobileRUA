"""Request-scoped world-collision exclusion around a fixed map goal."""
import math

DEFAULT_RADIUS_M = .30


def exclusion_radius(value):
    radius = float(value)
    if isinstance(value, bool) or not math.isfinite(radius) or not 0. <= radius <= DEFAULT_RADIUS_M:
        raise ValueError('collision_exclusion_radius must be 0..0.30 metres')
    return radius


def mask_world_cost(state, cost, exclusion, *, swept=False):
    """Exempt complete robot spheres inside the fixed target region.

    The map goal remains fixed across every trajectory sample.
    Spheres crossing the boundary retain their complete native world cost.
    Self collision, joint bounds and the observed map are untouched.
    """
    if exclusion is None:
        return cost
    import torch
    spheres = state.robot_spheres
    center = torch.as_tensor(exclusion['center'], device=spheres.device, dtype=spheres.dtype)
    distance = torch.linalg.vector_norm(spheres[..., :3] - center, dim=-1)
    inside = (spheres[..., 3] > 0.) & (distance + spheres[..., 3] <= exclusion['radius'])
    if swept and inside.shape[-2] > 1:
        # A swept query spanning the boundary must retain its native cost.
        inside = torch.cat((inside[..., :1, :], inside[..., 1:, :] & inside[..., :-1, :]), dim=-2)
    return torch.where(inside, torch.zeros_like(cost), cost)
