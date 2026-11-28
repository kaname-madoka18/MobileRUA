"""A soft preference to face the velocity of a planar trajectory."""
from __future__ import annotations

import math

import torch


def forward_motion_scale(distance, *, arrival_distance, full_distance):
    """Smoothly release a travel preference for the final pose correction."""
    progress = max(0., min(1., (float(distance)-arrival_distance)/
                            (full_distance-arrival_distance)))
    return progress*progress*(3.-2.*progress)


def native_direction_scale(route):
    """Yield locally when the native prefix needs sideways or reverse travel."""
    for start, end in zip(route[:-1], route[1:]):
        dx, dy = float(end[0]-start[0]), float(end[1]-start[1])
        distance = math.hypot(dx, dy)
        if distance > 1e-8:
            yaw = float(start[2]) + .5*math.atan2(
                math.sin(float(end[2]-start[2])), math.cos(float(end[2]-start[2])))
            alignment = (dx*math.cos(yaw)+dy*math.sin(yaw))/distance
            return max(0., min(1., alignment))**2
    return 0.


class ForwardMotionPreference:
    """Rank moving samples by heading error, leaving stationary turns free.

    Velocity is expressed in map axes, like the native navigation joints.
    Weighting by squared speed removes an arbitrary direction at rest and
    permits sideways/reverse escape when the native collision constraints
    require it. This cost never supplies a feasibility/convergence criterion.
    """

    def __init__(self, planar_joint_indices, *, weight=1000.):
        self.indices = tuple(planar_joint_indices)
        self.weight = float(weight)
        if not math.isfinite(self.weight) or self.weight < 0:
            raise ValueError('Forward preference weight must be finite and nonnegative')
        self.base_weight = self.weight
        self.evaluations = self.gradient_evaluations = 0

    def cost(self, positions, velocities):
        vx, vy = (velocities[..., index] for index in self.indices[:2])
        speed2 = vx.square() + vy.square()
        moving = speed2 > 1e-12
        # atan2(0, 0) has undefined derivatives even if multiplied by zero.
        direction = torch.atan2(torch.where(moving, vy, torch.zeros_like(vy)),
                                torch.where(moving, vx, torch.ones_like(vx)))
        difference = positions[..., self.indices[2]] - direction
        error = torch.atan2(torch.sin(difference), torch.cos(difference))
        return (self.weight * speed2 * error.square()).unsqueeze(-1)

    def report(self):
        return dict(weight=self.weight, base_weight=self.base_weight, enabled=self.weight > 0,
                    objective='speed_squared_times_wrapped_heading_error_squared',
                    acceptance_constraint=False, stationary_turns_penalized=False,
                    evaluations=self.evaluations,
                    gradient_evaluations=self.gradient_evaluations)
