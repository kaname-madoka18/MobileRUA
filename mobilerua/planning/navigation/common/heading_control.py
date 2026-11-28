"""Heading preferences and exact planar rollout over public estimated poses."""
from __future__ import annotations

import math
import numpy as np


HEADING_MODES = ('auto', 'forward', 'reverse', 'keep_heading')


def wrap_angle(value):
    return math.atan2(math.sin(value), math.cos(value))


def rollout_twist(pose, velocity, duration, *, translation_step=.02, angular_step=.03):
    """Sample a constant body-frame (vx, vy, wz), including its curved XY path.

    Yaw stays unwrapped between samples. The sinc expression is continuous at
    zero angular velocity and integrates sideways and reverse motion equally.
    """
    pose, velocity = np.asarray(pose, float), np.asarray(velocity, float)
    if (pose.shape != (3,) or velocity.shape != (3,)
            or not np.isfinite(pose).all() or not np.isfinite(velocity).all()
            or not np.isfinite([duration, translation_step, angular_step]).all()
            or min(duration, translation_step, angular_step) <= 0):
        raise ValueError('Expected finite planar pose/twist and positive rollout parameters')
    samples = max(1, math.ceil(np.linalg.norm(velocity[:2])*duration/translation_step),
                  math.ceil(abs(velocity[2])*duration/angular_step))
    times = np.linspace(0., duration, samples+1)
    half = velocity[2]*times/2
    cs, sn = np.cos(pose[2]+half), np.sin(pose[2]+half)
    scale = times*np.sinc(half/np.pi)
    xy = pose[:2] + scale[:, None]*np.column_stack((
        cs*velocity[0]-sn*velocity[1], sn*velocity[0]+cs*velocity[1]))
    return np.column_stack((xy, pose[2]+velocity[2]*times))


class HeadingPreference:
    """Prefer forward travel; reverse and held-heading moves remain explicit."""
    def __init__(self, *, max_yaw_rate=.18, yaw_gain=.8, yaw_acceleration=.6,
                 smoothing_seconds=.3, short_move_metres=.25,
                 final_heading_metres=.5):
        values = [max_yaw_rate, yaw_gain, yaw_acceleration, smoothing_seconds,
                  short_move_metres, final_heading_metres]
        if not np.isfinite(values).all() or min(values) <= 0:
            raise ValueError('Heading parameters must be finite and positive')
        self.max_yaw_rate, self.yaw_gain = float(max_yaw_rate), float(yaw_gain)
        self.yaw_acceleration = float(yaw_acceleration)
        self.smoothing_seconds = float(smoothing_seconds)
        self.short_move_metres, self.final_heading_metres = float(short_move_metres), float(final_heading_metres)
        self.reset()

    def reset(self):
        self.direction = None
        self.path_yaw = self.hold_yaw = None
        self.short_move = None
        self.previous_omega = 0.

    def step(self, *, path_yaw, yaw, remaining, dt, mode='auto', goal_yaw=None):
        if (mode not in HEADING_MODES or not np.isfinite([path_yaw, yaw, remaining, dt]).all()
                or remaining < 0 or dt < 0 or (goal_yaw is not None and not np.isfinite(goal_yaw))):
            raise ValueError('Invalid heading preference input')
        if self.path_yaw is None:
            self.path_yaw, self.hold_yaw = float(path_yaw), float(yaw)
            # Latch at command start: a long trip does not become a new short
            # sideways move each time it approaches the destination.
            self.short_move = remaining <= self.short_move_metres
        else:
            gain = -math.expm1(-dt/self.smoothing_seconds)
            self.path_yaw = wrap_angle(self.path_yaw + gain*wrap_angle(path_yaw-self.path_yaw))

        # A rearward path is a reason to turn, never an automatic preference
        # for reverse travel. Body-frame reverse/sideways motion is still
        # available for short corrections and deliberate held-heading moves.
        self.direction = 'reverse' if mode == 'reverse' else 'forward'

        hold = mode == 'keep_heading' or (mode == 'auto' and self.short_move and goal_yaw is None)
        target = self.hold_yaw if hold else self.path_yaw + (math.pi if self.direction == 'reverse' else 0.)
        source = 'keep_heading' if mode == 'keep_heading' else ('short_move' if hold else 'path')
        final_weight = 0.
        if goal_yaw is not None and not hold:
            final_weight = float(np.clip((self.final_heading_metres-remaining)/
                                        (self.final_heading_metres*.6), 0., 1.))
            target += final_weight*wrap_angle(goal_yaw-target)
            if final_weight > 0:
                source = 'final_heading'
        error = wrap_angle(target-yaw)
        wanted = 0. if abs(error) < .015 else float(np.clip(self.yaw_gain*error,
                                                        -self.max_yaw_rate, self.max_yaw_rate))
        omega = self.previous_omega + float(np.clip(wanted-self.previous_omega,
                                                  -self.yaw_acceleration*dt, self.yaw_acceleration*dt))
        self.previous_omega = omega
        # Keep full omnidirectional translation for a deliberate short/held-yaw
        # adjustment. Longer travel slows while aligning its preferred heading.
        speed_scale = 1. if hold else float(np.clip((math.radians(60)-abs(error))/math.radians(40), 0., 1.))
        return dict(heading_mode=mode, drive_direction=self.direction, heading_source=source,
                    target_yaw_rad=wrap_angle(target), heading_error_rad=error,
                    filtered_path_yaw_rad=self.path_yaw, final_heading_weight=final_weight,
                    heading_speed_scale=speed_scale, yaw_rate=omega,
                    pending_drive_direction=None,pending_switch_seconds=0.)
