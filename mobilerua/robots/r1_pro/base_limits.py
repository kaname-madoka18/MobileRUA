"""Base velocity limits in metres/second and radians/second.

The official R1Pro HolonomicBaseJointController maps unit input to .75 m/s
on each planar axis and 1 rad/s in yaw. Use .75 as the planar norm limit,
so every heading fits the native per-axis limits.
"""
import math


BASE_LINEAR_SPEED = .75
BASE_YAW_RATE = 1.
RETREAT_MAX_DISTANCE = 1.
# Leave 20% command headroom for measured servo error and float32 spline
# reconstruction. Do not alter measured qdot or the native state limits.
BASE_COMMAND_MARGIN = .20


def navigation_limits(config=None):
    config = config or {}
    linear = float(config.get('navigation_max_speed_m_s', BASE_LINEAR_SPEED))
    angular = float(config.get('navigation_max_yaw_rate_rad_s', BASE_YAW_RATE))
    if (not math.isfinite(linear) or not 0 < linear <= BASE_LINEAR_SPEED
            or not math.isfinite(angular) or not 0 < angular <= BASE_YAW_RATE):
        raise ValueError('Navigation speeds must be positive and within native base limits')
    return linear, angular
