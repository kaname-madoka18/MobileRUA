"""B1K public robot and state contract."""
from dataclasses import dataclass, asdict
from types import SimpleNamespace
import math
import mobilerua.commands.b1k as primitives
from mobilerua.commands.b1k.cell_runtime.robot_base import RobotBase
from mobilerua.commands.b1k.vectors import vector, recovery_direction
from mobilerua.robots.r1_pro.base_limits import RETREAT_MAX_DISTANCE

@dataclass(frozen=True)
class ArmState:
    joints: tuple
    tcp_pos: tuple
    eef_pos: tuple
    approach: tuple
    opening: float
    width_m: float
    holding: bool
    shoulder_pos: tuple = None
    finger_pad_pos: tuple = None
    grasp_center_pos: tuple = None


@dataclass(frozen=True)
class State:
    step: int
    task: str
    base_pose: tuple
    trunk: tuple
    left: ArmState
    right: ArmState
    tracking_status: str
    torso_status: dict
    payload_status: dict = None
    torso_height_m: float = None
    torso_pitch_degrees: float = None
    roboharness: dict = None


class BehaviorRobot(RobotBase):
    """R1Pro: map metres, x forward/y left/z up in base frame.

    Default targets use the ORB map, never simulator world truth. Image pixels
    use row,col. The public effort primitives are open_gripper/close_gripper. holding is a contact estimate:
    visually verify a lift. Every motion returns feedback; it never ends a task.
    """
    NAME = 'behavior_r1pro'
    CLOSE, OPEN, KEEP = 1, -1, 0
    CAMERAS = ('head', 'left_wrist', 'right_wrist', 'semantic_map')
    IMAGE_ARTIFACTS = {(c, 'high'): c+'.png' for c in CAMERAS}
    ON_MOTION_IMAGES = ('head.png', 'semantic_map.png')
    ABSENT_MEMBERS = frozenset({'done', 'world_map'})
    RESULT_TYPES = (State, ArmState)
    SUMMARY_KEYS = RobotBase.SUMMARY_KEYS + ('reached','status','reason','target_xyz','final_xyz','dist_to_target_m',
        'actual_height_m','requested_height_m','target_height_m','requested_xy','resolved_xy',
        'upward_m','actual_upward_m','workspace_saturated',
        'actual_pitch_degrees','target_pitch_degrees','trajectory_authority',
        'goal_adjustment','final_pose','distance_to_requested_m','distance_to_resolved_m',
        'requested_joint_positions','actual_joint_positions','max_joint_error_rad',
        'target_constraints',
        'execution_mode','settle_steps','planned_duration_seconds',
        'waypoints_map','visited_waypoints','strict_waypoints')

    def _state_from_envelope(self, envelope):
        s = envelope['state']
        return State(s['step'], s['task'], tuple(s['base_pose']), tuple(s['trunk']),
                     ArmState(**s['left']), ArmState(**s['right']), s['tracking_status'],
                     s.get('torso_status',{}),s.get('payload_status',{}),
                     s.get('torso_height_m'),s.get('torso_pitch_degrees'),s.get('roboharness'))

    def _summary_dict(self):
        return asdict(self.state())

    def _motion(self, name, **kwargs):
        return self._stateful(name, kwargs, lambda p: SimpleNamespace(**p))








    def navigate_to(self, xy, yaw=None, *, keep_heading=False, max_steps=900):
        """Navigate chassis centre to map xy, optional final yaw in radians.

        Locks both arms and all four torso joints at their current measured
        positions immediately. Use set_arm_to_grasp_position explicitly to change posture.
        Uses current 40cm protection/native cuRobo. An interval or blocked
        result returns control for a new observation; it does not fail the task.
        """
        return self._motion('navigate_to', xy=vector(xy, 2), yaw=yaw,
                            keep_heading=bool(keep_heading),max_steps=int(max_steps))

    def navigate_arrow(self, tail, head, *, max_steps=900):
        """Navigate using two pixels on the CURRENT semantic BEV, tail sets position."""
        return self._motion('navigate_arrow', tail=vector(tail, 2), head=vector(head, 2),
                            max_steps=int(max_steps))


    def navigate_waypoints(self, waypoints, *, max_steps=900):
        """Visit every [map x, map y, yaw radians] footprint pose in order.

        Used for navigation fine tuning. No waypoint is skipped or replaced by
        global replanning. Existing 5cm / .04rad arrival and native collision
        constraints apply at each point. A blocked request returns to the agent.
        """
        poses = [vector(point, 3) for point in waypoints]
        if not poses:
            raise ValueError('navigate_waypoints requires at least one pose')
        return self._motion('navigate_waypoints', waypoints=poses, max_steps=int(max_steps))

    def retreat(self, distance=.2, *, direction=(-1.,0.), frame='base', max_steps=300):
        """Recover along any planar direction, at most 1m; backward by default.

        direction=[x,y] is normalized, with distance in metres. In the default
        base frame +x is forward and +y left; map uses the current odometry/ORB
        frame. Direction is latched at the start; heading/body stay fixed.
        Available even before ORB initializes. Keeps current heading/body,
        uses collision avoidance costs without collision vetoes, and never substitutes a global pose.
        Uses the same maximum speed as navigation, with native constraints.
        Use fresh images, then choose an explicit body adjustment after a startup stall.
        """
        distance=float(distance)
        if not math.isfinite(distance) or not 0<distance<=RETREAT_MAX_DISTANCE:raise ValueError('retreat distance must be >0 and <=1m')
        if frame not in ('base','map'):raise ValueError('retreat frame must be base or map')
        return self._motion('retreat',distance=distance,direction=recovery_direction(direction),
                            frame=frame,max_steps=int(max_steps))

    def wait(self, steps=30):
        """Hold posture for native simulation steps, e.g. settling or refreshing tracking."""
        return self._motion('wait', max_steps=int(steps))

    def back_project(self, row, col, camera='head', *, frame='map'):
        """Metric point from same-frame observed depth/K and FK/ORB; row,col pixels.

        Head RGB-D is supported. No scene object identity is returned. A surface
        point is not the object centre: choose approach/closing offsets visually.
        """
        p = self._readonly('back_project', dict(row=int(row), col=int(col), camera=camera, frame=frame))
        return SimpleNamespace(**p)


from mobilerua.commands.b1k.r1_pro_tools import install_methods
install_methods(BehaviorRobot)
