"""R1Pro binding for the shared native manipulation solver pipeline."""
from mobilerua.planning.b1k.common.curobo_manipulation import native_arm_plan as _native_arm_plan
import mobilerua.planning.b1k.curobo_robot as robot
from mobilerua.planning.b1k import NATIVE_PLANNING_MAX_ATTEMPTS


class R1ProManipulationBinding:
    planning_max_attempts = NATIVE_PLANNING_MAX_ATTEMPTS
    arm_joints = robot.ARM_JOINTS
    active_joints = robot.MANIPULATION_ACTIVE_JOINTS
    locked_joints = robot.MANIPULATION_LOCKED_JOINTS
    joint_vector = staticmethod(robot.joint_vector)
    joint_velocity_vector = staticmethod(robot.joint_velocity_vector)
    active_trajectory = staticmethod(robot.active_trajectory)

    def request_context(self, request):
        arm = request['arm']
        if arm not in robot.ARM_JOINTS:
            raise ValueError('Invalid manipulation arm')
        whole = (False if request.get('primitive_name') in ('move_to','move_delta')
                 else bool(request.get('whole_body', True)))
        pad = bool(request.get('fingertip', False))
        joint_goal = request.get('goal_joints') is not None or request.get('joint_targets') is not None
        reach = whole and not joint_goal and request.get('tool_frame') is None
        profile = arm + ('_reach' if reach else '_whole' if whole else '_single') + ('_pad' if pad else '')
        names = list(robot.MANIPULATION_JOINTS if whole else robot.ARM_JOINTS[arm])
        frame = arm + ('_finger_pad' if pad else '_tcp')
        if request.get('tool_frame') is not None:
            if request['tool_frame'] != 'torso_link4' or not whole:
                raise ValueError('Unsupported native tool frame')
            profile, frame = 'torso_whole', 'torso_link4'
        self.active_joints = robot.reach_active_joints(arm) if reach else robot.MANIPULATION_ACTIVE_JOINTS
        self.locked_joints = tuple(n for n in robot.MANIPULATION_JOINTS if n not in self.active_joints)
        self.reach = reach
        return arm, whole, names, profile, frame

    def planning_scope(self, whole):
        if not whole:
            return 'selected_arm_7dof'
        return 'fixed_base_pitch_selected_arm_10dof' if self.reach else 'fixed_base_pitch_arms_17dof'

    @staticmethod
    def configure_collision(engine, planner, current, request):
        if request.get('primitive_name') in ('move_to','move_delta'):
            planner.scene_collision_checker.load_constraint_model()
            return None
        return engine.start_collision_exclusion.configure(planner, current, request)

    @staticmethod
    def configure_self_recovery(planner,current,request):
        if request.get('primitive_name') in ('move_to','move_delta'):
            return None
        from mobilerua.planning.b1k.common.curobo_self_recovery import configure_start_self_recovery
        return configure_start_self_recovery(planner,current,
            enabled=not request.get('collision_cost_only',False))


class R1ProJointStateBinding(R1ProManipulationBinding):
    """Optimize only the requested joints, including torso yaw when requested."""
    def __init__(self, request):
        from mobilerua.robots.r1_pro.joint_state import positions_request, joint_profile, profile_joints
        positions = positions_request(request.get('joint_targets'))
        self.profile = joint_profile(positions)
        self.active_joints = profile_joints(self.profile)
        self.locked_joints = tuple(n for n in robot.MANIPULATION_JOINTS if n not in self.active_joints)

    def request_context(self, request):
        if request.get('whole_body', True) is not True:
            raise ValueError('Named joint goals require the fixed-base body trajectory format')
        return 'left', True, list(robot.MANIPULATION_JOINTS), self.profile, 'left_tcp'

    @staticmethod
    def planning_scope(whole):
        return 'fixed_base_named_joint_goal'


def native_arm_plan(engine, request):
    if request.get('primitive_name') in ('move_to','move_delta'):
        request=dict(request,whole_body=False)
        if request.get('ignore_collisions',False):
            from mobilerua.planning.b1k.curobo_waypoints import plan_linear_move
            return plan_linear_move(engine,request)
    request=dict(request,collision_cost_only=bool(request.get('joint_state',False)
        or (request.get('review_proposal')
            and request.get('primitive_name') not in ('move_to','move_delta','move_waypoints')
            and request.get('collision_cost_only',False))))
    named = request.get('joint_state') or request.get('named_joint_goal')
    binding = R1ProJointStateBinding(request) if named else R1ProManipulationBinding()
    result = _native_arm_plan(engine, request, binding=binding)
    result['target_collision_exclusion']=engine.target_collision_exclusion.report
    if request.get('whole_body',True) is False:
        result['collision_scope']=dict(world='selected_arm',
            self_collision='pairs_involving_selected_arm',arm=request['arm'])
    return result
