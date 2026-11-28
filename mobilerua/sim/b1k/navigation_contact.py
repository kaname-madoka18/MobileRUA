"""A restricted physical-contact receipt for navigation stopping only.

Object handles and contact identities stay inside the simulator. No geometry,
world poses, object identities or contact points are returned to the policy.
"""
from __future__ import annotations


def unexpected_contacts(pairs, robot_paths, wheel_paths, floor_paths, held_paths):
    """Filter internal carried-assembly contacts and wheel/ground support."""
    assembly = set(robot_paths) | set(held_paths)
    for first, second in pairs:
        if first in assembly and second in assembly:
            continue
        if second in assembly:
            first, second = second, first
        if first not in assembly:
            continue
        floor = second in floor_paths or second.startswith('/World/ground_plane/') or second == '/World/ground_plane'
        if first in wheel_paths and floor:
            continue
        return True
    return False


class NavigationContactSensor:
    def __init__(self, robot, contact_api=None):
        self.robot = robot
        self.contact_api = contact_api

    def sample(self, holding_flags=(False, False)):
        try:
            api = self.contact_api
            if api is None:
                from omnigibson.utils.usd_utils import RigidContactAPI
                api = RigidContactAPI
            robot = self.robot
            scene = robot.scene
            # Missing physics tensors must not be reported as verified clear.
            if scene.idx not in api._CONTACT_MATRIX:
                return dict(available=False, collision=False)
            own = set(robot.link_prim_paths)
            rows = api._PATH_TO_ROW_IDX.get(scene.idx, {})
            query = own.intersection(rows)
            if not query:
                return dict(available=False, collision=False)
            wheels = {link.prim_path for name, link in robot.links.items()
                      if name.startswith(('wheel_motor_link', 'wheel_link', 'caster'))}
            floors = {path for obj in scene.objects if getattr(obj, 'category', None) == 'floors'
                      for path in obj.link_prim_paths}
            pairs = set(api.get_contact_pairs(scene_idx=scene.idx, query_set=query,
                with_set=None, current_only=False))
            held = set()
            for arm, obj in getattr(robot, '_ag_obj_in_hand', {}).items():
                if obj is None:
                    continue
                params = getattr(robot, '_ag_obj_constraint_params', {}).get(arm) or {}
                target = params.get('target_link_name')
                # A grasped articulated handle must not make the cabinet's
                # fixed floor-supported base part of the carried assembly.
                held.update([obj.links[target].prim_path] if target in obj.links else obj.link_prim_paths)
            # Friction grasps may not have an assisted-grasp attachment. Only
            # a public confirmed holding state plus bilateral physical finger
            # contact can identify their normal carried-assembly contacts.
            for index, arm in enumerate(robot.arm_names):
                if index >= len(holding_flags) or not bool(holding_flags[index]):
                    continue
                finger_paths = [link.prim_path for link in robot.finger_links[arm]]
                touched = [{b if a == finger else a for a, b in pairs if finger in (a, b)} - own
                           for finger in finger_paths]
                if len(touched) >= 2:
                    held.update(set.intersection(*touched))
            held_query = held.intersection(rows)
            if held_query:
                pairs.update(api.get_contact_pairs(scene_idx=scene.idx, query_set=held_query,
                    with_set=None, current_only=False))
            return dict(available=True,
                collision=unexpected_contacts(pairs, own, wheels, floors, held))
        except (AttributeError, KeyError, RuntimeError, ValueError, IndexError, AssertionError):
            return dict(available=False, collision=False)
