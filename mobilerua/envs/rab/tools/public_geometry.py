"""The shared allowlist of observation-only RAB geometry tools."""


def dispatch(executor, name, arguments):
    if name in ('control_spec','preview_joints','preview_motion','preview_navigation'):
        from mobilerua.envs.rab.tools.control import ControlTools
        return getattr(ControlTools(executor),name)(**arguments)
    if name in ('interaction_intent', 'preview_interaction'):
        from mobilerua.manipulation.rab.interaction import InteractionTools
        helper = InteractionTools(executor)
        return (helper.intent if name == 'interaction_intent' else helper.preview)(**arguments)
    if name in ('back_project', 'segment', 'support_plane', 'locate'):
        return getattr(executor.geometry, name)(**arguments)
    from mobilerua.manipulation.rab.grasp import GraspTools
    methods = dict(gripper_pose='gripper_pose', triangulate='triangulate',
                   preview_grasp='preview', verify_grasp='verify', verify_release='verify_release',
                    inspect_grasp='inspect_grasp',record_grasp_reference='record_reference')
    if name not in methods:
        raise ValueError('Unknown public geometry tool')
    return getattr(GraspTools(executor), methods[name])(**arguments)
