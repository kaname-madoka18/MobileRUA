"""Forward travel preference through cuRobo's native cost-manager hook."""
from __future__ import annotations

import copy

import torch
from curobo._src.rollout.cost_manager.cost_manager_robot import RobotCostManager
from curobo._src.rollout.cost_manager.cost_manager_robot_cfg import RobotCostManagerCfg

from mobilerua.planning.navigation.common.forward_motion_preference import ForwardMotionPreference
from mobilerua.planning.b1k.curobo_robot import BASE_JOINTS


class NavigationCostManager(RobotCostManager):
    def initialize_from_config(self, config, transition_model, *args, **kwargs):
        super().initialize_from_config(config, transition_model, *args, **kwargs)
        names = transition_model.robot_model.joint_names
        self.forward_motion = ForwardMotionPreference(
            [names.index(name) for name in BASE_JOINTS], **config.forward_motion)

    def compute_costs(self, state, cost_collection=None, goal=None, **kwargs):
        values = super().compute_costs(state, cost_collection, goal, **kwargs)
        joints = state.joint_state
        if self.forward_motion.weight > 0 and joints.velocity is not None:
            values.add(self.forward_motion.cost(joints.position, joints.velocity),
                       'forward_motion')
            self.forward_motion.evaluations += 1
            if torch.is_grad_enabled() and joints.position.requires_grad:
                self.forward_motion.gradient_evaluations += 1
        return values


class NavigationCostManagerCfg(RobotCostManagerCfg):
    @staticmethod
    def create(data_dict, *args, **kwargs):
        cfg = NavigationCostManagerCfg(**vars(RobotCostManagerCfg.create(
            data_dict, *args, **kwargs)))
        # All native managers retain their original classes unless this is
        # explicitly an optimization cost. Constraints/convergence stay native.
        if 'forward_motion' in data_dict:
            cfg.forward_motion = copy.deepcopy(data_dict['forward_motion'])
            cfg.class_type = NavigationCostManager
        return cfg


def forward_optimizer(config, *, weight):
    config = copy.deepcopy(config)
    config['rollout']['cost_cfg']['forward_motion'] = dict(weight=float(weight))
    return config


def forward_objectives(solver):
    costs = []
    for rollout in solver.get_all_rollout_instances(include_optimizer_rollouts=True):
        for manager in getattr(rollout, '_cost_manager_list', ()):
            if isinstance(manager, NavigationCostManager):
                costs.append(manager.forward_motion)
    return list({id(cost): cost for cost in costs}.values())


def configure_forward(solver, scale):
    for cost in forward_objectives(solver):
        cost.weight = cost.base_weight*scale


def forward_report(solver):
    costs = forward_objectives(solver)
    return dict(enabled=any(cost.weight > 0 for cost in costs),
                weight=costs[0].weight if costs else 0., acceptance_constraint=False,
                base_weight=costs[0].base_weight if costs else 0.,
                evaluations=sum(cost.evaluations for cost in costs),
                gradient_evaluations=sum(cost.gradient_evaluations for cost in costs))
