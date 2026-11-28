"""Single-environment v3.9.1 evaluator boundary for MobileRUA recording and IPC.

Task loading, resets, observations, termination and metrics use the official
Evaluator. Only the surrounding loop and the batch-of-one transport are adapted.
"""
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from omnigibson.eval.evaluator import Evaluator as NativeEvaluator


class Evaluator(NativeEvaluator):
    num_envs = 1

    def _build_robot_config(self, task_name, task_cfg):
        config=super()._build_robot_config(task_name,task_cfg)
        from mobilerua.sim.b1k.rgbd_wrapper import configure_cameras
        return configure_cameras(config,self.robot_eval_config)

    def _validate_robot_eval_config(self):
        super()._validate_robot_eval_config()
        from mobilerua.core.registry import create_environment
        self.env = create_environment('b1k', native_env=self.env)
        self.instance_eval_states = [SimpleNamespace(
            env_accessor=SimpleNamespace(robot=self.robot, env_idx=0), obs=None, metrics=[])]

    def _preprocess_obs(self, observation, state=None):
        result = super()._preprocess_obs(observation)
        if state is not None:
            state.obs = result
        return result

    def _batch_obs(self):
        observation = self.instance_eval_states[0].obs
        if observation is None:
            observation = self.obs
        return {key: value.unsqueeze(0) if isinstance(value, torch.Tensor)
                else torch.as_tensor(value).unsqueeze(0) for key, value in observation.items()}

    def reset(self):
        super().reset()
        state = self.instance_eval_states[0]
        state.obs, state.metrics = self.obs, self.metrics

    def _apply_actions(self, actions, active_env_indices):
        self.robot_action = actions[0]
        raw, _, terminated, truncated, info = self.env.step(self.robot_action, n_render_iterations=1)
        raw = self._sync_lights_and_get_obs(raw)
        self.obs = self._preprocess_obs(raw, self.instance_eval_states[0])
        for metric in self.metrics:
            metric.step(self.env, self.robot_action, raw, 0., terminated, truncated, info)
        if terminated or truncated:
            self.n_trials += 1
            self.n_success_trials += int(bool(info['done']['success']))
        return torch.tensor([terminated]), torch.tensor([truncated]), info

    def run(self, instance_ids, *, write_video=False, metrics_dir=None, rollout_id=0, video_fps=30):
        results = {}
        for instance_id in instance_ids:
            self.reset()
            self.load_task_instance(int(instance_id))
            self.reset()
            steps = 0
            while True:
                terminated, truncated = self._step_fn([0])
                steps += 1
                if bool(terminated[0]) or bool(truncated[0]):
                    break
            metrics = {}
            for metric in self.metrics:
                metrics.update(metric.aggregate(self.env))
            result = dict(task=self.cfg.task.name, instance_id=int(instance_id),
                          rollout_id=rollout_id, steps=steps,
                          success=bool(self.env.task.success), **metrics)
            results[instance_id] = result
            if metrics_dir is not None:
                destination = Path(metrics_dir) / f'{self.cfg.task.name}_{instance_id}_{rollout_id}.json'
                destination.write_text(json.dumps(result, indent=2, default=float) + '\n')
        return results
