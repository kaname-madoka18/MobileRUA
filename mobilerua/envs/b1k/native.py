"""B1K 的原生 27 维动作边界，保持官方环境的返回值和调用顺序。"""
from mobilerua.core.wrappers import BaseEnvWrapper


class B1KNativeEnv(BaseEnvWrapper):
    """由官方 evaluator 创建环境，本包装记录已确认的物理调用。"""

    def __init__(self, native_env):
        super().__init__(native_env)
        self.applied_steps = 0

    def reset(self, *args, **kwargs):
        observation = self.env.reset(*args, **kwargs)
        self.applied_steps = 0
        return observation

    def step(self, action, *args, **kwargs):
        shape = getattr(action, 'shape', None)
        if shape is not None:
            valid = tuple(shape) == (27,)
        else:
            valid = isinstance(action, (list, tuple)) and len(action) == 27
        if not valid:
            raise ValueError('B1K requires one 27-value R1 Pro action')
        result = self.env.step(action, *args, **kwargs)
        self.applied_steps += 1
        return result


def create(native_env):
    return B1KNativeEnv(native_env)
