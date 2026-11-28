"""可组合的通用环境 wrapper，不限定动作和 step 返回值。"""
from __future__ import annotations

from typing import Any, Generic, TypeVar
from .interfaces import BaseEnv


ObservationT = TypeVar("ObservationT")
ActionT = TypeVar("ActionT")
StepResultT = TypeVar("StepResultT")


class BaseEnvWrapper(BaseEnv[ObservationT, ActionT, StepResultT]):
    """原样转发环境生命周期；具体适配器负责约定参数与结果语义。

    该基类不假设动作是文本、关节数组或某种工具调用，也不将原生
    五元组转成三元组。覆盖方法的子类应明确自身资源所有权。
    """

    def __init__(self, env: Any):
        self.env = env

    def reset(self, *args: Any, **kwargs: Any) -> ObservationT:
        return self.env.reset(*args, **kwargs)

    def step(self, action: ActionT) -> StepResultT:
        return self.env.step(action)

    def close(self) -> None:
        self.env.close()

    def __getattr__(self, name: str) -> Any:
        # 避免读取 wrapper 内部私有状态时误落到底层环境。
        if name.startswith("_"):
            raise AttributeError(name)
        return getattr(self.env, name)
