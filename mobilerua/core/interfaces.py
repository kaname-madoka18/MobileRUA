"""可用于原生命令或低层动作的轻量接口，不依赖策略或模拟器实现。"""
from __future__ import annotations

from typing import Any, Generic, Protocol, TypeVar, runtime_checkable
from abc import ABC, abstractmethod


ObservationT_co = TypeVar("ObservationT_co", covariant=True)
ActionT_contra = TypeVar("ActionT_contra", contravariant=True)
ActionT_co = TypeVar("ActionT_co", covariant=True)
ObservationT_contra = TypeVar("ObservationT_contra", contravariant=True)
StepResultT_co = TypeVar("StepResultT_co", covariant=True)


class BaseEnv(ABC, Generic[ObservationT_co, ActionT_contra, StepResultT_co]):
    """显式继承入口；保留原生 step 结果，不合并 terminated/truncated。

    新的 RL 环境应提供 observation_space/action_space、reset(seed, options)
    和 Gymnasium 五元组。已有三元组适配器保持原契约，不能冒充 Gym 环境。
    """

    @abstractmethod
    def reset(self, *args: Any, **kwargs: Any) -> ObservationT_co: ...

    @abstractmethod
    def step(self, action: ActionT_contra) -> StepResultT_co: ...

    @abstractmethod
    def close(self) -> None: ...


@runtime_checkable
class Environment(Protocol[ObservationT_co, ActionT_contra, StepResultT_co]):
    """单环境生命周期；动作和 step 返回值由适配器明确约定。

    ``reset`` 参数随环境而异，调用方需遵循具体适配器的接口；本协议
    不改变 Gymnasium 的五元组、已有命令环境的三元组或其他原生结果。
    """

    def reset(self, *args: Any, **kwargs: Any) -> ObservationT_co: ...

    def step(self, action: ActionT_contra) -> StepResultT_co: ...

    def close(self) -> None: ...


@runtime_checkable
class Policy(Protocol[ObservationT_contra, ActionT_co]):
    """根据观测产生原生动作的边界，可由规则、模型或远程服务实现。"""

    def act(self, observation: ObservationT_contra) -> ActionT_co: ...
