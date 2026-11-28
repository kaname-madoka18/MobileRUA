"""Agent 的推理生命周期，与模型供应商和动作表示无关。"""
from abc import ABC, abstractmethod
from typing import Generic, TypeVar

ObservationT = TypeVar("ObservationT", contravariant=True)
ActionT = TypeVar("ActionT", covariant=True)


class BaseAgent(ABC, Generic[ObservationT, ActionT]):
    """统一 observation -> act -> action；状态重置和资源释放是显式操作。

    训练器可以组合此接口，推理 Agent 不被迫实现虚假的 learn/save/load。
    """

    @abstractmethod
    def act(self, observation: ObservationT) -> ActionT: ...

    @abstractmethod
    def reset(self) -> None: ...

    @abstractmethod
    def close(self) -> None: ...
