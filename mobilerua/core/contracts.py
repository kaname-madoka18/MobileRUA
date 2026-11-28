"""Stable, lightweight boundary between skill execution and robot harnesses.

Only the command/observation contract lives here. No executor, model client,
benchmark, simulator, or rendering dependency is imported by this module.
"""
from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Protocol
import numpy as np
Command = Any

HARNESS_API_VERSION = 1

@dataclass
class Observation:
    #: (H, W, 3) uint8 image from the ACTIVE camera (ego by default).
    image: np.ndarray
    #: structured low-bandwidth state, e.g. gripper pose / held object.
    state: dict[str, Any] = field(default_factory=dict)
    #: free-form scene caption from the env's own annotation (optional).
    scene_text: str = ""
    #: 可选的具名同步 RGB 图像；不改变原单图接口。
    images: dict[str, np.ndarray] = field(default_factory=dict)
    #: 每张图的采集时刻（秒，同一个时钟）。
    image_timestamps: dict[str, float] = field(default_factory=dict)
    #: 显式提供的相机标定，不包含场景物体真值。
    camera_calibrations: dict[str, dict[str, Any]] = field(default_factory=dict)


class SimulatorEnv(ABC):
    """Legacy-compatible base for API v1 environments; implementations may also use duck typing."""

    @abstractmethod
    def reset(self, task_id: str, seed: int = 0) -> Observation: ...

    @abstractmethod
    def step(self, cmd: Command) -> tuple[Observation, bool, dict[str, Any]]:
        """Returns (obs, done, info). info must carry 'progress' in [0, 1]."""

    @abstractmethod
    def set_viewpoint(self, viewpoint: str, seed: int = 0) -> None:
        """Switch the active camera: 'ego' | 'fixed_exo' | 'handheld_exo'."""

    def close(self) -> None:
        """Release owned resources; repeated calls should be harmless."""


class UsageCounters(Protocol):
    """Runner accounting; values are cumulative and must never be invented."""
    prompt_tokens: int
    completion_tokens: int


class ExecutionMemory(Protocol):
    trace: list


class ExecutionAgent(Protocol):
    """Policy boundary, including the accounting consumed by run_episode.

    Additional usage_completion_tokens and max_commands_per_turn are optional.
    Implementations may wrap any frozen model, but must use the shared Command.
    """
    vlm: UsageCounters
    memory: ExecutionMemory

    def act(self, obs: Observation) -> list[Command]: ...

    def observe_outcome(self, obs: Observation, done: bool, info: dict[str, Any]) -> None: ...
