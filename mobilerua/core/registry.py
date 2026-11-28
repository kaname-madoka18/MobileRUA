"""Extensible, lazy environment and task registration.

Registration records metadata only: optional simulator packages are imported
only when an environment is created. Task names are explicit aliases for a
backend and its native task identifier, not a replacement for its checker.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from importlib import import_module
from importlib.resources import files
from typing import Any, Callable, Mapping

EnvironmentFactory = Callable[..., Any]
_environments: dict[str, EnvironmentFactory | str] = {}
_tasks: dict[str, "TaskSpec"] = {}


@dataclass(frozen=True)
class TaskSpec:
    """An explicit mapping from a public task ID to an environment task."""

    environment: str
    task_id: str
    environment_options: Mapping[str, Any] = field(default_factory=dict)
    reset_mode: str = "task_id"


def register_environment(name: str, factory: EnvironmentFactory | str) -> None:
    """Register a callable or a lazy ``package.module:factory`` reference."""
    _validate_name(name)
    if name in _environments:
        raise ValueError(f"Environment already registered: {name}")
    if not callable(factory) and not (
        isinstance(factory, str) and factory.count(":") == 1
        and all(factory.split(":"))
    ):
        raise ValueError("factory must be callable or a module:attribute reference")
    _environments[name] = factory


def _validate_name(name: str) -> None:
    if not isinstance(name, str) or not name.strip() or name != name.strip():
        raise ValueError("registered name must be a non-empty string without surrounding whitespace")


def list_environments() -> tuple[str, ...]:
    _ensure_defaults()
    return tuple(sorted(_environments))


def describe_environment(name: str) -> str:
    """返回已注册工厂的可追溯名称；不提前导入可选后端。"""
    try:
        factory = _environments[name]
    except KeyError as exc:
        raise ValueError(f"Unknown harness environment: {name}") from exc
    if isinstance(factory, str):
        return factory
    return f"{getattr(factory, '__module__', type(factory).__module__)}:{getattr(factory, '__qualname__', type(factory).__qualname__)}"


def create_environment(name: str, **options: Any) -> Any:
    _ensure_defaults()
    """Construct a registered backend. The existing factory API remains valid."""
    try:
        factory = _environments[name]
    except KeyError as exc:
        raise ValueError(f"Unknown harness environment: {name}") from exc
    if isinstance(factory, str):
        module, symbol = factory.split(":", 1)
        factory = getattr(import_module(module), symbol)
        if not callable(factory):
            raise TypeError(f"Environment factory is not callable: {module}:{symbol}")
    return factory(**options)


def register_task(name: str, *, environment: str, task_id: str,
                  environment_options: Mapping[str, Any] | None = None,
                  reset_mode: str = "task_id") -> None:
    """Register a task alias without constructing or importing the simulator."""
    _validate_name(name)
    _validate_name(environment)
    _validate_name(task_id)
    if name in _tasks:
        raise ValueError(f"Task already registered: {name}")
    if reset_mode not in ("task_id", "native"):
        raise ValueError("reset_mode must be 'task_id' or 'native'")
    _tasks[name] = TaskSpec(environment, task_id, deepcopy(dict(environment_options or {})), reset_mode)


def list_tasks() -> tuple[str, ...]:
    _ensure_defaults()
    return tuple(sorted(_tasks))


def get_task(name: str) -> TaskSpec:
    _ensure_defaults()
    """Return an independent task specification for inspection."""
    try:
        spec = _tasks[name]
    except KeyError as exc:
        raise ValueError(f"Unknown harness task: {name}") from exc
    return TaskSpec(spec.environment, spec.task_id, deepcopy(dict(spec.environment_options)), spec.reset_mode)


def create_task(name: str, **environment_options: Any) -> Any:
    """Create a task-bound env. Call ``reset(seed=...)`` to start an episode.

    Registered options are fixed so a task alias cannot silently select a
    different scene, benchmark suite or checker. Additional options remain
    configurable by the caller.
    """
    # Native task wrapper removed in standalone scope

    spec = get_task(name)
    options = dict(spec.environment_options)
    overlap = options.keys() & environment_options.keys()
    if overlap:
        raise ValueError(f"Task {name!r} fixes environment options: {', '.join(sorted(overlap))}")
    options.update(environment_options)
    return create_environment(spec.environment, **options)



_defaults_loaded = False


def _ensure_defaults() -> None:
    global _defaults_loaded
    if _defaults_loaded:
        return
    _defaults_loaded = True
    import yaml as _yaml
    defaults = _yaml.safe_load(files("mobilerua.config").joinpath("defaults/registry.yaml").read_text(encoding="utf-8"))
    for name, factory in defaults.get("environments", {}).items():
        if name not in _environments:
            register_environment(name, factory)
    for name, spec in defaults.get("tasks", {}).items():
        if name not in _tasks:
            register_task(name, **spec)
