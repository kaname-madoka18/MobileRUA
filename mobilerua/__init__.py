"""MobileRUA: Real-time embodied mobile manipulation agent framework."""
__version__ = "0.1.0"

_LAZY_EXPORTS = {
    "HARNESS_API_VERSION": ("mobilerua.core.contracts", "HARNESS_API_VERSION"),
    "Observation": ("mobilerua.core.contracts", "Observation"),
    "SimulatorEnv": ("mobilerua.core.contracts", "SimulatorEnv"),
    "BaseEnv": ("mobilerua.core.interfaces", "BaseEnv"),
    "BaseAgent": ("mobilerua.policies.base", "BaseAgent"),
    "create_environment": ("mobilerua.core.registry", "create_environment"),
    "create_task": ("mobilerua.core.registry", "create_task"),
    "get_task": ("mobilerua.core.registry", "get_task"),
    "list_environments": ("mobilerua.core.registry", "list_environments"),
    "list_tasks": ("mobilerua.core.registry", "list_tasks"),
    "register_environment": ("mobilerua.core.registry", "register_environment"),
    "register_task": ("mobilerua.core.registry", "register_task"),
}

__all__ = ["__version__", *_LAZY_EXPORTS]


def __getattr__(name: str):
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(name)
    from importlib import import_module
    return getattr(import_module(target[0]), target[1])
