"""Account-scoped four-role session runtime, isolated from legacy entry workflows."""

from importlib import import_module

__all__ = [
    "RuntimeConfig",
    "DataProfile",
    "ExecutionMode",
    "RiskPolicy",
    "SessionClient",
    "SessionService",
    "build_service",
    "replay_fixture",
]


def __getattr__(name):
    """Keep host Docker controls independent of the trading dependencies."""
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = (
        "models"
        if name in {"RuntimeConfig", "DataProfile", "ExecutionMode", "RiskPolicy"}
        else "service"
    )
    value = getattr(import_module(f"{__name__}.{module}"), name)
    globals()[name] = value
    return value
