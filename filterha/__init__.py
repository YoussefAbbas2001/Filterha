"""Filterha - learn, simulate, tune and select digital filters.

Quick start::

    import filterha as fh

    t, z, truth, _ = fh.load_scenario("robot")
    kf = fh.create("kalman", model="velocity", q=0.05, r=0.25)
    res = kf.run(z, dt=0.1)
    print(fh.evaluate(res, z, truth))

    best = fh.auto_select(z, truth, dt=0.1)[0]
    print(best.label, best.params)
"""

from .analysis import cutoff_frequency, frequency_response, group_delay, step_response
from .base import BaseFilter, FilterResult, RecursiveFilter
from .filters import *  # noqa: F401,F403
from .filters import __all__ as _filters_all
from .metrics import evaluate
from .registry import CATEGORIES, REGISTRY, create
from .signals import SCENARIOS, add_noise, estimate_noise_std, load_scenario, make_signal
from .tuning import auto_select, sensitivity_map, tune

__version__ = "2.0.0"

__all__ = [
    "BaseFilter",
    "FilterResult",
    "RecursiveFilter",
    "REGISTRY",
    "CATEGORIES",
    "create",
    "evaluate",
    "tune",
    "auto_select",
    "sensitivity_map",
    "SCENARIOS",
    "load_scenario",
    "make_signal",
    "add_noise",
    "estimate_noise_std",
    "frequency_response",
    "group_delay",
    "step_response",
    "cutoff_frequency",
    *_filters_all,
]
