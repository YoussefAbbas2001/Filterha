"""Automatic parameter tuning and filter selection.

The tuner searches the parameter space declared in :mod:`filterha.registry`:

1. a scrambled **Sobol** sweep explores the whole box (log-scaled where the
   parameter spans decades), then
2. a bounded **Nelder-Mead** simplex polishes the best point.

Objectives
----------
``rmse`` / ``mae``  - error against ground truth (simulation, calibration run)
``prediction``      - one-step-ahead prediction error ``z_k - x̂_k|k-1``.
                      Needs **no ground truth** - this is how exponential
                      smoothing models are classically fitted - but only
                      applies to causal filters.

An optional smoothness penalty ``lambda * roughness(x̂)/roughness(z)`` trades
accuracy for a smoother output.
"""

from __future__ import annotations

import time
import warnings
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from scipy import optimize
from scipy.stats import qmc

from .base import FilterResult, fill_missing
from .metrics import evaluate, mae, prediction_rmse, rmse, roughness
from .registry import REGISTRY, FilterSpec
from .signals import estimate_noise_std

__all__ = ["TuneResult", "score", "tune", "auto_select", "sensitivity_map", "OBJECTIVES"]

OBJECTIVES = {
    "rmse": "RMSE vs ground truth",
    "mae": "MAE vs ground truth",
    "prediction": "1-step prediction error (no truth needed)",
}


@dataclass
class TuneResult:
    key: str
    label: str
    params: dict
    score: float
    metrics: dict
    history: list = field(default_factory=list)  # [(params, score)]
    n_evals: int = 0
    elapsed_s: float = 0.0
    causal: bool = True
    result: FilterResult | None = None


def _noise_scale(z, truth):
    if truth is not None:
        s = rmse(z, truth)
        if np.isfinite(s) and s > 0:
            return s
    s = estimate_noise_std(z)
    return s if s > 0 else (np.nanstd(z) or 1.0)


def score(filt, z, truth=None, dt=1.0, objective="rmse", smooth_weight=0.0, scale=None, rough_z=None):
    """Return ``(score, FilterResult)`` - lower score is better."""
    res = filt.run(z, dt)
    est = res.estimate
    scale = scale or _noise_scale(z, truth)
    if objective in ("rmse", "mae") and truth is None:
        objective = "prediction"
    if objective == "rmse":
        base = rmse(est, truth)
    elif objective == "mae":
        base = mae(est, truth)
    elif objective == "prediction":
        base = prediction_rmse(res, z) if filt.causal else np.inf
    else:
        raise ValueError(f"unknown objective {objective!r}")
    s = base / scale
    if smooth_weight:
        rz = rough_z if rough_z is not None else roughness(fill_missing(z))
        s += smooth_weight * roughness(est) / max(rz, 1e-12)
    if not np.isfinite(s):
        s = np.inf
    return float(s), res


class _Space:
    def __init__(self, spec: FilterSpec, n: int, freeze=()):
        self.params = [p for p in spec.tunable() if p.name not in freeze]
        self.n = n

    def decode(self, u):
        out = {}
        for p, ui in zip(self.params, np.clip(u, 0, 1)):
            lo, hi = p.low, p.high
            if p.kind == "int" and p.name in ("window", "period"):
                hi = min(hi, max(lo, self.n // 2))
            if p.log and lo > 0:
                v = float(np.exp(np.log(lo) + ui * (np.log(hi) - np.log(lo))))
            else:
                v = float(lo + ui * (hi - lo))
            if p.kind == "int":
                v = int(round(v))
            out[p.name] = v
        return out

    def encode(self, params):
        u = []
        for p in self.params:
            v, lo, hi = params[p.name], p.low, p.high
            if p.log and lo > 0:
                u.append((np.log(max(v, lo)) - np.log(lo)) / (np.log(hi) - np.log(lo)))
            else:
                u.append((v - lo) / (hi - lo) if hi > lo else 0.0)
        return np.clip(np.array(u, float), 0, 1)


def tune(
    key: str,
    z,
    truth=None,
    dt: float = 1.0,
    objective: str = "rmse",
    fixed: dict | None = None,
    freeze: tuple = (),
    smooth_weight: float = 0.0,
    budget: int = 60,
    seed: int = 0,
    callback: Callable[[int, float], None] | None = None,
) -> TuneResult:
    """Find good parameters for filter ``key`` on data ``z``.

    Parameters
    ----------
    fixed : dict
        Values for non-tunable parameters (e.g. ``{"model": "acceleration"}``).
    freeze : tuple
        Names of tunable parameters to keep at their ``fixed``/default value.
    budget : int
        Maximum number of filter evaluations.
    """
    spec = REGISTRY[key]
    z = np.asarray(z, float)
    base = spec.defaults()
    fixed = dict(fixed or {})
    if key == "kalman" and "r" not in fixed:
        # The estimate depends only on the ratio q/r, so tuning both is
        # redundant. Pin R to the sensor variance estimated from the data
        # (physically meaningful) and tune q.
        fixed["r"] = max(estimate_noise_std(z) ** 2, 1e-12)
    if key == "kalman":
        freeze = tuple(freeze) + ("r",)
    base.update(fixed)
    space = _Space(spec, len(z), freeze)
    scale = _noise_scale(z, truth)
    rough_z = roughness(fill_missing(z))
    if truth is None and objective in ("rmse", "mae"):
        objective = "prediction"
    t0 = time.perf_counter()
    cache: dict = {}
    history: list = []
    best = {"s": np.inf, "p": dict(base), "res": None}

    def evaluate_params(params):
        full = {**base, **params}
        ck = tuple(sorted((k, round(v, 10) if isinstance(v, float) else v) for k, v in params.items()))
        if ck in cache:
            return cache[ck]
        s, res = score(spec.create(**full), z, truth, dt, objective, smooth_weight, scale, rough_z)
        cache[ck] = s
        history.append((full, s))
        if s < best["s"]:
            best.update(s=s, p=full, res=res)
        if callback:
            callback(len(history), best["s"])
        return s

    d = len(space.params)
    if d == 0:
        evaluate_params({})
    else:
        evaluate_params(space.decode(space.encode(base)))
        n_init = int(min(max(budget // 2, 4), 64))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pts = qmc.Sobol(d, scramble=True, seed=seed).random(n_init)
        for u in pts:
            if len(history) >= budget:
                break
            evaluate_params(space.decode(u))
        remaining = budget - len(history)
        if remaining > 2:
            u0 = space.encode(best["p"])
            step = 0.08
            simplex = np.vstack([u0] + [np.clip(u0 + step * np.eye(d)[i] * (1 if u0[i] < 0.5 else -1), 0, 1) for i in range(d)])
            optimize.minimize(
                lambda u: evaluate_params(space.decode(u)),
                u0,
                method="Nelder-Mead",
                bounds=[(0, 1)] * d,
                options={"maxfev": remaining, "initial_simplex": simplex, "xatol": 1e-3, "fatol": 1e-6},
            )
    res = best["res"]
    if res is None:
        res = spec.create(**best["p"]).run(z, dt)
    filt = spec.create(**best["p"])
    label = spec.name
    if key == "kalman":
        from .filters.kalman import MODELS

        label = f"Kalman · {MODELS[best['p']['model']].lower()}"
    return TuneResult(
        key=key,
        label=label,
        params=best["p"],
        score=best["s"],
        metrics=evaluate(res, z, truth, dt),
        history=history,
        n_evals=len(history),
        elapsed_s=time.perf_counter() - t0,
        causal=filt.causal,
        result=res,
    )


def auto_select(
    z,
    truth=None,
    dt: float = 1.0,
    keys=None,
    objective: str = "rmse",
    smooth_weight: float = 0.0,
    budget: int = 40,
    causal_only: bool = False,
    fixed: dict | None = None,
    progress: Callable[[str, int, int], None] | None = None,
) -> list[TuneResult]:
    """Tune every candidate filter and return them ranked best-first.

    ``kalman`` is expanded into its three motion models. ``fixed`` maps a
    filter key to fixed parameters, e.g. ``{"holt_winters": {"period": 24}}``.
    """
    keys = list(keys or REGISTRY)
    fixed = fixed or {}
    if truth is None and objective in ("rmse", "mae"):
        objective = "prediction"
    jobs = []
    for k in keys:
        if k == "kalman":
            for m in ("constant", "velocity", "acceleration"):
                jobs.append((k, {**fixed.get(k, {}), "model": m, "smoother": False}))
        else:
            jobs.append((k, dict(fixed.get(k, {}))))
    results = []
    for i, (k, fx) in enumerate(jobs):
        spec = REGISTRY[k]
        probe = spec.create(**fx)
        if (causal_only or objective == "prediction") and not probe.causal:
            continue
        if progress:
            progress(spec.name, i, len(jobs))
        results.append(tune(k, z, truth, dt, objective, fixed=fx, smooth_weight=smooth_weight, budget=budget))
    results.sort(key=lambda r: r.score)
    return results


def sensitivity_map(
    key: str,
    z,
    truth=None,
    dt: float = 1.0,
    p1: str | None = None,
    p2: str | None = None,
    params: dict | None = None,
    n: int = 21,
    objective: str = "rmse",
    smooth_weight: float = 0.0,
):
    """Score on an ``n x n`` grid over two tunable parameters.

    Returns ``(values1, values2, scores)`` with ``scores[i2, i1]``. If only one
    parameter exists, ``values2`` is ``None`` and ``scores`` is 1-D.
    """
    spec = REGISTRY[key]
    tun = spec.tunable()
    names = [p.name for p in tun]
    p1 = p1 or names[0]
    p2 = p2 if p2 is not None else (names[1] if len(names) > 1 else None)
    base = {**spec.defaults(), **(params or {})}
    z = np.asarray(z, float)
    scale = _noise_scale(z, truth)
    rough_z = roughness(fill_missing(z))

    def grid(pname):
        p = next(x for x in tun if x.name == pname)
        hi = min(p.high, max(p.low, len(z) // 2)) if p.kind == "int" and p.name == "window" else p.high
        if p.log and p.low > 0:
            v = np.geomspace(p.low, hi, n)
        else:
            v = np.linspace(p.low, hi, n)
        if p.kind == "int":
            v = np.unique(np.round(v).astype(int))
        return v

    v1 = grid(p1)
    if p2 is None:
        s = np.array([score(spec.create(**{**base, p1: a}), z, truth, dt, objective, smooth_weight, scale, rough_z)[0] for a in v1])
        return v1, None, s
    v2 = grid(p2)
    S = np.empty((len(v2), len(v1)))
    for j, b in enumerate(v2):
        for i, a in enumerate(v1):
            S[j, i] = score(spec.create(**{**base, p1: a, p2: b}), z, truth, dt, objective, smooth_weight, scale, rough_z)[0]
    return v1, v2, S
