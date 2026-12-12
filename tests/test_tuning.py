import numpy as np

import filterha as fh
from filterha.metrics import rmse


def test_tuner_improves_on_defaults():
    t, z, x, sc = fh.load_scenario("weight")
    default = rmse(fh.create("kalman").run(z, sc.dt).estimate, x)
    tuned = fh.tune("kalman", z, x, sc.dt, budget=40)
    assert tuned.metrics["rmse"] < default
    assert tuned.n_evals <= 45
    # R is pinned to the estimated sensor variance (sigma = 1.5)
    assert 1.0 < tuned.params["r"] < 4.0


def test_tuner_without_truth_uses_prediction_error():
    t, z, x, sc = fh.load_scenario("robot")
    res = fh.tune("ema", z, None, sc.dt, objective="rmse", budget=30)
    assert np.isfinite(res.score)
    assert 0 < res.params["alpha"] <= 1


def test_smoothness_penalty_gives_smoother_output():
    t, z, x, sc = fh.load_scenario("audio")
    a = fh.tune("ema", z, x, sc.dt, budget=30)
    b = fh.tune("ema", z, x, sc.dt, smooth_weight=5.0, budget=30)
    assert b.params["alpha"] < a.params["alpha"]


def test_auto_select_ranks_tracking_filters_first_on_ramp():
    t, z, x, sc = fh.load_scenario("robot")
    ranked = fh.auto_select(z, x, sc.dt, budget=25, causal_only=True)
    assert all(r.causal for r in ranked)
    scores = [r.score for r in ranked]
    assert scores == sorted(scores)
    top = {r.key for r in ranked[:4]}
    assert top & {"kalman", "gh", "holt", "ghk"}


def test_sensitivity_map_shapes():
    t, z, x, sc = fh.load_scenario("robot")
    v1, v2, S = fh.sensitivity_map("gh", z, x, sc.dt, n=6)
    assert S.shape == (len(v2), len(v1))
    v1, v2, s = fh.sensitivity_map("ema", z, x, sc.dt, n=6)
    assert v2 is None and s.shape == v1.shape
