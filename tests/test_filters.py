import numpy as np
import pytest
from scipy import signal

import filterha as fh
from filterha.analysis import frequency_response, step_response
from filterha.base import fill_missing
from filterha.filters.kalman import KalmanFilter, kinematic_model
from filterha.metrics import evaluate, lag_samples, noise_reduction_db, rmse

KEYS = list(fh.REGISTRY)


@pytest.fixture(scope="module")
def robot():
    t, z, x, sc = fh.load_scenario("robot")
    return z, x, sc.dt


@pytest.mark.parametrize("key", KEYS)
def test_every_filter_runs_and_denoises(key, robot):
    z, x, dt = robot
    spec = fh.REGISTRY[key]
    res = spec.create().run(z, dt)
    assert res.estimate.shape == z.shape
    assert np.isfinite(res.estimate).all()
    if res.prediction is not None:
        assert res.prediction.shape == z.shape
    # after tuning, every filter should beat the raw measurements
    tuned = fh.tune(key, z, x, dt, budget=30)
    assert tuned.metrics["rmse"] < rmse(z, x)


@pytest.mark.parametrize("key", KEYS)
def test_constant_input_is_preserved(key):
    z = np.full(300, 3.7)
    res = fh.create(key).run(z, 0.1)
    if key == "iir":  # IIR starts from steady state too
        np.testing.assert_allclose(res.estimate, 3.7, atol=1e-6)
    elif key == "holt_winters":
        np.testing.assert_allclose(res.estimate[-50:], 3.7, atol=1e-6)
    else:
        np.testing.assert_allclose(res.estimate, 3.7, atol=1e-6)


@pytest.mark.parametrize("key", [k for k in KEYS if fh.REGISTRY[k].lti])
def test_transfer_function_matches_time_domain(key):
    """For LTI filters the steady-state output equals lfilter(b, a, z)."""
    f = fh.create(key)
    if not f.causal:
        pytest.skip("non-causal")
    dt = 0.1
    t = np.arange(4000) * dt
    z = np.sin(2 * np.pi * 0.3 * t) + 0.5 * np.sin(2 * np.pi * 1.7 * t)
    b, a = f.transfer_function(dt)
    y = signal.lfilter(b, a, z)
    est = f.run(z, dt).estimate
    np.testing.assert_allclose(est[2000:], y[2000:], atol=1e-8)


@pytest.mark.parametrize("key", ["ema", "sma", "rc", "gh", "holt", "kalman", "scaler"])
def test_dc_gain_is_one(key):
    fr = frequency_response(fh.create(key), 0.1)
    assert abs(abs(fr[1][0]) - 1) < 1e-6


def test_tracking_filters_have_no_ramp_lag():
    z = np.arange(400, dtype=float) * 0.5
    for key in ("gh", "ghk", "holt", "kalman"):
        est = fh.create(key).run(z, 1.0).estimate
        assert abs(est[-1] - z[-1]) < 1e-3, key
    est = fh.create("ema", alpha=0.2).run(z, 1.0).estimate
    assert abs(est[-1] - z[-1]) > 1.0  # EMA lags a ramp by (1-a)/a * slope


def test_ema_ramp_lag_formula():
    a, slope = 0.2, 0.5
    z = np.arange(500) * slope
    est = fh.ExponentialSmoothing(a).run(z).estimate
    assert est[-1] == pytest.approx(z[-1] - slope * (1 - a) / a, rel=1e-6)


def test_kalata_matches_steady_state_kalman():
    for sa, sv, dt in [(0.5, 2.0, 1.0), (1.0, 1.0, 0.1), (3.0, 0.5, 0.2)]:
        F, H, Q, R = kinematic_model(1, dt, sa**2, sv**2, noise="discrete")
        _, K = KalmanFilter(F, H, Q, R).steady_state()
        g, h = fh.kalata_gh(sa * dt**2 / sv)
        assert K[0, 0] == pytest.approx(g, rel=1e-6)
        assert K[1, 0] * dt == pytest.approx(h, rel=1e-6)


def test_holt_equals_gh_filter():
    t, z, x, sc = fh.load_scenario("robot")
    a, b = 0.3, 0.1
    holt = fh.HoltLinear(alpha=a, beta=b).run(z, 1.0).estimate
    gh = fh.GHFilter(g=a, h=a * b).run(z, 1.0).estimate
    np.testing.assert_allclose(holt, gh, atol=1e-10)


def test_scaler_filter_legacy_example():
    f = fh.ScalerFilter(scale_factor=0.4, gain_rate=1, init_estimate=100)
    res = f.run([99.0, 102.0, 103.0], dt=1.0)
    # first sample: prediction 100 (no step yet), estimate 100 + 0.4*(99-100)
    assert res.estimate[0] == pytest.approx(99.6)
    assert res.estimate[1] == pytest.approx(100.6 + 0.4 * (102 - 100.6))


def test_kalman_handles_missing_and_reports_uncertainty():
    t, z, x, sc = fh.load_scenario("temperature")
    assert np.isnan(z).any()
    res = fh.create("kalman", model="constant", q=0.05, r=0.02).run(z, sc.dt)
    assert np.isfinite(res.estimate).all()
    std = res.extras["std"]
    gaps = np.isnan(z)
    # uncertainty grows when a measurement is missing
    assert std[gaps].mean() > std[~gaps].mean()


def test_rts_smoother_beats_filter():
    t, z, x, sc = fh.load_scenario("maneuver")
    kf = fh.create("kalman", model="acceleration", q=1.0, r=0.16).run(z, sc.dt)
    ks = fh.create("kalman", model="acceleration", q=1.0, r=0.16, smoother=True).run(z, sc.dt)
    assert rmse(ks.estimate, x) < rmse(kf.estimate, x)


def test_kalman_nis_is_consistent():
    """With the true noise model, the mean NIS should be ~1 (chi2, 1 dof)."""
    rng = np.random.default_rng(0)
    dt, q, r, n = 0.1, 0.5, 0.04, 5000
    F, H, Q, R = kinematic_model(1, dt, q, r)
    x = np.zeros(2)
    zs = np.empty(n)
    L = np.linalg.cholesky(Q)
    for k in range(n):
        x = F @ x + L @ rng.normal(size=2)
        zs[k] = x[0] + rng.normal(0, np.sqrt(r))
    res = fh.create("kalman", model="velocity", q=q, r=r).run(zs, dt)
    assert 0.9 < np.nanmean(res.extras["nis"][50:]) < 1.1


def test_median_removes_outliers():
    t, z, x, sc = fh.load_scenario("temperature")
    med = fh.create("median", window=7).run(z, sc.dt).estimate
    sma = fh.create("sma", window=7).run(z, sc.dt).estimate
    assert rmse(med, x) < rmse(sma, x)


def test_ukf_and_ekf_track_pendulum():
    from filterha.fusion import pendulum_filters, simulate_pendulum

    t, states, meas = simulate_pendulum(theta0_deg=60)
    (ex, _), (ux, _) = pendulum_filters(meas, 0.05, theta0_guess_deg=40)
    for est in (ex, ux):
        assert rmse(est[100:, 0], states[100:, 0]) < 0.1


def test_imu_fusion_removes_gyro_bias():
    from filterha.fusion import ComplementaryFilter, imu_kalman, simulate_imu

    d = simulate_imu()
    gyro_only = np.cumsum(d.gyro) * d.dt + d.angle[0]
    comp = ComplementaryFilter(0.5).run(d.gyro, d.accel_angle, d.dt)
    kf, bias, _ = imu_kalman(d.gyro, d.accel_angle, d.dt)
    assert rmse(comp, d.angle) < rmse(gyro_only, d.angle)
    assert rmse(kf, d.angle) < rmse(d.accel_angle, d.angle)
    assert abs(bias[-200:].mean() - d.bias[-200:].mean()) < 0.5


def test_metrics():
    x = np.sin(np.linspace(0, 20, 500))
    assert lag_samples(np.r_[np.zeros(5), x[:-5]], x) == 5
    assert noise_reduction_db(x + 0.1, x + 1.0, x) == pytest.approx(20, abs=1e-6)
    z = x + 0.2
    m = evaluate(fh.create("ema").run(z), z, x)
    for key in ("rmse", "mae", "lag", "smoothness", "pred_rmse", "noise_reduction_db"):
        assert key in m


def test_fill_missing_and_noise_estimate():
    z = np.array([np.nan, 1.0, np.nan, 3.0, np.nan])
    np.testing.assert_allclose(fill_missing(z), [1, 1, 2, 3, 3])
    rng = np.random.default_rng(3)
    zz = np.sin(np.linspace(0, 6, 4000)) + rng.normal(0, 0.3, 4000)
    assert fh.estimate_noise_std(zz) == pytest.approx(0.3, rel=0.1)


def test_step_response_any_filter():
    for key in KEYS:
        t, y = step_response(fh.create(key), n=400, dt=0.1)
        assert len(t) == len(y)
