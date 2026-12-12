# Changelog

## 2.0.0

A rewrite that turns Filterha from a single filter into a library, an app and a course.

### Added
- `filterha` package with a common `BaseFilter` / `RecursiveFilter` interface and `FilterResult`
  (estimate, one-step prediction, internal signals, timing).
- Filters: SMA, WMA, median, Savitzky-Golay, EMA, Holt linear (with damped trend), Holt-Winters,
  g-h, g-h-k, first-order RC low-pass, Butterworth / Chebyshev I & II / Bessel / elliptic IIR
  (with zero-phase option), One Euro, Kalman filter with constant / velocity / acceleration models
  and RTS smoother.
- General `KalmanFilter` (any dimension, control input, missing data, NIS, log-likelihood,
  steady-state gain), `ExtendedKalmanFilter`, `UnscentedKalmanFilter`.
- Sensor fusion: complementary filter, 2-state IMU Kalman with gyro-bias estimation, 2-D tracker,
  pendulum EKF/UKF demo.
- Gain recipes: Benedict-Bordner, critically damped, Kalata tracking index.
- Registry of filters with parameter specifications; automatic tuning (Sobol + Nelder-Mead),
  auto-select ranking, sensitivity maps; metrics; frequency-domain analysis.
- Scenarios and a signal / sensor-noise generator (outliers, dropouts, drift, bias, quantisation,
  pink noise).
- Streamlit app: Home, Playground, Compare & auto-select, Tuner, Which filter?, Kalman lab,
  Frequency response, Docs.
- Ten-chapter documentation with 31 generated figures, MkDocs configuration and Pages workflow.
- Tests, CI (lint, tests, examples, app smoke test), Dockerfile, examples.

### Changed
- `ScalerFilter` moved to `filterha.ScalerFilter`; it keeps the original `scale_factor`,
  `gain_rate` and `init_estimate` arguments, and now uses the common `run(z, dt)` API instead of
  `add_measurement()` + `propagation()`.
- `FilterViz` moved to `filterha.viz` and now plots a `FilterResult`
  (`FilterViz(z, result).plot(save="out.png")`); it no longer depends on Windows paths.

### Removed
- The top-level `filters/`, `utils/` and `outputs/` folders (replaced by the package).

## 1.0.0 (2023)
- First version: `ScalerFilter` (g filter with known rate) and a matplotlib visualiser.
