<p align="center">
  <img src="docs/images/banner.png" alt="Filterha: learn, simulate, tune and select digital filters" width="100%">
</p>

<p align="center">
  <a href="https://github.com/YoussefAbbas2001/Filterha/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/YoussefAbbas2001/Filterha/actions/workflows/ci.yml/badge.svg"></a>
  <img alt="Python" src="https://img.shields.io/badge/python-3.10%2B-2B59C3">
  <img alt="Streamlit" src="https://img.shields.io/badge/app-Streamlit-14213D">
  <img alt="Tests" src="https://img.shields.io/badge/tests-pytest-1F8A5B">
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-D98E04"></a>
</p>

**Filterha** is a workbench for the filters robots and sensor systems rely on. It started as a single
g-h filter for data fusion; it is now three things in one repository:

1. **A Python library** with 14 ready-to-use filters behind one interface, plus a general Kalman
   filter, EKF, UKF, RTS smoother and sensor-fusion helpers.
2. **An interactive app** (Streamlit + Plotly) to *see* what every filter does, tune it
   automatically, compare all of them on your own CSV data, and build intuition in a Kalman lab.
3. **A course**: ten illustrated chapters, from "what is noise" to the unscented Kalman filter,
   readable on GitHub and inside the app.

<table>
  <tr>
    <td><img src="docs/images/app/playground.png" alt="Playground page"></td>
    <td><img src="docs/images/app/compare.png" alt="Compare and auto-select page"></td>
  </tr>
  <tr>
    <td align="center"><b>Playground</b>: turn the knobs, read the metrics, export the code</td>
    <td align="center"><b>Compare & auto-select</b>: tune every filter, rank them on your data</td>
  </tr>
  <tr>
    <td><img src="docs/images/app/kalman_lab.png" alt="Kalman lab page"></td>
    <td><img src="docs/images/app/tuner.png" alt="Tuner page"></td>
  </tr>
  <tr>
    <td align="center"><b>Kalman lab</b>: predict and update step by step, IMU fusion, EKF vs UKF</td>
    <td align="center"><b>Tuner</b>: automatic search plus the full error landscape</td>
  </tr>
</table>

---

## Contents

- [Quick start](#quick-start)
- [The filters](#the-filters)
- [The app](#the-app)
- [Using the library](#using-the-library)
- [Documentation](#documentation)
- [How auto-tuning works](#how-auto-tuning-works)
- [Project layout](#project-layout)
- [Development](#development)
- [Roadmap](#roadmap)
- [References](#references)

## Quick start

```bash
git clone https://github.com/YoussefAbbas2001/Filterha.git
cd Filterha
pip install -e ".[app]"            # numpy, scipy + streamlit, plotly, pandas
streamlit run app/streamlit_app.py
```

The app opens at <http://localhost:8501>. Or with Docker:

```bash
docker build -t filterha . && docker run -p 8501:8501 filterha
```

> [!TIP]
> To share it publicly for free, deploy the repository on
> [Streamlit Community Cloud](https://streamlit.io/cloud) with `app/streamlit_app.py` as the entry
> point; `requirements.txt` is already set up for it.

## The filters

| Family | Filter | Registry key | Real-time | Best for | Docs |
|---|---|---|:---:|---|---|
| Moving average | Simple moving average | `sma` | ✓ (centred: offline) | baseline, periodic disturbance | [ch. 2](docs/02-moving-average.md) |
| | Weighted moving average | `wma` | ✓ | a bit less lag than SMA | [ch. 2](docs/02-moving-average.md) |
| | Median | `median` | ✓ | spikes, outliers, step edges | [ch. 2](docs/02-moving-average.md) |
| | Savitzky-Golay | `savgol` | offline | keeping peak shapes, derivatives | [ch. 2](docs/02-moving-average.md) |
| Exponential smoothing | EMA / simple exponential smoothing | `ema` | ✓ | slow levels, tiny MCUs | [ch. 3](docs/03-exponential-smoothing.md) |
| | Holt linear (double) | `holt` | ✓ | trends, short forecasts | [ch. 3](docs/03-exponential-smoothing.md) |
| | Holt-Winters (triple) | `holt_winters` | ✓ | data with a known period | [ch. 3](docs/03-exponential-smoothing.md) |
| α-β (g-h) family | Scaler (g) filter, the original Filterha filter | `scaler` | ✓ | known rate of change | [ch. 4](docs/04-gh-filters.md) |
| | g-h (α-β) | `gh` | ✓ | constant-velocity tracking | [ch. 4](docs/04-gh-filters.md) |
| | g-h-k (α-β-γ) | `ghk` | ✓ | accelerating targets | [ch. 4](docs/04-gh-filters.md) |
| Classical IIR | First-order RC low-pass | `rc` | ✓ | cutoff in Hz | [ch. 5](docs/05-iir-filters.md) |
| | Butterworth, Chebyshev I/II, Bessel, elliptic | `iir` | ✓ (zero-phase: offline) | noise in a known band | [ch. 5](docs/05-iir-filters.md) |
| Adaptive | One Euro (1€) | `one_euro` | ✓ | human input, rest-then-move signals | [ch. 6](docs/06-adaptive-filters.md) |
| Kalman | Kalman filter (constant / velocity / acceleration model) + RTS smoother | `kalman` | ✓ (smoother: offline) | tracking, ± bounds, gaps, fusion | [ch. 7](docs/07-kalman-filter.md) |
| | General `KalmanFilter`, `ExtendedKalmanFilter`, `UnscentedKalmanFilter` | | ✓ | any linear / non-linear model | [ch. 7](docs/07-kalman-filter.md), [8](docs/08-nonlinear-and-fusion.md) |
| Fusion | Complementary filter, 2-state IMU Kalman, 2-D tracker | `filterha.fusion` | ✓ | gyro + accelerometer, x-y tracking | [ch. 8](docs/08-nonlinear-and-fusion.md) |

Every filter returns the estimate, the one-step prediction and internal signals (velocity,
variance, Kalman gain, innovation, NIS, adaptive cutoff...). Recursive filters also run
sample by sample (`reset()` / `update(z, dt)`) and handle missing samples (NaN).

## The app

| Page | What you can do |
|---|---|
| **Home** | drag one slider and watch a Kalman filter trade noise for lag on a maneuvering car |
| **Playground** | pick a dataset (9 scenarios, a signal builder with realistic sensor faults, or your CSV), pick a filter, tune by hand or automatically, inspect internals and the step response, download results and a ready-to-run code snippet |
| **Compare & auto-select** | tune every candidate with the same budget and rank them by accuracy, lag, smoothness and speed |
| **Tuner** | optimise one filter and explore its error landscape and search history |
| **Which filter?** | answer a short questionnaire and get a ranked short list with reasons |
| **Kalman lab** | the update step as Gaussians, q/R tuning with the NIS consistency test, 2-D tracking with uncertainty ellipses, IMU fusion (complementary vs Kalman with bias estimation), EKF vs UKF on a pendulum |
| **Frequency response** | gain, phase, group delay, impulse/step response and pole-zero plots for every linear filter, including the steady-state g-h, Holt and Kalman filters |
| **Docs** | the full course, searchable, with figures, equations and diagrams |

The dataset you choose in the sidebar is shared by all the working pages, and every page keeps
its settings when you switch between them.

## Using the library

```python
import filterha as fh

t, z, truth, sc = fh.load_scenario("maneuver")  # reproducible demo data

# any filter by key, or by class
kf = fh.create("kalman", model="acceleration", q=1.0, r=0.16)
res = kf.run(z, dt=sc.dt)
res.estimate, res.extras["velocity"], res.extras["std"]

fh.evaluate(res, z, truth)  # rmse, mae, noise_reduction_db, lag, smoothness, pred_rmse, ...

# tune one filter (with or without ground truth)
best = fh.tune("gh", z, truth, dt=sc.dt)  # objective: RMSE vs truth
best = fh.tune("holt", z, dt=sc.dt, objective="prediction")  # no truth needed

# rank all filters on your data
for r in fh.auto_select(z, truth, dt=sc.dt, causal_only=True)[:5]:
    print(r.label, round(r.metrics["rmse"], 3), r.params)

# frequency-domain analysis of any linear filter
f_hz, H = fh.frequency_response(fh.create("ema", alpha=0.1), dt=0.01)
```

Real-time loop:

```python
f = fh.GHFilter(*fh.kalata_gh(tracking_index=0.05))
f.reset(z0=first_sample)
while running:
    x_hat = f.update(read_sensor(), dt=0.01)  # NaN = missing sample, filter predicts through it
```

More in [`examples/`](examples): the original bathroom-scale example, a leaderboard script, a
streaming loop with dropouts, and IMU fusion.

## Documentation

| Chapter | Topics |
|---|---|
| [1. Fundamentals](docs/01-fundamentals.md) | signal + noise, noise types, the noise-lag (bias-variance) trade-off, causality, frequency response, metrics |
| [2. Moving averages](docs/02-moving-average.md) | SMA, WMA, median, Savitzky-Golay; lag and noise formulas |
| [3. Exponential smoothing](docs/03-exponential-smoothing.md) | EMA, Holt, Holt-Winters; α from span, half-life, time constant; fitting without truth |
| [4. The g-h family](docs/04-gh-filters.md) | Scaler, α-β, α-β-γ; stability; Benedict-Bordner, critically damped and Kalata gains |
| [5. Classical IIR](docs/05-iir-filters.md) | RC, Butterworth, Chebyshev, Bessel, elliptic; order, group delay, zero-phase |
| [6. Adaptive filters](docs/06-adaptive-filters.md) | the One Euro filter and its two-step tuning |
| [7. The Kalman filter](docs/07-kalman-filter.md) | model, predict/update, motion models, q/R tuning, NIS, missing data, RTS smoother |
| [8. Non-linear and fusion](docs/08-nonlinear-and-fusion.md) | EKF, UKF, unscented transform, complementary filter, IMU fusion, 2-D tracking |
| [9. Choosing and tuning](docs/09-choosing-and-tuning.md) | decision guide, auto-select, how the tuner works, pitfalls |
| [10. References](docs/10-references.md) | books, original papers, glossary |

Prefer to play first? The [interactive digital filters page](https://youssefabbas.com/learn/robotics/digital-filters/)
teaches the main ideas with twelve small experiments in the browser. The book behind this project is
[*Kalman and Bayesian Filters in Python*](https://github.com/rlabbe/Kalman-and-Bayesian-Filters-in-Python).

All 31 figures are generated from the library itself by `scripts/make_figures.py`.

<p align="center"><img src="docs/images/f07_q_r.png" alt="Kalman filter error for three q/R ratios" width="90%"></p>

## How auto-tuning works

```mermaid
flowchart LR
    D["Data z<br/>(+ truth if any)"] --> O{"Objective"}
    O -- "truth available" --> R["RMSE / MAE vs truth"]
    O -- "no truth" --> P["1-step prediction error<br/>z_k − x̂_k|k−1"]
    R --> S["Sobol exploration<br/>(log-scaled box)"]
    P --> S
    S --> N["Nelder-Mead refinement"]
    N --> B["Best parameters<br/>+ metrics + history"]
```

* Parameter ranges come from the filter registry; parameters spanning decades are searched in log space.
* Errors are normalised by the sensor noise level, and an optional smoothness penalty λ
  trades accuracy for a smoother output.
* Without ground truth the tuner minimises the one-step prediction error, which is the classical
  way to fit exponential smoothing and is closely related to maximum likelihood for Kalman filters.
* For the Kalman filter only q/R matters, so R is fixed to the noise variance estimated from the
  data and q is tuned.

A typical tune takes well under a second; ranking every filter takes a second or two.

## Project layout

```text
Filterha/
├── filterha/                  # the library (depends only on numpy + scipy)
│   ├── base.py                # BaseFilter / RecursiveFilter / FilterResult
│   ├── filters/               # moving_average, exponential, gh, iir, adaptive, kalman
│   ├── registry.py            # catalogue + parameter specs that drive the app and the tuner
│   ├── tuning.py              # tune, auto_select, sensitivity_map
│   ├── metrics.py             # rmse, lag, roughness, noise reduction, evaluate
│   ├── analysis.py            # frequency response, group delay, step/impulse, poles/zeros
│   ├── signals.py             # signal generators, sensor-noise models, scenarios
│   ├── fusion.py              # complementary filter, IMU fusion, 2-D tracking, pendulum EKF/UKF
│   └── viz.py                 # matplotlib helpers
├── app/                       # Streamlit app (entry: streamlit_app.py, pages in views/)
├── docs/                      # the course (Markdown) + generated figures
├── examples/                  # runnable scripts
├── scripts/                   # make_figures.py, make_banner.py, screenshots.py
├── tests/                     # pytest suite
└── assets/mpl_styles/         # matplotlib styles
```

## Development

```bash
pip install -e ".[app,docs,dev]"
pytest -q                          # 60+ tests, including theory checks (see below)
ruff check . && ruff format --check .
python scripts/make_figures.py     # regenerate docs/images
mkdocs serve                       # docs as a website (published by .github/workflows/docs.yml)
```

The tests check the theory as well as the code. For example: every LTI filter's transfer function
reproduces its time-domain output; Holt's method equals a g-h filter with g = α, h = αβ; Kalata's
closed-form gains equal the steady-state Kalman gain; the NIS of a correctly modelled Kalman filter
averages 1; the RTS smoother beats the filter; the UKF and EKF lock onto a pendulum.

**Adding a filter:** subclass `BaseFilter` (or `RecursiveFilter` for sample-by-sample filters) and
add a `FilterSpec` to `filterha/registry.py`. It then appears in the app, the tuner, auto-select and
the frequency-response page automatically.

## Roadmap

- [ ] Particle filter for multi-modal, non-Gaussian problems
- [ ] Adaptive Kalman (innovation-based Q/R estimation) and the interacting multiple model (IMM) filter
- [ ] Multi-channel CSV support and 2-D/3-D fusion pages in the app
- [ ] Export tuned filters as C code for microcontrollers
- [ ] Notch and band-pass designer with interactive pole/zero placement

## References

Key sources (full list with DOIs in [docs/10-references.md](docs/10-references.md)):

- R. E. Kalman, "A New Approach to Linear Filtering and Prediction Problems", *J. Basic Engineering*, 1960.
- H. E. Rauch, F. Tung, C. T. Striebel, "Maximum likelihood estimates of linear dynamic systems", *AIAA Journal*, 1965.
- S. J. Julier, J. K. Uhlmann, "Unscented Filtering and Nonlinear Estimation", *Proc. IEEE*, 2004.
- E. A. Wan, R. van der Merwe, "The Unscented Kalman Filter for Nonlinear Estimation", IEEE AS-SPCC, 2000.
- P. R. Kalata, "The Tracking Index: A Generalized Parameter for α-β and α-β-γ Target Trackers", *IEEE Trans. AES*, 1984.
- T. R. Benedict, G. W. Bordner, "Synthesis of an optimal set of radar track-while-scan smoothing equations", *IRE Trans. Automatic Control*, 1962.
- C. C. Holt, "Forecasting seasonals and trends by exponentially weighted moving averages", 1957 (reprinted *Int. J. Forecasting*, 2004).
- P. R. Winters, "Forecasting Sales by Exponentially Weighted Moving Averages", *Management Science*, 1960.
- A. Savitzky, M. J. E. Golay, "Smoothing and Differentiation of Data by Simplified Least Squares Procedures", *Analytical Chemistry*, 1964.
- G. Casiez, N. Roussel, D. Vogel, "1€ Filter: A Simple Speed-based Low-pass Filter for Noisy Input in Interactive Systems", CHI 2012.
- R. Mahony, T. Hamel, J.-M. Pflimlin, "Nonlinear Complementary Filters on the Special Orthogonal Group", *IEEE TAC*, 2008.
- Y. Bar-Shalom, X. R. Li, T. Kirubarajan, *Estimation with Applications to Tracking and Navigation*, Wiley, 2001.
- D. Simon, *Optimal State Estimation*, Wiley, 2006.
- E. Brookner, *Tracking and Kalman Filtering Made Easy*, Wiley, 1998.
- R. Labbe, [*Kalman and Bayesian Filters in Python*](https://github.com/rlabbe/Kalman-and-Bayesian-Filters-in-Python).
- R. J. Hyndman, G. Athanasopoulos, [*Forecasting: Principles and Practice*](https://otexts.com/fpp3/), 3rd ed.
- A. V. Oppenheim, R. W. Schafer, *Discrete-Time Signal Processing*, 3rd ed., 2010.

## License

[MIT](LICENSE) © 2023 Youssef Abbas
