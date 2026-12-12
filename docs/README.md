# Filterha documentation

A practical course on digital filtering for robotics and sensor data, from moving averages to the
unscented Kalman filter. Every figure is generated from the library by
[`scripts/make_figures.py`](../scripts/make_figures.py), and every chapter is also readable inside
the app (**Docs** page).

| Chapter | What you will learn |
|---|---|
| [1. Fundamentals](01-fundamentals.md) | signals and noise, the noise-lag trade-off, causality, frequency response, metrics |
| [2. Moving averages](02-moving-average.md) | SMA, WMA, median, Savitzky-Golay |
| [3. Exponential smoothing](03-exponential-smoothing.md) | EMA, Holt, Holt-Winters, and how to fit them without ground truth |
| [4. The g-h family](04-gh-filters.md) | the original Scaler filter, α-β and α-β-γ filters, gain recipes |
| [5. Classical IIR filters](05-iir-filters.md) | RC, Butterworth, Chebyshev, Bessel, elliptic, zero-phase |
| [6. Adaptive filters](06-adaptive-filters.md) | the One Euro filter for human input |
| [7. The Kalman filter](07-kalman-filter.md) | predict/update, motion models, tuning q and R, NIS, RTS smoother |
| [8. Non-linear filters and fusion](08-nonlinear-and-fusion.md) | EKF, UKF, complementary filter, IMU fusion, 2-D tracking |
| [9. Choosing and tuning](09-choosing-and-tuning.md) | decision guide, auto-select, how the tuner works, pitfalls |
| [10. References and glossary](10-references.md) | books, original papers, terms |

Rebuild the figures after changing a filter:

```bash
python scripts/make_figures.py          # all figures
python scripts/make_figures.py f07      # just the Kalman chapter
```

A static website version can be built with MkDocs (`mkdocs serve`, see `mkdocs.yml`).
