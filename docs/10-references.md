# 10. References and glossary

## Books and courses

1. **R. Labbe**, *Kalman and Bayesian Filters in Python*, 2015–. Free, interactive, and the best
   first read on g-h and Kalman filters. <https://github.com/rlabbe/Kalman-and-Bayesian-Filters-in-Python>
2. **D. Simon**, *Optimal State Estimation: Kalman, H∞, and Nonlinear Approaches*, Wiley, 2006.
3. **Y. Bar-Shalom, X. R. Li, T. Kirubarajan**, *Estimation with Applications to Tracking and
   Navigation*, Wiley, 2001. The reference for kinematic models and process noise.
4. **E. Brookner**, *Tracking and Kalman Filtering Made Easy*, Wiley, 1998. g-h and g-h-k filters,
   critically damped gains.
5. **A. V. Oppenheim, R. W. Schafer**, *Discrete-Time Signal Processing*, 3rd ed., Pearson, 2010.
6. **S. W. Smith**, *The Scientist and Engineer's Guide to Digital Signal Processing*, 1997.
   Free online: <https://www.dspguide.com>
7. **R. J. Hyndman, G. Athanasopoulos**, *Forecasting: Principles and Practice*, 3rd ed., OTexts,
   2021. Exponential smoothing chapter: <https://otexts.com/fpp3/>
8. **G. Welch, G. Bishop**, *An Introduction to the Kalman Filter*, UNC-Chapel Hill TR 95-041.

## Original papers

| Topic | Reference |
|---|---|
| Kalman filter | R. E. Kalman, "A New Approach to Linear Filtering and Prediction Problems", *J. Basic Engineering* 82(1):35–45, 1960. doi:10.1115/1.3662552 |
| RTS smoother | H. E. Rauch, F. Tung, C. T. Striebel, "Maximum likelihood estimates of linear dynamic systems", *AIAA Journal* 3(8):1445–1450, 1965. doi:10.2514/3.3166 |
| Unscented transform | S. J. Julier, J. K. Uhlmann, "A New Extension of the Kalman Filter to Nonlinear Systems", *Proc. SPIE AeroSense*, 1997 |
| Unscented filtering | S. J. Julier, J. K. Uhlmann, "Unscented Filtering and Nonlinear Estimation", *Proc. IEEE* 92(3):401–422, 2004. doi:10.1109/JPROC.2003.823141 |
| UKF (scaled sigma points) | E. A. Wan, R. van der Merwe, "The Unscented Kalman Filter for Nonlinear Estimation", *IEEE AS-SPCC*, 2000. doi:10.1109/ASSPCC.2000.882463 |
| α-β optimal gains | T. R. Benedict, G. W. Bordner, "Synthesis of an optimal set of radar track-while-scan smoothing equations", *IRE Trans. Automatic Control* 7(4):27–32, 1962 |
| Tracking index | P. R. Kalata, "The Tracking Index: A Generalized Parameter for α-β and α-β-γ Target Trackers", *IEEE Trans. AES* 20(2):174–182, 1984. doi:10.1109/TAES.1984.310438 |
| Exponential smoothing | R. G. Brown, *Statistical Forecasting for Inventory Control*, McGraw-Hill, 1959 |
| Holt's method | C. C. Holt, "Forecasting seasonals and trends by exponentially weighted moving averages", ONR memo 1957; reprinted *Int. J. Forecasting* 20(1):5–10, 2004. doi:10.1016/j.ijforecast.2003.09.015 |
| Holt-Winters | P. R. Winters, "Forecasting Sales by Exponentially Weighted Moving Averages", *Management Science* 6(3):324–342, 1960. doi:10.1287/mnsc.6.3.324 |
| Damped trend | E. S. Gardner, E. McKenzie, "Forecasting Trends in Time Series", *Management Science* 31(10):1237–1246, 1985 |
| Savitzky-Golay | A. Savitzky, M. J. E. Golay, "Smoothing and Differentiation of Data by Simplified Least Squares Procedures", *Analytical Chemistry* 36(8):1627–1639, 1964. doi:10.1021/ac60214a047 |
| Butterworth filter | S. Butterworth, "On the Theory of Filter Amplifiers", *Wireless Engineer* 7:536–541, 1930 |
| Forward-backward filtering | F. Gustafsson, "Determining the initial states in forward-backward filtering", *IEEE Trans. Signal Processing* 44(4):988–992, 1996 |
| One Euro filter | G. Casiez, N. Roussel, D. Vogel, "1€ Filter: A Simple Speed-based Low-pass Filter for Noisy Input in Interactive Systems", *CHI* 2012. doi:10.1145/2207676.2208639, <https://gery.casiez.net/1euro/> |
| Complementary filters | R. Mahony, T. Hamel, J.-M. Pflimlin, "Nonlinear Complementary Filters on the Special Orthogonal Group", *IEEE Trans. Automatic Control* 53(5):1203–1218, 2008. doi:10.1109/TAC.2008.923738 |
| Nelder-Mead | J. A. Nelder, R. Mead, "A Simplex Method for Function Minimization", *The Computer Journal* 7(4):308–313, 1965 |
| Sobol sequences | I. M. Sobol', "On the distribution of points in a cube and the approximate evaluation of integrals", *USSR Comput. Math. & Math. Phys.* 7(4):86–112, 1967 |
| SciPy | P. Virtanen et al., "SciPy 1.0: Fundamental Algorithms for Scientific Computing in Python", *Nature Methods* 17:261–272, 2020 |

## Glossary

| Term | Meaning |
|---|---|
| **Causal** | output at $k$ uses only samples up to $k$; required for real-time use |
| **Cutoff frequency** | frequency where the gain falls to −3 dB (half power) |
| **Group delay** | delay of a narrow band of frequencies, $-d\varphi/d\omega$; at 0 Hz it is the lag on slow signals |
| **Innovation** | $y_k = z_k - H\hat x^-_k$, the measurement minus its prediction |
| **Kalman gain** | weight $K$ given to the innovation; between 0 (ignore the sensor) and 1 (trust it fully) |
| **LTI** | linear time-invariant; fully described by a transfer function |
| **NIS** | normalised innovation squared, $y^\top S^{-1} y$; averages $m$ (measurement size) when the filter is consistent |
| **Nyquist frequency** | $f_s/2$, the highest frequency a sampled signal can represent |
| **Process noise $Q$** | covariance of what the motion model does not explain |
| **Measurement noise $R$** | covariance of the sensor noise |
| **Residual** | measurement minus estimate (or minus prediction, depending on the author) |
| **Roughness** | RMS of the second difference; Filterha's smoothness measure |
| **Sigma points** | deterministic samples used by the UKF to propagate mean and covariance |
| **Smoother** | estimator that uses past *and future* measurements (non-causal) |
| **Steady state** | regime after the gains and covariances stop changing |
| **Zero-phase** | forward-backward filtering; no phase distortion, non-causal |
