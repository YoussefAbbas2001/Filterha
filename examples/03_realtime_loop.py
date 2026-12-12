"""Use recursive filters sample-by-sample, as you would inside a robot's control loop.

Run:  python examples/03_realtime_loop.py
"""

import numpy as np

import filterha as fh

rng = np.random.default_rng(0)
dt = 0.02  # 50 Hz loop

gh = fh.GHFilter(*fh.kalata_gh(tracking_index=0.5 * dt**2 / 0.05))
one_euro = fh.OneEuroFilter(min_cutoff=1.0, beta=0.05)
kf = fh.create("kalman", model="velocity", q=0.5, r=0.05**2).build(dt, z0=0.0)  # general KalmanFilter


def read_sensor(k):
    """Pretend encoder: position of a cart moving at 0.3 m/s, with noise and 5% dropouts."""
    if rng.random() < 0.05:
        return float("nan")
    return 0.3 * k * dt + rng.normal(0, 0.05)


z0 = read_sensor(0)
gh.reset(z0)
one_euro.reset(z0)

for k in range(1, 251):
    z = read_sensor(k)
    x_gh = gh.update(z, dt)  # NaN -> predict only
    x_oe = one_euro.update(z, dt)
    kf.predict()
    kf.update(z)  # NaN measurements are skipped
    if k % 50 == 0:
        truth = 0.3 * k * dt
        print(
            f"t={k * dt:4.1f}s  truth={truth:.3f}  g-h={x_gh:.3f} (v={gh.velocity:.3f})  "
            f"1€={x_oe:.3f}  KF={kf.x[0]:.3f} ± {2 * np.sqrt(kf.P[0, 0]):.3f}"
        )
