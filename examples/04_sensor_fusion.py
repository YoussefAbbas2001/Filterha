"""Fuse a gyroscope and an accelerometer to estimate tilt, and save a figure.

Run:  python examples/04_sensor_fusion.py   (writes outputs/imu_fusion.png)
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from filterha.fusion import ComplementaryFilter, imu_kalman, simulate_imu
from filterha.metrics import rmse
from filterha.viz import use_style

d = simulate_imu(gyro_bias=3.0, accel_noise=4.0)
gyro_only = np.cumsum(d.gyro) * d.dt + d.angle[0]
comp = ComplementaryFilter(tau=0.5).run(d.gyro, d.accel_angle, d.dt)
kf_angle, kf_bias, kf_sigma = imu_kalman(d.gyro, d.accel_angle, d.dt, r=4.0**2)

for name, est in [("gyro only", gyro_only), ("accelerometer", d.accel_angle), ("complementary", comp), ("Kalman", kf_angle)]:
    print(f"{name:14s} RMSE {rmse(est, d.angle):6.2f}°")
print(f"true final bias {d.bias[-1]:.2f}°/s, Kalman estimate {kf_bias[-1]:.2f}°/s")

use_style()
fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(d.t, d.accel_angle, ".", ms=2, alpha=0.3, color="#8A94A6", label="accelerometer")
ax.plot(d.t, d.angle, "--", color="#14213D", lw=1.2, label="truth")
ax.plot(d.t, comp, label="complementary")
ax.plot(d.t, kf_angle, label="Kalman")
ax.set(xlabel="time (s)", ylabel="tilt (°)", title="IMU tilt fusion")
ax.legend()
Path("outputs").mkdir(exist_ok=True)
fig.savefig("outputs/imu_fusion.png")
print("saved outputs/imu_fusion.png")
