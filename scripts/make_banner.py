"""Render the README banner (docs/images/banner.png)."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402

import filterha as fh  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "docs" / "images" / "banner.png"
names = {f.name for f in font_manager.fontManager.ttflist}
SERIF = next((f for f in ("Instrument Serif", "Crimson Text", "Cardo", "DejaVu Serif") if f in names), "serif")
SANS = next((f for f in ("Instrument Sans", "Inter", "DejaVu Sans") if f in names), "sans-serif")

W, H = 16, 4.4
fig = plt.figure(figsize=(W, H), dpi=100)
fig.patch.set_facecolor("#F6F8FB")
bg = fig.add_axes([0, 0, 1, 1])
bg.set_xlim(0, W)
bg.set_ylim(0, H)
bg.axis("off")
for x in np.arange(0, W, 0.24):
    bg.axvline(x, color="#DCE3EE", lw=0.6, alpha=0.55)
for y in np.arange(0, H, 0.24):
    bg.axhline(y, color="#DCE3EE", lw=0.6, alpha=0.55)

bg.text(0.85, 2.55, "Filterha", fontsize=82, family=SERIF, color="#14213D", va="center")
bg.text(0.9, 1.45, "Learn, simulate, tune and select digital filters.", fontsize=19, family=SANS, color="#3A4660")
bg.text(
    0.9,
    0.98,
    "Moving averages, exponential smoothing, g-h, IIR, One Euro, Kalman, EKF and UKF",
    fontsize=13.5,
    family=SANS,
    color="#4A5672",
)

ax = fig.add_axes([0.53, 0.12, 0.44, 0.78])
dt = 0.02
t, x = fh.make_signal("multisine", 420, dt, 1.0, 0.45)
z = fh.add_noise(x, 0.32, seed=5)
best = fh.tune("kalman", z, x, dt, fixed={"model": "acceleration"}, budget=40)
res = best.result
s = res.extras["std"]
ax.plot(t, z, ".", color="#8A94A6", ms=3.2, alpha=0.6)
ax.fill_between(t, res.estimate - 3 * s, res.estimate + 3 * s, color="#2B59C3", alpha=0.14, lw=0)
ax.plot(t, res.estimate, color="#2B59C3", lw=3.2, solid_capstyle="round")
ax.axis("off")
ax.set_facecolor("none")
fig.savefig(OUT, facecolor=fig.get_facecolor())
print("wrote", OUT)
