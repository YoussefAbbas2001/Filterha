"""Quick start: the original Filterha example, then the same data with modern filters.

Run:  python examples/01_quickstart.py
"""

import filterha as fh

# --- The bathroom-scale example from the first version of Filterha -------------
scaler = fh.ScalerFilter(scale_factor=0.4, gain_rate=1.0, init_estimate=160.0)
res = scaler.run([158.0, 164.2, 160.3, 159.9, 162.1, 164.6, 169.6, 167.4, 166.4, 171.0], dt=1.0)
print("Scaler (g) filter estimates:", res.estimate.round(2))

# --- A reproducible scenario: noisy daily weigh-ins --------------------------
t, z, truth, sc = fh.load_scenario("weight")
print(f"\nScenario: {sc.title} - {sc.story}")

for key, params in [
    ("ema", {"alpha": 0.2}),
    ("gh", {"g": 0.2, "h": 0.02}),
    ("kalman", {"model": "velocity", "q": 0.0005, "r": 1.5**2}),
]:
    r = fh.create(key, **params).run(z, sc.dt)
    m = fh.evaluate(r, z, truth)
    print(f"{fh.REGISTRY[key].name:28s} RMSE {m['rmse']:.3f}  lag {m['lag']}  noise cut {m['noise_reduction_db']:.1f} dB")

# --- Let the tuner pick the parameters ---------------------------------------
best = fh.tune("kalman", z, truth, sc.dt, budget=60)
print(f"\nTuned Kalman: q={best.params['q']:.3g}, R={best.params['r']:.3g}, RMSE {best.metrics['rmse']:.3f}")
