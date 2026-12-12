"""Tune every filter on a dataset and print a leaderboard.

Run:  python examples/02_auto_select.py [scenario]
      scenarios: weight, robot, maneuver, temperature, seasonal, audio, steps, chirp, hand
"""

import sys

import filterha as fh

key = sys.argv[1] if len(sys.argv) > 1 else "maneuver"
t, z, truth, sc = fh.load_scenario(key)
print(f"{sc.title}: {len(z)} samples, dt={sc.dt}\n")

ranked = fh.auto_select(z, truth, sc.dt, budget=40, fixed={"holt_winters": {"period": 24}})
print(f"{'#':>2}  {'filter':34s} {'RMSE':>8} {'lag':>4} {'rough':>7}  real-time  parameters")
for i, r in enumerate(ranked, 1):
    m = r.metrics
    tuned = {p.name: r.params[p.name] for p in fh.REGISTRY[r.key].tunable()}
    params = ", ".join(f"{k}={v:.3g}" if isinstance(v, float) else f"{k}={v}" for k, v in tuned.items())
    print(f"{i:>2}  {r.label:34s} {m['rmse']:8.4f} {m['lag']:>4} {m['smoothness']:7.3f}  {'yes' if r.causal else 'no ':9s}  {params}")

print("\nWithout ground truth (one-step prediction error):")
for r in fh.auto_select(z, None, sc.dt, budget=40)[:3]:
    print(f"   {r.label:34s} pred. RMSE {r.metrics['pred_rmse']:.4f}")
