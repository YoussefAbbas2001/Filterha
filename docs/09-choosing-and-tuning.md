# 9. Choosing and tuning a filter

## 9.1 A decision path

```mermaid
flowchart TD
    S([Start]) --> RT{Need the estimate<br/>live?}
    RT -- no --> OFF["Offline: Savitzky-Golay,<br/>zero-phase IIR, RTS smoother"]
    RT -- yes --> SP{Spikes or<br/>outliers?}
    SP -- yes --> MED["Median first,<br/>then a smoother"]
    SP -- no --> FB{Noise in a known<br/>frequency band?}
    FB -- yes --> IIR["Butterworth / Chebyshev /<br/>elliptic IIR"]
    FB -- no --> MOV{Does the signal<br/>trend or move?}
    MOV -- "no, a level" --> EMA["EMA / RC low-pass"]
    MOV -- "steady trend" --> GH["g-h, Holt,<br/>Kalman (velocity)"]
    MOV -- "accelerates" --> KA["Kalman (acceleration),<br/>g-h-k"]
    MOV -- "periodic" --> HW["Holt-Winters"]
    MOV -- "rests, then jumps (human input)" --> OE["One Euro"]
    GH --> NEED{Need ± bounds,<br/>gaps or fusion?}
    KA --> NEED
    NEED -- yes --> K["Kalman filter"]
```

| Situation | First choice | Why |
|---|---|---|
| White noise on a slow level | EMA / RC low-pass | one multiply-add, one knob |
| Ramps or steady motion | g-h, Holt, Kalman (velocity) | a velocity state removes ramp lag |
| Maneuvers, acceleration | Kalman (acceleration), g-h-k | acceleration state |
| Spikes, glitches | Median | outliers do not move a median |
| Periodic data with known period | Holt-Winters | explicit seasonal component |
| Noise in known frequency bands | Butterworth / Chebyshev / elliptic | designed in the frequency domain |
| Human input | One Euro | adaptive cutoff |
| Offline, best possible | Savitzky-Golay, zero-phase IIR, RTS smoother | use future samples, no lag |
| Several sensors, need ± bounds | Kalman (EKF/UKF if non-linear) | optimal fusion with covariance |

The app's **Which filter?** page turns this table into a short questionnaire.

## 9.2 Let the data decide: auto-select

Rules of thumb get you close; your data decides. **Compare & auto-select** (or
`fh.auto_select`) tunes every candidate filter on the same data with the same budget and ranks them.
Tuning each filter first matters: comparing filters at their defaults mostly measures how lucky
the defaults were.

![Auto-select on the maneuvering-target scenario. Blue: usable in real time. Amber: offline only.](images/f09_leaderboard.png)

```python
import filterha as fh

ranked = fh.auto_select(z, truth, dt=0.05, budget=40, causal_only=True)
for r in ranked[:5]:
    print(f"{r.label:32s} RMSE={r.metrics['rmse']:.3f} lag={r.metrics['lag']} {r.params}")
```

## 9.3 How the tuner works

**Search space.** Every tunable parameter declares a range in the registry; parameters spanning
decades (α, q, R, cutoffs) are searched on a **log scale**.

**Search.** A budget of $B$ evaluations is split in two:

1. **Exploration**: about $B/2$ points from a scrambled **Sobol** sequence, which covers the box far
   more evenly than random sampling;
2. **Refinement**: a bounded **Nelder-Mead** simplex starts from the best point found.

Filters are fast (microseconds per sample), so a full tune usually takes well under a second.

**Objective.** Lower is better; errors are divided by the measurement-noise level, so scores are
comparable across datasets:

| Objective | Formula | Needs truth? |
|---|---|---|
| `rmse` | $\sqrt{\overline{(\hat x - x)^2}}\,/\,\sigma_v$ | yes |
| `mae` | $\overline{\lvert\hat x - x\rvert}\,/\,\sigma_v$ | yes |
| `prediction` | $\sqrt{\overline{(z_k - \hat x_{k\mid k-1})^2}}\,/\,\sigma_v$ | **no** |

Optionally add a **smoothness penalty** $\lambda\cdot\frac{\text{roughness}(\hat x)}{\text{roughness}(z)}$ when a
jittery output is unacceptable (for example a set-point for a motor).

> [!NOTE]
> **Why one-step prediction works without truth.** The measurement noise in $z_k$ is independent
> of everything the filter saw before $k$, so it adds the same constant to the prediction error
> whatever the parameters are. Minimising $\overline{(z_k - \hat x_{k\mid k-1})^2}$ therefore minimises the
> filter's real prediction error. For a Kalman filter these errors are the innovations, and
> minimising them is closely related to maximum-likelihood estimation of $q$ and $R$. It only
> applies to causal filters, because a non-causal filter has already seen $z_k$.

**Kalman specifics.** The estimate depends only on $q/R$, so tuning both is redundant. The tuner
fixes $R$ to the noise variance estimated from the data
(MAD of second differences: $\hat\sigma_v = 1.4826\,\mathrm{MAD}(\Delta^2 z)/\sqrt 6$) and tunes $q$.

## 9.4 Read the landscape, not just the optimum

The **Tuner** page scans a grid over two parameters. A wide, flat valley means the filter is
forgiving and the tuned values will transfer to new data; a narrow valley means you will have to
re-tune when conditions change.

![Error landscape of a g-h filter; the star is where the tuner stopped.](images/f09_landscape.png)

## 9.5 Pitfalls

* **Over-fitting one recording.** Tune on one segment (or seed) and check on another. In the app,
  change the scenario seed and see if the ranking holds.
* **Wrong `dt`.** Rates, cutoffs in Hz and Kalman $Q$ all scale with $\Delta t$. Use real
  timestamps when you have them.
* **Offline winners.** Non-causal filters usually win offline rankings. Turn on *real-time filters
  only* if the filter will run on the robot.
* **Outliers in the objective.** One huge spike can dominate an RMSE. Use `mae`, or remove spikes
  with a median first.
* **Correlated noise.** All the theory above assumes white noise. If the residuals are correlated,
  model the correlated part as an extra state.

Next: [references and glossary](10-references.md).
