from collections import defaultdict

import streamlit as st
from ui import theme as th

import filterha as fh

th.header(
    "Which filter?",
    "Describe your signal and constraints. You get a ranked short list with the reasons behind it. "
    "Then confirm on your own data with Compare & auto-select.",
)

q_left, q_right = st.columns(2, gap="large")
with q_left:
    rt = st.radio("When do you need the estimate?", ["Live, sample by sample", "Afterwards, I have the whole recording"], key="g_rt")
    shape = st.radio(
        "What does the true signal do?",
        [
            "Hovers around a slowly changing level",
            "Moves with a steady trend (ramps)",
            "Accelerates, brakes, maneuvers",
            "Repeats with a known period",
            "Jumps between levels (sharp edges)",
            "Oscillates; I care about certain frequencies",
        ],
        key="g_shape",
    )
    noise = st.radio(
        "What does the noise look like?",
        ["Small random jitter", "Occasional big spikes or glitches", "Hum or vibration in a known frequency band", "Not sure"],
        key="g_noise",
    )
with q_right:
    needs = st.multiselect(
        "Besides the smoothed value, do you need...",
        ["Velocity / rate of change", "Confidence bounds (± σ)", "Forecasts", "Fusing several sensors", "Handling missing samples"],
        key="g_needs",
    )
    model = st.radio("Can you describe the motion and the sensor noise level?", ["Yes, roughly", "No"], key="g_model")
    cpu = st.radio("Compute budget", ["Tiny microcontroller", "Normal computer"], index=1, key="g_cpu")
    human = st.checkbox("The signal comes from a person (pointer, hand, head tracking)", key="g_human")

S = defaultdict(float)
R = defaultdict(list)


def vote(keys, w, why):
    for k in keys:
        S[k] += w
        R[k].append(why)


live = rt.startswith("Live")
if live:
    for k in ("savgol",):
        S[k] -= 10
    vote(["ema", "kalman", "gh", "one_euro", "rc"], 0.5, "runs sample by sample")
else:
    vote(["savgol"], 1.5, "offline: a centred window has no lag")
    vote(["kalman"], 1.5, "offline: the RTS smoother gives the optimal estimate")
    vote(["iir"], 1.0, "offline: zero-phase filtering removes phase lag")

if shape.startswith("Hovers"):
    vote(["ema", "rc", "sma"], 2, "a level signal needs no motion model")
    vote(["kalman"], 1.5, "a constant (random-walk) Kalman model fits a wandering level")
elif shape.startswith("Moves with"):
    vote(["gh", "holt", "kalman"], 3, "tracks a ramp without steady-state lag")
    S["ema"] -= 1
    R["ema"].append("lags behind a ramp by (1−α)/α samples × slope")
elif shape.startswith("Accelerates"):
    vote(["kalman"], 3, "a constant-acceleration model follows maneuvers")
    vote(["ghk"], 2.5, "the acceleration term removes lag in turns and braking")
    vote(["one_euro"], 1, "raises its cutoff when the signal moves fast")
elif shape.startswith("Repeats"):
    vote(["holt_winters"], 4, "models the repeating season explicitly")
    vote(["savgol"], 1, "keeps peak shapes")
elif shape.startswith("Jumps"):
    vote(["median"], 3, "keeps edges sharp")
    vote(["one_euro"], 2, "fast reaction to jumps, smooth on the plateaus")
    vote(["savgol"], 1, "preserves sharp features better than averaging")
else:
    vote(["iir"], 4, "designed directly in the frequency domain")
    vote(["rc"], 1.5, "simple low-pass with a cutoff in Hz")
    vote(["savgol"], 1, "flat pass-band, keeps peaks")

if noise.startswith("Occasional"):
    vote(["median"], 4, "a median ignores outliers that would drag an average")
    for k in ("sma", "ema", "iir"):
        S[k] -= 1
elif noise.startswith("Hum"):
    vote(["iir"], 3, "a stop band can remove a specific frequency range")
elif noise.startswith("Small"):
    vote(["kalman", "ema", "sma"], 1, "well suited to white noise")

if "Velocity / rate of change" in needs:
    vote(["kalman", "gh", "ghk", "holt"], 2, "estimates the rate as a state")
    vote(["savgol"], 1, "can return a smoothed derivative")
if "Confidence bounds (± σ)" in needs:
    vote(["kalman"], 4, "reports its own uncertainty (covariance)")
if "Forecasts" in needs:
    vote(["holt", "holt_winters", "kalman"], 2, "has a model that can be run forward")
if "Fusing several sensors" in needs:
    vote(["kalman"], 4, "fuses any number of sensors (see Kalman lab: IMU fusion)")
if "Handling missing samples" in needs:
    vote(["kalman"], 2, "predicts through gaps and widens its uncertainty")
    vote(["gh", "ghk", "holt", "one_euro"], 1, "can coast on its prediction through gaps")

if model.startswith("Yes"):
    vote(["kalman"], 2, "your model and noise levels map directly to F, Q and R")
else:
    vote(["ema", "one_euro", "sma", "median"], 1, "few, intuitive knobs")
if cpu.startswith("Tiny"):
    vote(["ema", "rc", "gh", "scaler"], 2, "a few multiply-adds per sample, almost no memory")
    S["kalman"] -= 0.5
    S["savgol"] -= 2
if human:
    vote(["one_euro"], 4, "designed for human input: low jitter at rest, low lag in motion")

ranked = sorted((k for k in S if k in fh.REGISTRY), key=lambda k: -S[k])[:4]

st.divider()
st.subheader("Your short list")
for i, k in enumerate(ranked):
    spec = fh.REGISTRY[k]
    with st.container(border=True):
        c1, c2 = st.columns([0.75, 0.25])
        with c1:
            st.markdown(f"**{i + 1}. {spec.name}**  \n<span style='color:#4A5672'>{spec.summary}</span>", unsafe_allow_html=True)
            reasons = [r for r in dict.fromkeys(R[k]) if not r.startswith("lags")]
            if reasons:
                st.markdown("Why: " + "; ".join(reasons) + ".")
        with c2:
            if st.button("Try it in the playground", key=f"g_try_{k}", width="stretch"):
                st.session_state["p_pg_filter"] = k
                st.switch_page("views/playground.py")
            if st.button("Read the theory", key=f"g_doc_{k}", width="stretch"):
                st.session_state["p_doc"] = spec.doc
                st.switch_page("views/docs.py")

with st.expander("The rules of thumb behind this list"):
    st.markdown(
        """
| Situation | First choice | Why |
|---|---|---|
| White noise on a slow level | EMA / RC low-pass | One multiply-add, one knob |
| Ramps or steady motion | g-h, Holt, Kalman (constant velocity) | A velocity state removes ramp lag |
| Maneuvers, acceleration | Kalman (constant acceleration), g-h-k | Acceleration state |
| Spikes, glitches | Median | Outliers do not move a median |
| Periodic data | Holt-Winters | Explicit seasonal component |
| Known frequency bands | Butterworth / Chebyshev / elliptic IIR | Designed in the frequency domain |
| Human input | One Euro | Adaptive cutoff |
| Offline, best possible | Savitzky-Golay, zero-phase IIR, RTS smoother | Use future samples, no lag |
| Several sensors, need ± bounds | Kalman | Optimal fusion with covariance |
"""
    )
