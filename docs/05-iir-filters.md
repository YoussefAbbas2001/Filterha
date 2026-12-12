# 5. Classical IIR filters

When you can describe the noise as "everything above $f_c$ Hz" (or below, or inside a band), design
the filter directly in the frequency domain. These are the filters of audio, vibration analysis and
biomedical signals.

## 5.1 The first-order RC low-pass

An analog RC circuit obeys $RC\,\dot y + y = u$. Discretising with step $\Delta t$:

$$
\hat x_k = \hat x_{k-1} + a\,(z_k - \hat x_{k-1}), \qquad a = \frac{\Delta t}{RC + \Delta t}, \qquad RC = \frac{1}{2\pi f_c}
$$

This is the EMA again, but with a knob in Hertz that stays meaningful when the sample rate changes:
`FirstOrderLowPass(cutoff_hz=2.0)`. Its gain falls by 20 dB per decade above $f_c$, which is gentle.
For a sharper separation between signal and noise, use a higher order.

## 5.2 Higher-order designs

All of the following are designed by SciPy from an analog prototype through the bilinear
transform, and run as cascaded second-order sections (`sos`), which stay numerically stable even at
high orders.

| Design | Pass-band | Stop-band | Phase / transient | Use it for |
|---|---|---|---|---|
| **Butterworth** | maximally flat | monotonic | moderate overshoot | the default choice |
| **Chebyshev I** | ripple (`ripple_db`) | monotonic, steeper | more ringing | sharper cut, some ripple is acceptable |
| **Chebyshev II** | flat | ripple, floor at `stop_db` | | flat pass-band with a sharp edge |
| **Elliptic** | ripple | ripple | most ringing | the sharpest transition for a given order |
| **Bessel** | soft roll-off | monotonic | nearly linear phase, no overshoot | preserving waveform shape (pulses, steps) |

![Order-4 low-pass designs with the same cutoff: gain and group delay.](images/f05_designs.png)

![Butterworth filters of increasing order: steeper roll-off, but more delay and ringing.](images/f05_order.png)

Key relationships:

* each order adds 20 dB/decade of roll-off (Butterworth: $-20n$ dB/decade);
* higher order means **more group delay** and more ringing on steps;
* the group delay peaks near the cutoff for sharp designs (Chebyshev, elliptic), which distorts
  signals with energy near $f_c$.

> [!IMPORTANT]
> In `IIRFilter`, `cutoff` is a **fraction of the Nyquist frequency** $f_s/2$, as in
> `scipy.signal`. With $f_s = 100$ Hz, `cutoff=0.1` means 5 Hz. The Frequency response page shows the
> result in Hz for the sample rate you enter.

## 5.3 Zero-phase filtering

Running a filter forwards, then backwards over the reversed output (`scipy.signal.sosfiltfilt`):

* cancels the phase completely: **no lag** at any frequency;
* squares the magnitude response: twice the attenuation in dB;
* needs the whole recording, so it is non-causal.

Set `zero_phase=True` for offline analysis (see the figure in [chapter 1](01-fundamentals.md)).

## 5.4 Start-up transients

A recursive filter starting from zero state shows a large transient when the signal does not
start at zero. Filterha initialises every low-pass IIR in its steady state for the first sample
(`sosfilt_zi`), so the output starts on the data.

## 5.5 Poles, zeros and stability

Every LTI filter can be written by its zeros $q_i$ and poles $p_j$:

$$
H(z) = K\,\frac{\prod_i (1 - q_i z^{-1})}{\prod_j (1 - p_j z^{-1})}
$$

A causal filter is stable when **all poles are inside the unit circle**. Poles close to the circle
mean long memory, narrow bandwidth, and long delay. The **Frequency response → Poles & zeros** tab
plots them for any LTI filter in Filterha, including the steady-state Kalman filter.

```python
import filterha as fh

lp = fh.IIRFilter(design="butter", order=4, cutoff=0.1)  # 0.1 × Nyquist
hp = fh.IIRFilter(design="butter", order=2, cutoff=0.01, btype="highpass")  # remove drift
offline = fh.IIRFilter(design="bessel", order=4, cutoff=0.05, zero_phase=True)
fh.frequency_response(lp, dt=0.01)  # (freq_hz, complex H)
fh.cutoff_frequency(lp, dt=0.01)  # -3 dB point in Hz
```

Next: [adaptive filters](06-adaptive-filters.md).
