# 2. Moving averages, median and Savitzky-Golay

Window filters look at the last $N$ samples (or $N$ samples centred on $k$) and combine them.
They are the simplest smoothers and a good baseline for everything else.

![Weights given to past samples by four smoothers.](images/f02_kernels.png)

## 2.1 Simple moving average (SMA)

$$
\hat x_k = \frac{1}{N}\sum_{i=0}^{N-1} z_{k-i}
$$

**Noise.** Averaging $N$ independent samples divides the noise variance by $N$, so the noise
standard deviation falls by $\sqrt N$. To halve the noise you need four times the window.

**Lag.** The average age of the samples in the window is $\frac{N-1}{2}$ samples. On a ramp of slope
$s$ per sample the SMA trails the truth by exactly $s\,\frac{N-1}{2}$.

**Frequency response.** The SMA is an FIR filter with $N$ equal taps:

$$
|H(f)| = \left|\frac{\sin(\pi f N/f_s)}{N\,\sin(\pi f/f_s)}\right|
$$

It has **notches** (zero gain) at every multiple of $f_s/N$, which makes the SMA excellent at
removing a known periodic disturbance (for example mains hum at 50 Hz with $N = f_s/50$), but its
side-lobes only fall slowly, so high-frequency noise leaks through.

![Frequency response of SMAs of three lengths, and an EMA with the same average sample age.](images/f02_sma_freq.png)

![Longer windows smooth more but lag more and erase fast oscillations.](images/f02_windows.png)

**Cost.** With a running sum, $S_k = S_{k-1} + z_k - z_{k-N}$, each sample costs one addition and one
subtraction, whatever $N$ is. Filterha uses a cumulative sum, which is the vectorised version of
the same idea. The first $N-1$ outputs use an expanding window so that there is no start-up dip.

> [!TIP]
> Set `centered=True` to centre the window on $k$. The lag disappears, but the filter becomes
> non-causal (offline only).

## 2.2 Weighted moving average (WMA)

Give newer samples more weight, linearly: weight $N$ for the newest sample down to 1 for the oldest.

$$
\hat x_k = \frac{\sum_{i=0}^{N-1} (N-i)\,z_{k-i}}{N(N+1)/2}
$$

| | SMA | WMA |
|---|---|---|
| Lag (samples) | $(N-1)/2$ | $(N-1)/3$ |
| Noise variance factor | $1/N$ | $\dfrac{2(2N+1)}{3N(N+1)}$ (about $4/(3N)$) |

For the same window, the WMA lags one third less and keeps about a third more noise variance.

## 2.3 Median filter

$$
\hat x_k = \operatorname{median}(z_{k-N+1}, \dots, z_k)
$$

A median is not moved by a few extreme values: a window of $N$ samples ignores up to $\frac{N-1}{2}$
outliers in a row. It also preserves sharp **edges** (steps), which linear filters always smear.

![On data with spikes, an SMA jumps with every outlier; the median does not.](images/f02_median.png)

The median is **non-linear**: it has no transfer function, and it removes Gaussian noise less
efficiently than a mean of the same length. A common pattern is a short median (to kill spikes)
followed by a linear smoother or a Kalman filter.

## 2.4 Savitzky-Golay

Instead of averaging, fit a polynomial of degree $p$ to the $N$ samples around $k$ by least
squares and take its value at the centre (Savitzky & Golay, 1964). The fit reduces to a fixed set
of convolution weights, so it is as cheap as an FIR filter.

* A polynomial can bend, so **peaks keep their height and width**, unlike with a moving average.
* The same fit gives smoothed **derivatives** for free (Filterha returns the first derivative as
  `extras["velocity"]`).
* The window is centred, so it is **non-causal**. Use it offline.

![A narrow and a wide peak smoothed by a centred SMA and by Savitzky-Golay of the same length.](images/f02_savgol.png)

Rules of thumb: the window must be odd and larger than $p+1$. Higher $p$ follows sharper features
but smooths less; $p = 2$ to $4$ covers most uses.

## 2.5 Choosing the window

| Goal | Start with |
|---|---|
| Remove white noise, signal slower than about $f_s/(4N)$ | SMA |
| Same, a bit less lag | WMA |
| Spikes, glitches, step-like signals | Median, $N = 2\times$(longest burst) $+1$ |
| Offline, keep peak shapes, need derivatives | Savitzky-Golay |
| Remove a periodic disturbance of period $P$ samples | SMA with $N = P$ |

```python
import filterha as fh

fh.MovingAverage(window=15).run(z)
fh.MedianFilter(window=7).run(z)
fh.SavitzkyGolay(window=31, polyorder=3).run(z, dt=0.01).extras["velocity"]
```

Next: [exponential smoothing](03-exponential-smoothing.md).
