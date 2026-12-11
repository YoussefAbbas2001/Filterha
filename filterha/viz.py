"""Matplotlib helpers (static figures for reports and the docs)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .base import FilterResult

STYLE = Path(__file__).resolve().parents[1] / "assets" / "mpl_styles" / "filterha.mplstyle"
COLORS = {"ink": "#14213D", "cobalt": "#2B59C3", "amber": "#D98E04", "sample": "#8A94A6", "green": "#1F8A5B", "red": "#C2410C"}

__all__ = ["use_style", "plot_result", "FilterViz", "COLORS"]


def use_style():
    import matplotlib.pyplot as plt

    if STYLE.exists():
        plt.style.use(str(STYLE))


def plot_result(t, z, result: FilterResult, truth=None, ax=None, label=None, band=True, title=None):
    """Plot measurements, (truth) and a filter result on one axis."""
    import matplotlib.pyplot as plt

    ax = ax or plt.gca()
    ax.plot(t, z, ".", color=COLORS["sample"], ms=3, alpha=0.6, label="measured")
    if truth is not None:
        ax.plot(t, truth, "--", color=COLORS["ink"], lw=1.3, label="truth")
    if band and "std" in result.extras:
        s = result.extras["std"]
        ax.fill_between(t, result.estimate - 2 * s, result.estimate + 2 * s, color=COLORS["cobalt"], alpha=0.13, lw=0, label="±2σ")
    ax.plot(t, result.estimate, color=COLORS["cobalt"], lw=2.2, label=label or result.name or "estimate")
    if title:
        ax.set_title(title)
    ax.legend(loc="best")
    return ax


class FilterViz:
    """Backwards-compatible wrapper around :func:`plot_result`.

    ``FilterViz(z, result, t=None, truth=None).plot(save="out.png")``
    """

    def __init__(self, z, result: FilterResult, t=None, truth=None):
        self.z = np.asarray(z, float)
        self.result = result
        self.t = np.arange(len(self.z)) if t is None else np.asarray(t)
        self.truth = truth

    def plot(self, figsize=(12, 5), title=None, save=None, show=True):
        import matplotlib.pyplot as plt

        use_style()
        fig, ax = plt.subplots(figsize=figsize)
        plot_result(self.t, self.z, self.result, self.truth, ax=ax, title=title or self.result.name)
        if self.result.prediction is not None:
            ax.plot(self.t, self.result.prediction, ":", color=COLORS["amber"], lw=1.4, label="prediction")
            ax.legend()
        if save:
            Path(save).parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(save)
        if show:
            plt.show()
        return fig
