"""All filter implementations."""

from .adaptive import OneEuroFilter
from .exponential import (
    ExponentialSmoothing,
    HoltLinear,
    HoltWinters,
    alpha_from_half_life,
    alpha_from_span,
    alpha_from_time_constant,
)
from .gh import GHFilter, GHKFilter, ScalerFilter, benedict_bordner_h, critically_damped_gh, kalata_gh
from .iir import FirstOrderLowPass, IIRFilter
from .kalman import (
    ExtendedKalmanFilter,
    KalmanFilter,
    KalmanSmoother1D,
    UnscentedKalmanFilter,
    continuous_white_noise,
    discrete_white_noise,
    kinematic_model,
)
from .moving_average import MedianFilter, MovingAverage, SavitzkyGolay, WeightedMovingAverage

__all__ = [
    "OneEuroFilter",
    "ExponentialSmoothing",
    "HoltLinear",
    "HoltWinters",
    "alpha_from_half_life",
    "alpha_from_span",
    "alpha_from_time_constant",
    "GHFilter",
    "GHKFilter",
    "ScalerFilter",
    "benedict_bordner_h",
    "critically_damped_gh",
    "kalata_gh",
    "FirstOrderLowPass",
    "IIRFilter",
    "ExtendedKalmanFilter",
    "KalmanFilter",
    "KalmanSmoother1D",
    "UnscentedKalmanFilter",
    "continuous_white_noise",
    "discrete_white_noise",
    "kinematic_model",
    "MedianFilter",
    "MovingAverage",
    "SavitzkyGolay",
    "WeightedMovingAverage",
]
