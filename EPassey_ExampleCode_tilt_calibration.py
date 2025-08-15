"""
Functions for Wee-g tilt calibration.

:author: Libby Passey

"""

import numpy as np
import pandas as pd
from scipy import optimize


# Define reference ellipsoid g value using WGS84
# Reference position: Mirador, Costa Rica (lat = 55.872086, long = -4.291158, h = 39)
G_ABSOLUTE = 9.774060794 * 100  # \Gal


def calibrate_g(angle: float, g_reference: float, c: float) -> float:
    """
    Input range of angles, reference g (WGS84), and constant.
    Output estimated g in Gal at angle.

    Parameters
    ----------
    angle:
        Tilt angle, in radians.
    g_reference:
        Value of g used as a reference baseline for measurement.
    c:
        Constant.

    Returns
    -------
     :
        Calibrated value of g.

    """

    return g_reference * np.cos(angle) + c


def tilt_increment_means(data: pd.DataFrame, variables: list[str]) -> pd.Series:
    """
    Calculate mean of specified variables for each unique MEASUREMENTID, which
    correspond to a tilt increment/step.

    Parameters
    ----------
    data:
        Dataframe of recorded data.
    variables:
        List of dataframe column names for which to calculate mean.

    """

    return data.groupby("MEASUREMENTID")[variables].mean()


def parabola(x, a, b, c):
    return a * x**2 + b * x + c


def fit_parabola(
    x: np.ndarray, y: np.ndarray, p0: list[float] = [1.0, 0.0, 0.0]
) -> tuple[np.ndarray, np.ndarray]:
    """Fit parabola to specified X and Y data."""

    return optimize.curve_fit(parabola, x, y, p0)


def calibrate_Wee_g(
    optimal_fit_parameters: list[float],
    tilt_means: np.ndarray,
    mems_voltage_means: np.ndarray,
) -> tuple[float, float, float, float]:
    """
    Calibrate the Wee-g based on parabolic fit to averaged tilt measurement data.

    Parameters
    ----------
    optimal_fit_parameters:
        Optimal parabolic parameters found using optimize.curve_fit.
    tilt_means:
        Mean tilt values for each step, corresponding to a MeasurementID.
    mems_voltage_means:
        Mean voltage values for each step, corresponding to a MeasurementID.

    Returns
    -------
    null:
        Minimum x value of the best-fitting parabola, represents the tilt null
        value for sensor levelling.
    voltage_min:
        Minimum y value of the best-fitting parabola, represents the minimum
        sensor output when levelled.
    g_est:
        Estimated gravity values at set tilt changes.
    calibration:
        Sensor calibration constant, from best-fitting linear function.

    """

    null = -optimal_fit_parameters[1] / (2 * optimal_fit_parameters[0])
    voltage_min = (
        optimal_fit_parameters[0] * null**2
        + optimal_fit_parameters[1] * null
        + optimal_fit_parameters[2]
    )

    # Normalise tilt values and convert to radians
    tilt_angle_radians = np.deg2rad(tilt_means - null)

    # Find estimated g, Gal
    g_est = calibrate_g(tilt_angle_radians, G_ABSOLUTE, voltage_min)

    # Calculate calibration value in Gal/V
    def linear_fit(x, m, c):
        return m * x + c

    optimal_linear_parameters, _ = optimize.curve_fit(
        linear_fit, mems_voltage_means, g_est, p0=[1, 0]
    )
    calibration = optimal_linear_parameters[0]

    return null, voltage_min, g_est, calibration
