"""
Doppler shift utilities for underwater acoustic channels.

The Doppler shift due to AUV motion is:
    f_D = v / c_water * fc

The temporal correlation rho can be approximated via the Bessel function J0:
    rho = J0(2 * pi * f_D * Ts)

If scipy is unavailable, an exponential approximation is used:
    rho ≈ exp(-2 * pi * f_D * Ts)
"""

import numpy as np

# Speed of sound in water (m/s)
C_WATER = 1500.0


def compute_doppler_shift(v: float, fc: float, c_water: float = C_WATER) -> float:
    """
    Compute Doppler frequency shift.

    Args:
        v: relative velocity magnitude (m/s).
        fc: carrier frequency (Hz).
        c_water: speed of sound in water (m/s), default 1500.

    Returns:
        f_D: Doppler shift in Hz.
    """
    return v / c_water * fc


def approximate_rho_from_doppler(
    v: float,
    fc: float,
    Ts: float,
    c_water: float = C_WATER,
) -> float:
    """
    Approximate temporal correlation rho from physical parameters.

    Uses J0(2*pi*f_D*Ts) when scipy is available, else exp(-2*pi*f_D*Ts).

    Args:
        v: relative velocity (m/s).
        fc: carrier frequency (Hz).
        Ts: sampling interval / slot duration (s).
        c_water: speed of sound in water (m/s).

    Returns:
        rho: temporal correlation coefficient.
    """
    f_D = compute_doppler_shift(v, fc, c_water)
    arg = 2 * np.pi * f_D * Ts

    try:
        from scipy.special import j0
        rho = j0(arg)
    except ImportError:
        rho = float(np.exp(-arg))

    return max(0.0, min(1.0, rho))
