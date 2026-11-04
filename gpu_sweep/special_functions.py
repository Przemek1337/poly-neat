"""Tail probabilities for the Friedman statistic and the Holm post-hoc z."""

from __future__ import annotations

import math

import torch


def chi_squared_survival(chi_squared_value: float, degrees_of_freedom: int) -> float:
    """Upper tail probability of the chi-squared distribution.

    Args:
        chi_squared_value: Observed statistic.
        degrees_of_freedom: Degrees of freedom.

    Returns:
        ``P(X > chi_squared_value)``, which is 1.0 for a non-positive statistic.
    """
    if chi_squared_value <= 0.0:
        return 1.0
    upper_tail = torch.special.gammaincc(
        torch.tensor(degrees_of_freedom / 2.0, dtype=torch.float64),
        torch.tensor(chi_squared_value / 2.0, dtype=torch.float64),
    )
    return float(upper_tail.item())


def standard_normal_two_tailed_p_value(z_value: float) -> float:
    """Two-tailed p-value of a standard normal statistic.

    Args:
        z_value: Observed z; the sign is irrelevant.

    Returns:
        ``P(|Z| > |z_value|)`` in ``[0, 1]``.
    """
    return math.erfc(abs(z_value) / math.sqrt(2.0))
