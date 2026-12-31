"""Feature drift checks: population stability index and two-sample KS test."""

import math
from bisect import bisect_right
from collections.abc import Mapping
from dataclasses import dataclass


def _as_floats(values, label):
    if isinstance(values, (str, bytes, Mapping)):
        raise ValueError(f"{label} must be an iterable of finite numbers")
    try:
        items = list(values)
    except TypeError:
        raise ValueError(f"{label} must be an iterable of finite numbers") from None
    if not items:
        raise ValueError(f"{label} must not be empty")
    floats = []
    for value in items:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{label} must contain only finite numbers")
        try:
            number = float(value)
        except OverflowError:
            raise ValueError(f"{label} must contain only finite numbers") from None
        if not math.isfinite(number):
            raise ValueError(f"{label} must contain only finite numbers")
        floats.append(number)
    return floats


def _quantile(ordered, q):
    position = (len(ordered) - 1) * q
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def population_stability_index(expected, actual, bins=10, eps=1e-6):
    """Population stability index between two samples.

    Bins are left-closed intervals cut at interior quantiles of ``expected``
    (linear interpolation, duplicate edges dropped); the first and last bins
    are open-ended. Proportions are clipped at ``eps`` before taking logs.
    """
    if isinstance(bins, bool) or not isinstance(bins, int) or bins < 2:
        raise ValueError("bins must be an integer of at least 2")
    if isinstance(eps, bool) or not isinstance(eps, (int, float)):
        raise ValueError("eps must be a number in (0, 1)")
    eps = float(eps)
    if not math.isfinite(eps) or not 0 < eps < 1:
        raise ValueError("eps must be a number in (0, 1)")
    expected_values = _as_floats(expected, "expected")
    actual_values = _as_floats(actual, "actual")

    ordered = sorted(expected_values)
    if ordered[0] == ordered[-1]:
        raise ValueError("expected must contain at least two distinct values")
    edges = sorted({_quantile(ordered, i / bins) for i in range(1, bins)})
    expected_counts = [0] * (len(edges) + 1)
    for value in expected_values:
        expected_counts[bisect_right(edges, value)] += 1
    actual_counts = [0] * (len(edges) + 1)
    for value in actual_values:
        actual_counts[bisect_right(edges, value)] += 1

    total = 0.0
    for expected_count, actual_count in zip(expected_counts, actual_counts):
        expected_share = max(expected_count / len(expected_values), eps)
        actual_share = max(actual_count / len(actual_values), eps)
        total += (actual_share - expected_share) * math.log(
            actual_share / expected_share
        )
    return total


def _kolmogorov_survival(lam):
    if lam <= 0.0:
        return 1.0
    if lam < 1.0:
        series = 0.0
        for k in range(1, 100):
            term = math.exp(-((2 * k - 1) ** 2) * math.pi**2 / (8.0 * lam * lam))
            series += term
            if term < 1e-16:
                break
        cdf = math.sqrt(2.0 * math.pi) / lam * series
        return min(1.0, max(0.0, 1.0 - cdf))
    series = 0.0
    for k in range(1, 101):
        term = math.exp(-2.0 * k * k * lam * lam)
        series += term if k % 2 else -term
        if term < 1e-16:
            break
    return min(1.0, max(0.0, 2.0 * series))


@dataclass(frozen=True)
class KSResult:
    statistic: float
    p_value: float


def ks_2samp(reference, current):
    """Two-sample Kolmogorov-Smirnov test.

    Returns the maximum distance between the empirical CDFs and an asymptotic
    p-value (Kolmogorov distribution with the Stephens small-sample correction).
    """
    a = sorted(_as_floats(reference, "reference"))
    b = sorted(_as_floats(current, "current"))
    n1, n2 = len(a), len(b)
    i = j = 0
    statistic = 0.0
    while i < n1 or j < n2:
        if i < n1 and (j == n2 or a[i] <= b[j]):
            value = a[i]
        else:
            value = b[j]
        while i < n1 and a[i] == value:
            i += 1
        while j < n2 and b[j] == value:
            j += 1
        distance = abs(i / n1 - j / n2)
        statistic = max(statistic, distance)
    n_eff = n1 * n2 / (n1 + n2)
    lam = (math.sqrt(n_eff) + 0.12 + 0.11 / math.sqrt(n_eff)) * statistic
    return KSResult(statistic=statistic, p_value=_kolmogorov_survival(lam))


@dataclass(frozen=True)
class DriftCheck:
    """Combined drift check: ``drifted`` is true when PSI exceeds the threshold
    or the KS p-value falls below alpha."""

    psi: float
    ks: float
    p_value: float
    drifted: bool


def check_drift(reference, current, psi_threshold=0.2, alpha=0.05):
    """Run PSI and KS on the same samples and flag drift.

    ``drifted`` is true when ``psi > psi_threshold`` or ``p_value < alpha``.
    Samples are materialized once, so generators work.
    """
    if isinstance(psi_threshold, bool) or not isinstance(psi_threshold, (int, float)):
        raise ValueError("psi_threshold must be a non-negative finite number")
    psi_threshold = float(psi_threshold)
    if not math.isfinite(psi_threshold) or psi_threshold < 0:
        raise ValueError("psi_threshold must be a non-negative finite number")
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)):
        raise ValueError("alpha must be a number in (0, 1)")
    alpha = float(alpha)
    if not math.isfinite(alpha) or not 0 < alpha < 1:
        raise ValueError("alpha must be a number in (0, 1)")
    reference_values = _as_floats(reference, "reference")
    current_values = _as_floats(current, "current")
    psi = population_stability_index(reference_values, current_values)
    ks = ks_2samp(reference_values, current_values)
    drifted = psi > psi_threshold or ks.p_value < alpha
    return DriftCheck(psi=psi, ks=ks.statistic, p_value=ks.p_value, drifted=drifted)
