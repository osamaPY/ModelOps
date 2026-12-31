import math

import pytest

from modelops import (
    DriftCheck,
    KSResult,
    check_drift,
    ks_2samp,
    population_stability_index,
)


def test_psi_is_zero_for_identical_samples():
    sample = [1.0, 2.0, 3.0, 4.0, 5.0]
    assert population_stability_index(sample, sample, bins=5) == 0.0


def test_psi_matches_manual_formula_for_two_bins():
    expected = list(range(10))
    actual = [0] * 10
    eps = 1e-6
    manual = (1.0 - 0.5) * math.log(1.0 / 0.5) + (eps - 0.5) * math.log(eps / 0.5)
    assert population_stability_index(expected, actual, bins=2, eps=eps) == pytest.approx(
        manual
    )


def test_psi_matches_manual_formula_with_shifted_counts():
    expected = list(range(10))
    actual = list(range(2, 12))
    eps = 1e-6
    manual = (eps - 0.2) * math.log(eps / 0.2) + (0.4 - 0.2) * math.log(0.4 / 0.2)
    assert population_stability_index(expected, actual, bins=5, eps=eps) == pytest.approx(
        manual
    )


def test_psi_rejects_constant_expected():
    with pytest.raises(ValueError):
        population_stability_index([5.0] * 10, [5.0] * 10)


def test_psi_counts_out_of_range_values_in_extreme_bins():
    expected = list(range(10))
    low = population_stability_index(expected, [0] * 10, bins=2)
    high = population_stability_index(expected, [100] * 10, bins=2)
    assert high == pytest.approx(low)


def test_psi_grows_with_shift():
    reference = [i / 100 for i in range(100)]
    small = [x + 0.01 for x in reference]
    large = [x + 0.25 for x in reference]
    small_psi = population_stability_index(reference, small)
    large_psi = population_stability_index(reference, large)
    assert 0 < small_psi < large_psi
    assert large_psi > 1


def test_psi_ignores_actual_order_and_accepts_generators():
    expected = list(range(10))
    actual = list(range(2, 12))
    ordered = population_stability_index(expected, actual)
    shuffled = population_stability_index(
        (x for x in reversed(expected)), (x for x in reversed(actual))
    )
    assert shuffled == pytest.approx(ordered)


@pytest.mark.parametrize(
    "expected,actual",
    [
        ([], [1]),
        ([1], []),
        ([1], [True]),
        ([1], ["1"]),
        ([1], [math.nan]),
        ([1], [math.inf]),
        ("12", [1]),
        ({"a": 1}, [1]),
        ([1], None),
        ([1], 5),
        ([1], [10**400]),
    ],
)
def test_psi_rejects_bad_samples(expected, actual):
    with pytest.raises(ValueError):
        population_stability_index(expected, actual)


@pytest.mark.parametrize("bins", [1, 0, -2, True, 2.5, "2"])
def test_psi_rejects_bad_bin_count(bins):
    with pytest.raises(ValueError):
        population_stability_index([1, 2], [1, 2], bins=bins)


@pytest.mark.parametrize("eps", [0, 1, -0.1, 1.5, math.nan, math.inf, True, "1e-6"])
def test_psi_rejects_bad_eps(eps):
    with pytest.raises(ValueError):
        population_stability_index([1, 2], [1, 2], eps=eps)


def test_ks_identical_samples():
    result = ks_2samp([1, 2, 3], [1, 2, 3])
    assert isinstance(result, KSResult)
    assert result.statistic == 0.0
    assert result.p_value == 1.0


def test_ks_result_is_frozen():
    result = ks_2samp([1], [2])
    with pytest.raises(AttributeError):
        result.statistic = 0.0


def test_ks_disjoint_samples():
    result = ks_2samp([1, 2, 3], [4, 5, 6])
    assert result.statistic == 1.0
    assert result.p_value == pytest.approx(0.03262165165202117)


def test_ks_handles_ties():
    result = ks_2samp([1, 1, 2], [1, 2, 2])
    assert result.statistic == pytest.approx(1 / 3)
    assert result.p_value == pytest.approx(0.9762126488644778)


def test_ks_statistic_is_scale_invariant():
    base = ks_2samp([1, 2, 3], [2, 3, 4])
    scaled = ks_2samp([10, 20, 30], [20, 30, 40])
    assert scaled.statistic == pytest.approx(base.statistic)
    assert scaled.p_value == pytest.approx(base.p_value)


def test_ks_detects_large_shift():
    reference = list(range(100))
    shifted = [x + 50 for x in reference]
    result = ks_2samp(reference, shifted)
    assert result.statistic == pytest.approx(0.5)
    assert result.p_value < 1e-6


def test_ks_single_element_and_constant_samples():
    same = ks_2samp([1.0], [1.0])
    assert same.statistic == 0.0 and same.p_value == 1.0
    different = ks_2samp([1.0], [2.0])
    assert different.statistic == 1.0
    assert 0.0 <= different.p_value <= 1.0
    constants = ks_2samp([5, 5, 5], [5, 5, 5])
    assert constants.statistic == 0.0 and constants.p_value == 1.0


def test_ks_accepts_generators():
    result = ks_2samp((x for x in [1, 2, 3]), (x for x in [4, 5, 6]))
    assert result.statistic == 1.0


@pytest.mark.parametrize(
    "reference,current",
    [
        ([], [1]),
        ([1], []),
        ([1], [True]),
        ([1], ["1"]),
        ([1], [math.nan]),
        ([1], [math.inf]),
        ("12", [1]),
        ({"a": 1}, [1]),
        ([1], None),
        ([1], 5),
        ([1], [10**400]),
    ],
)
def test_ks_rejects_bad_samples(reference, current):
    with pytest.raises(ValueError):
        ks_2samp(reference, current)


def test_check_drift_identical_samples():
    sample = list(range(10))
    result = check_drift(sample, sample)
    assert isinstance(result, DriftCheck)
    assert result.psi == 0.0
    assert result.ks == 0.0
    assert result.p_value == 1.0
    assert result.drifted is False


def test_check_drift_matches_psi_and_ks():
    reference = [i / 100 for i in range(100)]
    shifted = [x + 0.25 for x in reference]
    result = check_drift(reference, shifted)
    assert result.psi == population_stability_index(reference, shifted)
    ks = ks_2samp(reference, shifted)
    assert result.ks == ks.statistic
    assert result.p_value == ks.p_value
    assert result.drifted is True


def test_check_drift_flags_either_test():
    reference = [i / 100 for i in range(100)]
    shifted = [x + 0.25 for x in reference]
    ks_only = check_drift(reference, shifted, psi_threshold=100, alpha=0.05)
    psi_only = check_drift(reference, shifted, psi_threshold=0.1, alpha=1e-6)
    neither = check_drift(reference, shifted, psi_threshold=100, alpha=1e-6)
    assert ks_only.drifted is True
    assert psi_only.drifted is True
    assert neither.drifted is False


def test_check_drift_zero_threshold_does_not_flag_identical_samples():
    sample = list(range(10))
    assert check_drift(sample, sample, psi_threshold=0).drifted is False


def test_check_drift_accepts_generators():
    reference = list(range(10))
    current = list(range(2, 12))
    expected = check_drift(reference, current)
    actual = check_drift((x for x in reference), (x for x in current))
    assert actual == expected


def test_check_drift_result_is_frozen():
    result = check_drift([1, 2, 3], [1, 2, 3])
    with pytest.raises(AttributeError):
        result.drifted = True


@pytest.mark.parametrize("threshold", [-0.1, math.nan, math.inf, True, "0.2", None])
def test_check_drift_rejects_bad_psi_threshold(threshold):
    with pytest.raises(ValueError):
        check_drift([1, 2, 3], [1, 2, 3], psi_threshold=threshold)


@pytest.mark.parametrize(
    "alpha", [0, 1, -0.1, 1.1, math.nan, math.inf, True, "0.05", None]
)
def test_check_drift_rejects_bad_alpha(alpha):
    with pytest.raises(ValueError):
        check_drift([1, 2, 3], [1, 2, 3], alpha=alpha)


@pytest.mark.parametrize(
    "reference,current",
    [
        ([], [1]),
        ([1], []),
        ([1], [True]),
        ([1], [math.nan]),
        ("12", [1]),
        ([1], None),
        ([1] * 5, [1, 2]),
        ([1], [10**400]),
    ],
)
def test_check_drift_rejects_bad_samples(reference, current):
    with pytest.raises(ValueError):
        check_drift(reference, current)
