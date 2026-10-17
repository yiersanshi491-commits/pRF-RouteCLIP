import numpy as np

from summarize_benchmark_v2_roi import exact_sign_flip_p, holm_adjust


def test_exact_sign_flip_all_positive_eight_subjects():
    values = np.arange(1.0, 9.0)
    assert exact_sign_flip_p(values) == 2 / 256


def test_holm_adjust_known_family():
    raw = np.asarray([0.01, 0.04, 0.03, 0.20])
    expected = np.asarray([0.04, 0.09, 0.09, 0.20])
    np.testing.assert_allclose(holm_adjust(raw), expected)


def test_holm_adjust_is_order_invariant():
    raw = np.asarray([0.2, 0.001, 0.04, 0.02])
    permutation = np.asarray([2, 0, 3, 1])
    adjusted = holm_adjust(raw)
    permuted = holm_adjust(raw[permutation])
    np.testing.assert_allclose(permuted, adjusted[permutation])
