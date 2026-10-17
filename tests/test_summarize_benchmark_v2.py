import numpy as np

from summarize_benchmark_v2_eight_subjects import exact_sign_flip_p


def test_exact_sign_flip_all_positive_eight_subjects():
    values = np.arange(1, 9, dtype=np.float64)
    assert exact_sign_flip_p(values) == 2 / 256


def test_exact_sign_flip_is_two_sided_and_sign_symmetric():
    values = np.array([0.4, -0.1, 0.2], dtype=np.float64)
    assert exact_sign_flip_p(values) == exact_sign_flip_p(-values)
