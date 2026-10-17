import numpy as np

from analyze_things_fmri1_reliability import reliability_strata, summarize_mask


def test_reliability_strata_use_fixed_percentage_thresholds() -> None:
    noise_ceiling = np.array([-1.0, 0.0, 1.0, 2.0, 2.1, 5.0, 5.1, 10.0])
    strata = reliability_strata(noise_ceiling)
    assert np.flatnonzero(strata["nc_positive"]).tolist() == [2, 3, 4, 5, 6, 7]
    assert np.flatnonzero(strata["nc_gt_2pct"]).tolist() == [4, 5, 6, 7]
    assert np.flatnonzero(strata["nc_gt_5pct"]).tolist() == [6, 7]
    assert np.flatnonzero(strata["top50pct"]).tolist() == [4, 5, 6, 7]


def test_nc_corrected_r2_uses_fractional_noise_ceiling_without_clipping() -> None:
    noise_ceiling = np.array([2.0, 5.0, 10.0])
    correlation = np.array([0.1, 0.2, 0.3])
    r2 = np.array([0.01, 0.05, 0.20])
    summary = summarize_mask(
        np.ones(3, dtype=bool), noise_ceiling, correlation, r2
    )
    expected = np.array([0.5, 1.0, 2.0])
    assert np.isclose(summary["mean_nc_corrected_r2"], expected.mean())
    assert np.isclose(summary["median_nc_corrected_r2"], np.median(expected))
    assert summary["mean_nc_corrected_r2"] > 1.0
