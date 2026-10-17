from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from benchmark_v2 import fit_source_equivalent_ridge, source_alpha_grid, source_inner_cv
from encodingmodel.ridge import RidgeCVEstimator


def negative_mse(y_true, y_pred):
    return -torch.nn.functional.mse_loss(y_pred, y_true)


def test_fast_ridge_matches_upstream_clip2brain() -> None:
    rng = np.random.RandomState(123)
    x_train = rng.normal(size=(80, 12)).astype(np.float64)
    weights = rng.normal(size=(12, 5))
    y_train = x_train @ weights + 0.2 * rng.normal(size=(80, 5)) + np.arange(5)
    x_test = rng.normal(size=(20, 12)).astype(np.float64)
    y_test = x_test @ weights + 0.2 * rng.normal(size=(20, 5)) + np.arange(5)
    alphas = source_alpha_grid(x_train.shape[1])
    cv = source_inner_cv(x_train.shape[0])

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    upstream = RidgeCVEstimator(
        torch.from_numpy(alphas).to(device),
        cv,
        negative_mse,
        scale_X=False,
    )
    upstream.fit(
        torch.from_numpy(x_train).to(device),
        torch.from_numpy(y_train).to(device),
    )
    expected = upstream.predict(torch.from_numpy(x_test).to(device)).cpu().numpy()
    actual = fit_source_equivalent_ridge(
        x_train,
        y_train,
        x_test,
        y_test,
        backend="numpy",
    )
    # Extremely small alphas can be numerically indistinguishable across the
    # two solvers. Test output equivalence rather than internal index identity.
    expected_correlation = np.array(
        [np.corrcoef(y_test[:, i], expected[:, i])[0, 1] for i in range(y_test.shape[1])]
    )
    np.testing.assert_allclose(actual.prediction, expected, rtol=1e-4, atol=2e-4)
    np.testing.assert_allclose(actual.correlation, expected_correlation, atol=1e-6)
