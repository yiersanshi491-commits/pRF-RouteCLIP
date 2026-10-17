"""Shared protocol utilities for source-faithful and controlled benchmarks."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from himalaya.backend import set_backend
from himalaya.ridge import RidgeCV
from sklearn.model_selection import PredefinedSplit, ShuffleSplit, train_test_split


PROTOCOL_ID = "benchmark_v2_clip2brain_ordered_15pct"
OUTER_TEST_SIZE = 0.15
OUTER_SEED = 42
INNER_VALIDATION_SIZE = 0.15
INNER_SEED = 42
N_ALPHAS = 100


@dataclass(frozen=True)
class RidgeResult:
    prediction: np.ndarray
    correlation: np.ndarray
    r2: np.ndarray
    best_alphas: np.ndarray


def source_order(nsd_ids: np.ndarray) -> np.ndarray:
    """Restore the NSD stimulus-table order used by upstream Clip2Brain."""
    ids = np.asarray(nsd_ids)
    if ids.ndim != 1:
        raise ValueError("NSD IDs must be one-dimensional")
    if np.unique(ids).size != ids.size:
        raise ValueError("NSD IDs must be unique within a subject")
    return np.argsort(ids, kind="stable")


def outer_split(
    n_samples: int,
    test_size: float = OUTER_TEST_SIZE,
    seed: int = OUTER_SEED,
) -> tuple[np.ndarray, np.ndarray]:
    indices = np.arange(n_samples)
    train, test = train_test_split(
        indices,
        test_size=test_size,
        random_state=seed,
    )
    return np.asarray(train), np.asarray(test)


def source_alpha_grid(feature_dim: int, n_alphas: int = N_ALPHAS) -> np.ndarray:
    """Return the dimension-dependent grid in encoding_model.ridge_cv."""
    if feature_dim <= 0:
        raise ValueError("feature_dim must be positive")
    upper_exponent = 0.5 * np.log10(feature_dim) + 8.0
    return np.logspace(-8.0, upper_exponent, n_alphas, dtype=np.float64)


def source_inner_cv(
    n_samples: int,
    validation_size: float = INNER_VALIDATION_SIZE,
    seed: int = INNER_SEED,
) -> PredefinedSplit:
    """Make the single validation split used by the source, with a fixed RNG."""
    indices = np.arange(n_samples)
    train, _ = next(
        ShuffleSplit(test_size=validation_size, random_state=seed).split(indices)
    )
    test_fold = np.zeros(n_samples, dtype=np.int32)
    test_fold[train] = -1
    return PredefinedSplit(test_fold)


def vertex_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    true_centered = y_true - y_true.mean(axis=0, keepdims=True)
    pred_centered = y_pred - y_pred.mean(axis=0, keepdims=True)
    numerator = np.sum(true_centered * pred_centered, axis=0)
    denominator = np.sqrt(
        np.sum(true_centered**2, axis=0) * np.sum(pred_centered**2, axis=0)
    )
    correlation = np.full(numerator.shape, np.nan, dtype=np.float64)
    np.divide(numerator, denominator, out=correlation, where=denominator > 0)

    total = np.sum(true_centered**2, axis=0)
    residual = np.sum((y_true - y_pred) ** 2, axis=0)
    r2 = np.full(total.shape, np.nan, dtype=np.float64)
    np.divide(residual, total, out=r2, where=total > 0)
    return correlation, 1.0 - r2


def _to_numpy(value) -> np.ndarray:
    if isinstance(value, np.ndarray):
        return value
    if hasattr(value, "detach"):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def fit_source_equivalent_ridge(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    *,
    inner_seed: int = INNER_SEED,
    n_alphas: int = N_ALPHAS,
    target_batch_size: int = 512,
    alpha_batch_size: int = 10,
    backend: str = "torch_cuda",
) -> RidgeResult:
    """Fit a fast numerical equivalent of the upstream Clip2Brain ridge path."""
    x_train = np.asarray(x_train, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64)
    x_test = np.asarray(x_test, dtype=np.float64)
    y_test = np.asarray(y_test, dtype=np.float64)
    if x_train.shape[0] != y_train.shape[0]:
        raise ValueError("Training feature/response row mismatch")
    if x_test.shape[0] != y_test.shape[0]:
        raise ValueError("Test feature/response row mismatch")

    selected_backend = set_backend(backend, on_error="warn")
    alphas = source_alpha_grid(x_train.shape[1], n_alphas=n_alphas)
    model = RidgeCV(
        alphas=alphas,
        fit_intercept=True,
        cv=source_inner_cv(x_train.shape[0], seed=inner_seed),
        Y_in_cpu=False,
        solver_params={
            "n_targets_batch": target_batch_size,
            "n_targets_batch_refit": target_batch_size,
            "n_alphas_batch": alpha_batch_size,
        },
    )
    model.fit(x_train, y_train)
    prediction = _to_numpy(model.predict(x_test)).astype(np.float64, copy=False)
    correlation, r2 = vertex_metrics(y_test, prediction)
    best_alphas = _to_numpy(model.best_alphas_).astype(np.float64, copy=False)
    if selected_backend.name == "numpy":
        prediction = np.asarray(prediction)
    return RidgeResult(
        prediction=prediction,
        correlation=correlation,
        r2=r2,
        best_alphas=best_alphas,
    )
