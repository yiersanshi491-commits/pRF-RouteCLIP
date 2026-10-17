"""Numerically auditable helpers for the canonical Deepnet-fwRF baseline.

The original implementation remains in ``_external/fwrf``.  This module ports
the tensor algebra to current NumPy/PyTorch while loading the official Gaussian
mass implementation directly from that checkout for equivalence checks.
"""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch


REFERENCE_VIEW_DEGREES = 20.0
ALGORITHMIC_VIEW_DEGREES = 8.4
FEATURE_COUNT = 4424
CENTER_COUNT = 15
SIGMA_COUNT = 10
CANDIDATE_COUNT = CENTER_COUNT * CENTER_COUNT * SIGMA_COUNT
EPOCHS = 20
SAMPLE_BATCH_SIZE = 200
LEARNING_RATE = 1e-4

CONV_CHANNELS = {
    55: 96,
    27: 256,
    13: 384 + 384 + 256,
}
FC_KEEP = {"fc6": 1024, "fc7": 1024, "fc8": 1000}


@dataclass(frozen=True)
class CandidateGrid:
    x: np.ndarray
    y: np.ndarray
    sigma: np.ndarray

    def __post_init__(self) -> None:
        if not (self.x.shape == self.y.shape == self.sigma.shape):
            raise ValueError("Candidate arrays must have identical shapes")

    def __len__(self) -> int:
        return int(self.x.size)


@dataclass(frozen=True)
class SelectionResult:
    best_candidate: np.ndarray
    best_epoch: np.ndarray
    best_mse: np.ndarray
    best_weights: np.ndarray
    best_bias: np.ndarray


def canonical_grid(view_degrees: float = ALGORITHMIC_VIEW_DEGREES) -> CandidateGrid:
    """Return the paper's 15 x 15 x 10 grid scaled to the stimulus aperture."""
    if view_degrees <= 0:
        raise ValueError("view_degrees must be positive")
    # Match the official fwrf.linspace(n, right_bound=False): divide the full
    # field into n bins and place one center at each bin midpoint.
    spacing = view_degrees / CENTER_COUNT
    center_min = (spacing - view_degrees) / 2.0
    centers = (
        center_min + np.arange(CENTER_COUNT, dtype=np.float64) * spacing
    ).astype(np.float32)
    scale = view_degrees / REFERENCE_VIEW_DEGREES
    sigmas = np.geomspace(0.7, 8.0, SIGMA_COUNT).astype(np.float32) * scale
    x, y, sigma = np.meshgrid(centers, centers, sigmas, indexing="ij")
    return CandidateGrid(x.ravel(), y.ravel(), sigma.ravel())


def load_official_numpy_utility(fwrf_checkout: Path):
    """Load the Python-3-compatible official Gaussian utility by file path."""
    source = fwrf_checkout / "src" / "numpy_utility.py"
    if not source.exists():
        raise FileNotFoundError(source)
    spec = importlib.util.spec_from_file_location("official_fwrf_numpy_utility", source)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {source}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def official_gaussian_banks(
    grid: CandidateGrid,
    spatial_sizes: tuple[int, ...],
    view_degrees: float,
    fwrf_checkout: Path,
) -> dict[int, np.ndarray]:
    """Build candidate masks with the unmodified official fwRF helper."""
    utility = load_official_numpy_utility(fwrf_checkout)
    banks: dict[int, np.ndarray] = {}
    for size in sorted(set(spatial_sizes)):
        _, _, weights = utility.make_gaussian_mass_stack(
            grid.x,
            grid.y,
            grid.sigma,
            size,
            size=view_degrees,
            dtype=np.float32,
        )
        banks[size] = np.asarray(weights, dtype=np.float32)
    return banks


def pool_feature_maps(
    feature_maps: list[np.ndarray],
    gaussian_banks: dict[int, np.ndarray],
    candidate_slice: slice,
    fc_indices: dict[str, np.ndarray],
    device: torch.device,
) -> np.ndarray:
    """Pool CaffeNet activations for one candidate batch.

    ``feature_maps`` must be conv1..conv5, fc6..fc8 in that order.  The return
    shape follows the official model-space tensor without singleton axes:
    samples x 4424 features x candidates.
    """
    if len(feature_maps) != 8:
        raise ValueError("Expected conv1..conv5 and fc6..fc8")
    pooled: list[torch.Tensor] = []
    with torch.inference_mode():
        for fmap in feature_maps[:5]:
            if fmap.ndim != 4 or fmap.shape[-1] != fmap.shape[-2]:
                raise ValueError(f"Invalid convolutional feature map {fmap.shape}")
            weights = gaussian_banks[int(fmap.shape[-1])][candidate_slice]
            fmap_t = torch.as_tensor(fmap, dtype=torch.float32, device=device)
            weights_t = torch.as_tensor(weights, dtype=torch.float32, device=device)
            pooled.append(torch.einsum("nchw,ghw->ncg", fmap_t, weights_t))

        candidate_count = pooled[0].shape[-1]
        for name, fmap in zip(("fc6", "fc7", "fc8"), feature_maps[5:]):
            values = np.asarray(fmap).reshape(fmap.shape[0], -1)
            selected = values[:, fc_indices[name]]
            tensor = torch.as_tensor(selected, dtype=torch.float32, device=device)
            pooled.append(tensor.unsqueeze(-1).expand(-1, -1, candidate_count))

        model_space = torch.cat(pooled, dim=1)
        if model_space.shape[1] != FEATURE_COUNT:
            raise ValueError(
                f"Expected {FEATURE_COUNT} features, got {model_space.shape[1]}"
            )
        model_space = torch.log1p(torch.sqrt(torch.abs(model_space)))
        return model_space.cpu().numpy()


def variance_selected_fc_indices(
    feature_maps: list[np.ndarray], training_indices: np.ndarray
) -> dict[str, np.ndarray]:
    """Select FC units using the complete source training set.

    The published implementation performs this unsupervised selection before
    splitting the training responses into SGD-fit and model-selection rows.
    """
    result: dict[str, np.ndarray] = {}
    for name, fmap in zip(("fc6", "fc7", "fc8"), feature_maps[5:]):
        values = np.asarray(fmap).reshape(fmap.shape[0], -1)
        keep = FC_KEEP[name]
        if values.shape[1] < keep:
            raise ValueError(f"{name} has only {values.shape[1]} units")
        if values.shape[1] == keep:
            result[name] = np.arange(keep, dtype=np.int64)
            continue
        variance = np.var(values[training_indices], axis=0)
        result[name] = np.argsort(variance)[-keep:].astype(np.int64)
    return result


def streaming_fit_statistics(
    model_space: np.ndarray,
    training_indices: np.ndarray,
    *,
    sample_batch_size: int = 128,
    epsilon: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute source-style float64 mean/std without materializing all rows."""
    indices = np.asarray(training_indices, dtype=np.int64)
    if indices.ndim != 1 or indices.size == 0:
        raise ValueError("training_indices must be a non-empty vector")
    total = np.zeros(model_space.shape[1:], dtype=np.float64)
    for start in range(0, indices.size, sample_batch_size):
        rows = indices[start : start + sample_batch_size]
        total += np.sum(model_space[rows], axis=0, dtype=np.float64)
    mean64 = total / indices.size

    squared = np.zeros_like(total)
    for start in range(0, indices.size, sample_batch_size):
        rows = indices[start : start + sample_batch_size]
        difference = np.asarray(model_space[rows], dtype=np.float64) - mean64
        squared += np.sum(difference * difference, axis=0, dtype=np.float64)
    std64 = np.sqrt(squared / indices.size) + epsilon
    mean = mean64.astype(np.float32)
    std = std64.astype(np.float32)
    if not np.all(np.isfinite(mean)) or not np.all(np.isfinite(std)):
        raise ValueError("Non-finite model-space statistics")
    return mean, std


def pool_feature_maps_streaming(
    feature_maps: list[np.ndarray],
    gaussian_banks: dict[int, np.ndarray],
    candidate_slice: slice,
    fc_indices: dict[str, np.ndarray],
    destination: np.ndarray,
    *,
    sample_indices: np.ndarray | None = None,
    sample_batch_size: int = 64,
    device: torch.device | None = None,
) -> None:
    """Stream a candidate block into a disk-backed model-space array."""
    if len(feature_maps) != 8:
        raise ValueError("Expected conv1..conv5 and fc6..fc8")
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if sample_indices is None:
        indices = np.arange(feature_maps[0].shape[0], dtype=np.int64)
    else:
        indices = np.asarray(sample_indices, dtype=np.int64)
    candidate_count = len(range(*candidate_slice.indices(CANDIDATE_COUNT)))
    if destination.shape != (indices.size, FEATURE_COUNT, candidate_count):
        raise ValueError(
            "Destination shape must be samples x 4424 features x candidates"
        )

    feature_offset = 0
    with torch.inference_mode():
        for fmap in feature_maps[:5]:
            if fmap.ndim != 4 or fmap.shape[-1] != fmap.shape[-2]:
                raise ValueError(f"Invalid convolutional feature map {fmap.shape}")
            channels = fmap.shape[1]
            weights_t = torch.as_tensor(
                gaussian_banks[int(fmap.shape[-1])][candidate_slice],
                dtype=torch.float32,
                device=device,
            )
            for start in range(0, indices.size, sample_batch_size):
                stop = min(start + sample_batch_size, indices.size)
                values_t = torch.as_tensor(
                    np.asarray(fmap[indices[start:stop]], dtype=np.float32),
                    device=device,
                )
                pooled = torch.einsum("nchw,ghw->ncg", values_t, weights_t)
                pooled = torch.log1p(torch.sqrt(torch.abs(pooled)))
                destination[start:stop, feature_offset : feature_offset + channels] = (
                    pooled.cpu().numpy()
                )
            feature_offset += channels

        for name, fmap in zip(("fc6", "fc7", "fc8"), feature_maps[5:]):
            selected_indices = fc_indices[name]
            channels = selected_indices.size
            for start in range(0, indices.size, sample_batch_size):
                stop = min(start + sample_batch_size, indices.size)
                values = np.asarray(
                    fmap[indices[start:stop]][:, selected_indices], dtype=np.float32
                )
                values = np.log1p(np.sqrt(np.abs(values))).astype(np.float32)
                destination[
                    start:stop, feature_offset : feature_offset + channels, :
                ] = values[:, :, None]
            feature_offset += channels
    if feature_offset != FEATURE_COUNT:
        raise ValueError(f"Expected {FEATURE_COUNT} features, got {feature_offset}")


def source_sgd_candidate_batch_batched(
    x_fit: np.ndarray,
    y_fit: np.ndarray | torch.Tensor,
    x_validation: np.ndarray,
    y_validation: np.ndarray | torch.Tensor,
    *,
    candidate_offset: int,
    epochs: int = EPOCHS,
    sample_batch_size: int = SAMPLE_BATCH_SIZE,
    learning_rate: float = LEARNING_RATE,
    device: torch.device | None = None,
) -> SelectionResult:
    """Source-equivalent SGD using candidate-wise batched matrix products."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if x_fit.ndim != 3 or x_validation.ndim != 3:
        raise ValueError("Features must be samples x features x candidates")
    if x_fit.shape[1:] != x_validation.shape[1:]:
        raise ValueError("Fit/validation feature dimensions differ")

    x_fit_t = torch.as_tensor(
        np.ascontiguousarray(x_fit.transpose(2, 0, 1)),
        dtype=torch.float32,
        device=device,
    )
    x_val_t = torch.as_tensor(
        np.ascontiguousarray(x_validation.transpose(2, 0, 1)),
        dtype=torch.float32,
        device=device,
    )
    y_fit_t = torch.as_tensor(y_fit, dtype=torch.float32, device=device)
    y_val_t = torch.as_tensor(y_validation, dtype=torch.float32, device=device)
    if x_fit_t.shape[1] != y_fit_t.shape[0]:
        raise ValueError("Fit feature/response row mismatch")
    if x_val_t.shape[1] != y_val_t.shape[0]:
        raise ValueError("Validation feature/response row mismatch")

    n_candidates, _, n_features = x_fit_t.shape
    n_vertices = y_fit_t.shape[1]
    weights = torch.zeros(
        (n_candidates, n_features, n_vertices), dtype=torch.float32, device=device
    )
    bias = torch.zeros(
        (n_candidates, 1, n_vertices), dtype=torch.float32, device=device
    )
    best_mse = torch.full((n_vertices,), torch.inf, device=device)
    best_candidate = torch.zeros((n_vertices,), dtype=torch.int64, device=device)
    best_epoch = torch.zeros((n_vertices,), dtype=torch.int64, device=device)
    best_weights = torch.zeros((n_features, n_vertices), device=device)
    best_bias = torch.zeros((n_vertices,), device=device)

    with torch.no_grad():
        for epoch in range(epochs):
            for start in range(0, x_fit_t.shape[1], sample_batch_size):
                stop = min(start + sample_batch_size, x_fit_t.shape[1])
                xb = x_fit_t[:, start:stop]
                error = torch.bmm(xb, weights) + bias
                error -= y_fit_t[start:stop].unsqueeze(0)
                scale = 2.0 / (stop - start)
                weights -= learning_rate * scale * torch.bmm(
                    xb.transpose(1, 2), error
                )
                bias -= learning_rate * scale * error.sum(dim=1, keepdim=True)

            mse = torch.zeros((n_candidates, n_vertices), device=device)
            for start in range(0, x_val_t.shape[1], sample_batch_size):
                stop = min(start + sample_batch_size, x_val_t.shape[1])
                error = torch.bmm(x_val_t[:, start:stop], weights) + bias
                error -= y_val_t[start:stop].unsqueeze(0)
                mse += torch.mean(error * error, dim=1)
            mse /= x_val_t.shape[1]
            epoch_mse, epoch_candidate = torch.min(mse, dim=0)
            improved = epoch_mse < best_mse
            if torch.any(improved):
                vertices = torch.where(improved)[0]
                candidates = epoch_candidate[vertices]
                best_mse[vertices] = epoch_mse[vertices]
                best_candidate[vertices] = candidates + candidate_offset
                best_epoch[vertices] = epoch
                best_weights[:, vertices] = weights[candidates, :, vertices].T
                best_bias[vertices] = bias[candidates, 0, vertices]

    return SelectionResult(
        best_candidate=best_candidate.cpu().numpy(),
        best_epoch=best_epoch.cpu().numpy(),
        best_mse=best_mse.cpu().numpy(),
        best_weights=best_weights.cpu().numpy(),
        best_bias=best_bias.cpu().numpy(),
    )


def standardize_from_fit(
    model_space: np.ndarray,
    fit_indices: np.ndarray,
    epsilon: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply source-style fit-only z-scoring, overwriting model_space in place."""
    fit = np.asarray(model_space[fit_indices], dtype=np.float32)
    mean = np.mean(fit, axis=0, dtype=np.float64).astype(np.float32)
    std = np.std(fit, axis=0, dtype=np.float64).astype(np.float32) + np.float32(
        epsilon
    )
    del fit
    standardized = np.asarray(model_space, dtype=np.float32)
    standardized -= mean
    standardized /= std
    if not np.all(np.isfinite(mean)) or not np.all(np.isfinite(std)):
        raise ValueError("Non-finite fit statistics")
    return standardized, mean, std


def source_sgd_candidate_batch(
    x_fit: np.ndarray,
    y_fit: np.ndarray,
    x_validation: np.ndarray,
    y_validation: np.ndarray,
    *,
    candidate_offset: int,
    epochs: int = EPOCHS,
    sample_batch_size: int = SAMPLE_BATCH_SIZE,
    learning_rate: float = LEARNING_RATE,
    device: torch.device | None = None,
) -> SelectionResult:
    """Fit one candidate batch with source-equivalent zero-init plain SGD."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x_fit_t = torch.as_tensor(x_fit, dtype=torch.float32, device=device)
    y_fit_t = torch.as_tensor(y_fit, dtype=torch.float32, device=device)
    x_val_t = torch.as_tensor(x_validation, dtype=torch.float32, device=device)
    y_val_t = torch.as_tensor(y_validation, dtype=torch.float32, device=device)
    if x_fit_t.ndim != 3 or x_val_t.ndim != 3:
        raise ValueError("Features must be samples x features x candidates")
    if y_fit_t.ndim != 2 or y_val_t.ndim != 2:
        raise ValueError("Responses must be samples x vertices")
    if x_fit_t.shape[0] != y_fit_t.shape[0]:
        raise ValueError("Fit feature/response row mismatch")
    if x_val_t.shape[0] != y_val_t.shape[0]:
        raise ValueError("Validation feature/response row mismatch")

    _, n_features, n_candidates = x_fit_t.shape
    n_vertices = y_fit_t.shape[1]
    weights = torch.zeros(
        (n_features, n_vertices, n_candidates), dtype=torch.float32, device=device
    )
    bias = torch.zeros((n_vertices, n_candidates), dtype=torch.float32, device=device)
    best_mse = torch.full((n_vertices,), torch.inf, device=device)
    best_candidate = torch.zeros((n_vertices,), dtype=torch.int64, device=device)
    best_epoch = torch.zeros((n_vertices,), dtype=torch.int64, device=device)
    best_weights = torch.zeros((n_features, n_vertices), device=device)
    best_bias = torch.zeros((n_vertices,), device=device)

    with torch.no_grad():
        for epoch in range(epochs):
            for start in range(0, x_fit_t.shape[0], sample_batch_size):
                stop = min(start + sample_batch_size, x_fit_t.shape[0])
                xb = x_fit_t[start:stop]
                yb = y_fit_t[start:stop]
                prediction = torch.einsum("nfg,fvg->nvg", xb, weights) + bias
                error = prediction - yb.unsqueeze(-1)
                scale = 2.0 / (stop - start)
                weights -= learning_rate * scale * torch.einsum(
                    "nfg,nvg->fvg", xb, error
                )
                bias -= learning_rate * scale * error.sum(dim=0)

            # Preserve the source validation accumulator exactly: it sums each
            # batch mean without residual-size weighting, then divides by the
            # total validation sample count.
            mse = torch.zeros((n_vertices, n_candidates), device=device)
            for start in range(0, x_val_t.shape[0], sample_batch_size):
                stop = min(start + sample_batch_size, x_val_t.shape[0])
                prediction = (
                    torch.einsum("nfg,fvg->nvg", x_val_t[start:stop], weights)
                    + bias
                )
                mse += torch.mean(
                    (prediction - y_val_t[start:stop].unsqueeze(-1)) ** 2,
                    dim=0,
                )
            mse /= x_val_t.shape[0]
            epoch_mse, epoch_candidate = torch.min(mse, dim=1)
            improved = epoch_mse < best_mse
            if torch.any(improved):
                vertices = torch.where(improved)[0]
                candidates = epoch_candidate[vertices]
                best_mse[vertices] = epoch_mse[vertices]
                best_candidate[vertices] = candidates + candidate_offset
                best_epoch[vertices] = epoch
                best_weights[:, vertices] = weights[:, vertices, candidates]
                best_bias[vertices] = bias[vertices, candidates]

    return SelectionResult(
        best_candidate=best_candidate.cpu().numpy(),
        best_epoch=best_epoch.cpu().numpy(),
        best_mse=best_mse.cpu().numpy(),
        best_weights=best_weights.cpu().numpy(),
        best_bias=best_bias.cpu().numpy(),
    )
