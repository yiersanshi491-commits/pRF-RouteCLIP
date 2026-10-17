"""Evaluate THINGS-fMRI1 response geometry on the frozen Repeat-12 set.

The analysis reads the existing 100-image predictions and the mean of 12
measured responses. It does not refit an encoding model or select a route.
For each participant and model, left- and right-hemisphere reliable V1--hV4
voxels are concatenated before computing correlation-distance RDMs. The RSA
score is the Spearman correlation between measured and predicted RDM upper
triangles. Group summaries weight the three participants equally.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np


WORKSPACE = Path(__file__).resolve().parents[1]
PROTOCOL = "things_fmri1_repeat12_rsa_v1"
SUBJECTS = (1, 2, 3)
HEMISPHERES = ("lh", "rh")
MODELS = (
    "clip2brain_rn50",
    "imagenet_resnet50",
    "dinov2_vits14",
    "global_clip",
    "fixed_prf_center",
    "prf_routeclip",
)


def internal_root(subject: int) -> Path:
    directory = (
        "clip2brain_results_rerun_sub01_ica_v3"
        if subject == 1
        else "clip2brain_results_rerun_things_multisub_v1"
    )
    return WORKSPACE / directory


def prepared_response_path(subject: int) -> Path:
    return (
        internal_root(subject)
        / "prepared"
        / "things_fmri1_repeat100_v2"
        / f"sub-{subject:02d}"
        / "responses_mean12.npy"
    )


def metrics_path(subject: int, model: str, hemisphere: str) -> Path:
    if model in {"clip2brain_rn50", "imagenet_resnet50", "dinov2_vits14"}:
        return (
            WORKSPACE
            / "clip2brain_results_things_external_20260917"
            / "encoding"
            / "things_fmri1_external_v1"
            / model
            / f"sub-{subject:02d}"
            / hemisphere
            / "metrics.npz"
        )
    return (
        internal_root(subject)
        / "encoding"
        / "things_fmri1_repeat100_v2"
        / model
        / f"sub-{subject:02d}"
        / hemisphere
        / "metrics.npz"
    )


def rank_rdm(data: np.ndarray) -> np.ndarray:
    data = np.asarray(data, dtype=np.float64)
    centered = data - data.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(centered, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError("A response pattern has zero variance across voxels")
    normalized = centered / norms
    similarity = np.clip(normalized @ normalized.T, -1.0, 1.0)
    upper = np.triu_indices(data.shape[0], k=1)
    distances = 1.0 - similarity[upper]
    if not np.all(np.isfinite(distances)):
        raise ValueError("RDM contains a non-finite correlation distance")
    order = np.argsort(distances, kind="mergesort")
    sorted_values = distances[order]
    _, starts, counts = np.unique(
        sorted_values, return_index=True, return_counts=True
    )
    sorted_ranks = np.empty(sorted_values.size, dtype=np.float64)
    for start, count in zip(starts, counts):
        sorted_ranks[start : start + count] = start + (count + 1.0) / 2.0
    ranks = np.empty_like(sorted_ranks)
    ranks[order] = sorted_ranks
    return ranks


def rank_correlation(first: np.ndarray, second: np.ndarray) -> float:
    first = np.asarray(first, dtype=np.float64)
    second = np.asarray(second, dtype=np.float64)
    first -= first.mean()
    second -= second.mean()
    denominator = np.sqrt(np.sum(first**2) * np.sum(second**2))
    if denominator == 0:
        raise ValueError("RDM rank vector has zero variance")
    return float(np.sum(first * second) / denominator)


def load_bilateral(subject: int, model: str) -> tuple[np.ndarray, np.ndarray, int]:
    measured_all = np.load(prepared_response_path(subject), mmap_mode="r")
    measured_parts: list[np.ndarray] = []
    predicted_parts: list[np.ndarray] = []
    seen_indices: set[int] = set()

    for hemisphere in HEMISPHERES:
        path = metrics_path(subject, model, hemisphere)
        with np.load(path, allow_pickle=False) as archive:
            indices = np.asarray(archive["voxel_indices"], dtype=np.int64)
            prediction_key = (
                "repeat_prediction"
                if "repeat_prediction" in archive.files
                else "prediction"
            )
            predicted = np.asarray(archive[prediction_key], dtype=np.float64)
        if predicted.shape != (100, indices.size):
            raise ValueError(
                f"Unexpected prediction shape for {subject=}, {model=}, "
                f"{hemisphere=}: {predicted.shape}"
            )
        if indices.min() < 0 or indices.max() >= measured_all.shape[1]:
            raise IndexError(f"Voxel indices exceed measured response dimensions: {path}")
        overlap = seen_indices.intersection(indices.tolist())
        if overlap:
            raise ValueError(f"Hemisphere voxel indices overlap for subject {subject}")
        seen_indices.update(indices.tolist())
        measured_parts.append(np.asarray(measured_all[:, indices], dtype=np.float64))
        predicted_parts.append(predicted)

    measured = np.concatenate(measured_parts, axis=1)
    predicted = np.concatenate(predicted_parts, axis=1)
    return measured, predicted, measured.shape[1]


def main() -> None:
    destination = (
        WORKSPACE
        / "clip2brain_results_things_external_20260917"
        / "analysis"
        / PROTOCOL
    )
    destination.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, object]] = []
    reference_indices: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for subject in SUBJECTS:
        measured_ranks: np.ndarray | None = None
        expected_measured: np.ndarray | None = None
        expected_voxels: int | None = None
        for model in MODELS:
            measured, predicted, voxels = load_bilateral(subject, model)
            if expected_measured is None:
                expected_measured = measured
                expected_voxels = voxels
                measured_ranks = rank_rdm(measured)
            else:
                if voxels != expected_voxels or not np.array_equal(measured, expected_measured):
                    raise ValueError(
                        f"Models do not share the same measured voxel space for sub-{subject:02d}"
                    )
            assert measured_ranks is not None
            score = rank_correlation(measured_ranks, rank_rdm(predicted))
            rows.append(
                {
                    "subject": f"sub-{subject:02d}",
                    "model": model,
                    "images": 100,
                    "bilateral_voxels": voxels,
                    "rsa_spearman": score,
                }
            )

    means = {
        model: float(
            np.mean([row["rsa_spearman"] for row in rows if row["model"] == model])
        )
        for model in MODELS
    }
    summary = {
        "protocol": PROTOCOL,
        "endpoint": "100-image Repeat-12 measured responses",
        "metric": "Spearman correlation of correlation-distance RDM upper triangles",
        "spatial_aggregation": "bilateral reliable V1--hV4 voxels concatenated within participant",
        "group_aggregation": "equal-weight mean across three participants",
        "model_selection": "none; predictions were frozen before this analysis",
        "means": means,
    }

    with (destination / "rsa_per_subject.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (destination / "rsa_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
