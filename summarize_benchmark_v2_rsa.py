"""Create omnibus statistics and figures from completed benchmark-v2 RSA."""

from __future__ import annotations

import csv
import itertools
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from benchmark_v2 import PROTOCOL_ID


METHODS = (
    "adaptive",
    "fixed",
    "shuffled",
    "clip2brain_vit_b32",
    "clip2brain_rn50",
)
METHOD_LABELS = (
    "pRF-Adaptive",
    "Fixed pRF",
    "Shuffled pRF",
    "Clip2Brain ViT-B/32",
    "Clip2Brain RN50",
)
CONTRASTS = {
    "adaptive_minus_fixed": ("adaptive", "fixed"),
    "fixed_minus_shuffled": ("fixed", "shuffled"),
    "adaptive_minus_clip2brain_vit_b32": (
        "adaptive", "clip2brain_vit_b32"
    ),
    "adaptive_minus_clip2brain_rn50": (
        "adaptive", "clip2brain_rn50"
    ),
}
ROIS = ("V1v", "V1d", "V2v", "V2d", "V3v", "V3d", "hV4")


def exact_sign_flip_p(values: np.ndarray) -> float:
    observed = abs(float(values.mean()))
    signs = np.asarray(list(itertools.product((-1.0, 1.0), repeat=values.size)))
    return float(np.mean(np.abs((signs * values).mean(axis=1)) >= observed - 1e-15))


def statistics(values: np.ndarray, rng: np.random.Generator) -> dict:
    indices = rng.integers(0, values.size, size=(100_000, values.size))
    standard_deviation = float(values.std(ddof=1))
    return {
        "mean": float(values.mean()),
        "subject_sd": standard_deviation,
        "bootstrap_95_ci": [
            float(x) for x in np.quantile(values[indices].mean(axis=1), [0.025, 0.975])
        ],
        "exact_two_sided_sign_flip_p": exact_sign_flip_p(values),
        "paired_dz": (
            float(values.mean() / standard_deviation)
            if standard_deviation > 0 else None
        ),
        "positive_subjects": int(np.sum(values > 0)),
    }


def main() -> None:
    workspace = Path(__file__).resolve().parent.parent
    destination = workspace / "clip2brain_results" / "encoding" / "benchmark_v2_rsa_analysis"
    with (destination / "rsa_per_subject.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    expected_rows = 8 * 3 * 7 * len(METHODS)
    if len(rows) != expected_rows:
        raise ValueError(f"Expected {expected_rows} RSA rows, found {len(rows)}")
    if any(not np.isfinite(float(row["rsa_spearman"])) for row in rows):
        raise ValueError("RSA table contains non-finite values")

    subjects = sorted({int(row["subject"]) for row in rows})
    omnibus_rows = []
    for subject in subjects:
        for method in METHODS:
            selected = [
                row for row in rows
                if int(row["subject"]) == subject
                and row["hemisphere"] == "bilateral"
                and row["method"] == method
            ]
            if [row["roi"] for row in selected] != list(ROIS):
                selected = sorted(selected, key=lambda row: ROIS.index(row["roi"]))
            if len(selected) != len(ROIS):
                raise ValueError(f"Incomplete bilateral ROI rows for subj{subject:02d} {method}")
            weights = np.asarray([int(row["vertices"]) for row in selected], dtype=np.float64)
            omnibus_rows.append({
                "subject": subject,
                "method": method,
                "visual_vertices": int(weights.sum()),
                "rsa_spearman": float(np.average(
                    [float(row["rsa_spearman"]) for row in selected], weights=weights
                )),
            })

    rng = np.random.default_rng(42)
    model_statistics = []
    for method in METHODS:
        values = np.asarray([
            row["rsa_spearman"] for row in omnibus_rows if row["method"] == method
        ], dtype=np.float64)
        model_statistics.append({
            "method": method,
            "subject_mean": float(values.mean()),
            "subject_sd": float(values.std(ddof=1)),
            "bootstrap_95_ci": statistics(values, rng)["bootstrap_95_ci"],
        })

    contrast_statistics = []
    for contrast, (left, right) in CONTRASTS.items():
        differences = []
        for subject in subjects:
            values = {
                row["method"]: row["rsa_spearman"]
                for row in omnibus_rows if row["subject"] == subject
            }
            differences.append(values[left] - values[right])
        contrast_statistics.append({
            "contrast": contrast,
            **statistics(np.asarray(differences, dtype=np.float64), rng),
        })

    report = {
        "status": "complete",
        "protocol_id": PROTOCOL_ID,
        "analysis": "vertex-count-weighted omnibus RSA across seven bilateral visual ROIs",
        "subjects": subjects,
        "model_statistics": model_statistics,
        "contrast_statistics": contrast_statistics,
    }
    (destination / "rsa_omnibus_statistics.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    with (destination / "rsa_omnibus_per_subject.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(omnibus_rows[0]))
        writer.writeheader()
        writer.writerows(omnibus_rows)

    bilateral = [row for row in rows if row["hemisphere"] == "bilateral"]
    matrix = np.asarray([
        [
            np.mean([
                float(row["rsa_spearman"]) for row in bilateral
                if row["roi"] == roi and row["method"] == method
            ])
            for roi in ROIS
        ]
        for method in METHODS
    ])
    figure, axis = plt.subplots(figsize=(8.2, 4.4), constrained_layout=True)
    image = axis.imshow(matrix, aspect="auto", cmap="viridis", vmin=0.20, vmax=0.45)
    axis.set_xticks(np.arange(len(ROIS)), ROIS)
    axis.set_yticks(np.arange(len(METHODS)), METHOD_LABELS)
    axis.set_title("Held-out fMRI representational similarity")
    for row_index in range(matrix.shape[0]):
        for column_index in range(matrix.shape[1]):
            axis.text(
                column_index, row_index, f"{matrix[row_index, column_index]:.3f}",
                ha="center", va="center",
                color="white" if matrix[row_index, column_index] < 0.34 else "black",
                fontsize=9,
            )
    figure.colorbar(image, ax=axis, label="RSA Spearman correlation")
    figure.savefig(destination / "rsa_bilateral_roi_heatmap.png", dpi=180)
    plt.close(figure)

    verification = {
        "status": "passed",
        "rsa_rows": len(rows),
        "omnibus_rows": len(omnibus_rows),
        "subjects": len(subjects),
        "all_adaptive_above_fixed_omnibus": all(
            next(row["rsa_spearman"] for row in omnibus_rows if row["subject"] == subject and row["method"] == "adaptive")
            > next(row["rsa_spearman"] for row in omnibus_rows if row["subject"] == subject and row["method"] == "fixed")
            for subject in subjects
        ),
        "all_fixed_above_shuffled_omnibus": all(
            next(row["rsa_spearman"] for row in omnibus_rows if row["subject"] == subject and row["method"] == "fixed")
            > next(row["rsa_spearman"] for row in omnibus_rows if row["subject"] == subject and row["method"] == "shuffled")
            for subject in subjects
        ),
        "all_adaptive_above_clip2brain_vit_b32_omnibus": all(
            next(row["rsa_spearman"] for row in omnibus_rows if row["subject"] == subject and row["method"] == "adaptive")
            > next(row["rsa_spearman"] for row in omnibus_rows if row["subject"] == subject and row["method"] == "clip2brain_vit_b32")
            for subject in subjects
        ),
        "all_adaptive_above_clip2brain_rn50_omnibus": all(
            next(row["rsa_spearman"] for row in omnibus_rows if row["subject"] == subject and row["method"] == "adaptive")
            > next(row["rsa_spearman"] for row in omnibus_rows if row["subject"] == subject and row["method"] == "clip2brain_rn50")
            for subject in subjects
        ),
    }
    (destination / "verification.json").write_text(
        json.dumps(verification, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2))
    print(json.dumps(verification, indent=2))


if __name__ == "__main__":
    main()
