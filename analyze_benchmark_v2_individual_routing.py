"""Analyze subject-specific pRF route adaptation in benchmark-v2."""

from __future__ import annotations

import argparse
import csv
import itertools
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

from benchmark_v2 import PROTOCOL_ID
from reproduce_clip2brain_source import ROI_NAMES


ADAPTIVE_ROOT = "benchmark_v2_vit_b32_prf_adaptive"
FIXED_ROOT = "benchmark_v2_vit_b32_prf_center_fixed"


def template_centers(weights: np.ndarray) -> np.ndarray:
    side = int(round(np.sqrt(weights.shape[1])))
    if side * side != weights.shape[1]:
        raise ValueError("Template patch count is not square")
    axis = np.linspace(-1.0, 1.0, side, dtype=np.float64)
    xx, yy = np.meshgrid(axis, axis)
    coordinates = np.column_stack([xx.ravel(), yy.ravel()])
    normalized = weights / weights.sum(axis=1, keepdims=True)
    return normalized @ coordinates


def exact_sign_flip_p(values: np.ndarray) -> float:
    observed = abs(float(values.mean()))
    signs = np.asarray(list(itertools.product((-1.0, 1.0), repeat=values.size)))
    permuted = np.abs((signs * values).mean(axis=1))
    return float(np.mean(permuted >= observed - 1e-15))


def bootstrap_ci(values: np.ndarray, repetitions: int, seed: int) -> list[float]:
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, values.size, size=(repetitions, values.size))
    means = values[indices].mean(axis=1)
    return [float(x) for x in np.quantile(means, [0.025, 0.975])]


def load_subject(encoding_dir: Path, subject: int, hemisphere: str) -> dict[str, np.ndarray]:
    subject_name = f"subj{subject:02d}"
    adaptive_path = encoding_dir / ADAPTIVE_ROOT / subject_name / hemisphere / "metrics.npz"
    fixed_path = encoding_dir / FIXED_ROOT / subject_name / hemisphere / "metrics.npz"
    with np.load(adaptive_path) as archive:
        adaptive = {name: np.asarray(archive[name]) for name in archive.files}
    with np.load(fixed_path) as archive:
        fixed = {name: np.asarray(archive[name]) for name in archive.files}
    np.testing.assert_array_equal(adaptive["reliable_mask"], fixed["reliable_mask"])
    np.testing.assert_array_equal(adaptive["visual_roi"], fixed["visual_roi"])
    np.testing.assert_array_equal(adaptive["template_weights"], fixed["template_weights"])
    return {"adaptive": adaptive, "fixed": fixed}


def summarize_mask(
    subject: int,
    scope: str,
    roi: str,
    changed: np.ndarray,
    displacement: np.ndarray,
    correlation_delta: np.ndarray,
    r2_delta: np.ndarray,
) -> dict:
    changed_delta = correlation_delta[changed]
    unchanged_delta = correlation_delta[~changed]
    correlation = spearmanr(displacement, correlation_delta).statistic
    return {
        "subject": f"subj{subject:02d}",
        "scope": scope,
        "roi": roi,
        "vertices": int(changed.size),
        "reassigned_vertices": int(changed.sum()),
        "reassigned_fraction": float(changed.mean()),
        "mean_route_displacement": float(displacement.mean()),
        "mean_reassigned_displacement": (
            float(displacement[changed].mean()) if changed.any() else 0.0
        ),
        "mean_correlation_delta": float(correlation_delta.mean()),
        "mean_r2_delta": float(r2_delta.mean()),
        "reassigned_mean_correlation_delta": (
            float(changed_delta.mean()) if changed_delta.size else 0.0
        ),
        "unchanged_mean_correlation_delta": (
            float(unchanged_delta.mean()) if unchanged_delta.size else 0.0
        ),
        "reassigned_positive_delta_fraction": (
            float(np.mean(changed_delta > 0)) if changed_delta.size else 0.0
        ),
        "displacement_delta_spearman": (
            float(correlation) if np.isfinite(correlation) else None
        ),
    }


def analyze(encoding_dir: Path, subjects: list[int]) -> list[dict]:
    rows = []
    for subject in subjects:
        hemisphere_values = {}
        for hemisphere in ("lh", "rh"):
            loaded = load_subject(encoding_dir, subject, hemisphere)
            adaptive = loaded["adaptive"]
            fixed = loaded["fixed"]
            reliable = adaptive["reliable_mask"].astype(bool)
            roi_labels = adaptive["visual_roi"][reliable]
            learned = adaptive["learned_vertex_templates"][reliable].astype(int)
            measured = adaptive["measured_vertex_templates"][reliable].astype(int)
            centers = template_centers(adaptive["template_weights"])
            changed = learned != measured
            displacement = np.linalg.norm(centers[learned] - centers[measured], axis=1)
            correlation_delta = (
                adaptive["correlation"][reliable] - fixed["correlation"][reliable]
            ).astype(np.float64)
            r2_delta = (
                adaptive["r2"][reliable] - fixed["r2"][reliable]
            ).astype(np.float64)
            hemisphere_values[hemisphere] = {
                "roi_labels": roi_labels,
                "changed": changed,
                "displacement": displacement,
                "correlation_delta": correlation_delta,
                "r2_delta": r2_delta,
            }
            for label, roi in ROI_NAMES.items():
                mask = roi_labels == label
                rows.append(summarize_mask(
                    subject, hemisphere, roi, changed[mask], displacement[mask],
                    correlation_delta[mask], r2_delta[mask],
                ))

        for label, roi in ROI_NAMES.items():
            selected = []
            for hemisphere in ("lh", "rh"):
                values = hemisphere_values[hemisphere]
                mask = values["roi_labels"] == label
                selected.append({name: values[name][mask] for name in (
                    "changed", "displacement", "correlation_delta", "r2_delta"
                )})
            rows.append(summarize_mask(
                subject,
                "bilateral",
                roi,
                np.concatenate([x["changed"] for x in selected]),
                np.concatenate([x["displacement"] for x in selected]),
                np.concatenate([x["correlation_delta"] for x in selected]),
                np.concatenate([x["r2_delta"] for x in selected]),
            ))
    return rows


def group_statistics(rows: list[dict], subjects: list[int], repetitions: int, seed: int) -> list[dict]:
    statistics = []
    metrics = (
        "reassigned_fraction",
        "mean_route_displacement",
        "mean_correlation_delta",
        "mean_r2_delta",
        "reassigned_mean_correlation_delta",
        "reassigned_positive_delta_fraction",
    )
    for scope in ("lh", "rh", "bilateral"):
        for roi in ROI_NAMES.values():
            selected = [row for row in rows if row["scope"] == scope and row["roi"] == roi]
            if len(selected) != len(subjects):
                raise ValueError(f"Incomplete rows for {scope} {roi}")
            for metric in metrics:
                values = np.asarray([row[metric] for row in selected], dtype=np.float64)
                statistics.append({
                    "scope": scope,
                    "roi": roi,
                    "metric": metric,
                    "subject_mean": float(values.mean()),
                    "subject_sd": float(values.std(ddof=1)),
                    "bootstrap_95_ci": bootstrap_ci(values, repetitions, seed),
                    "exact_two_sided_sign_flip_p": exact_sign_flip_p(values),
                    "positive_subjects": int(np.sum(values > 0)),
                })
    return statistics


def plot_heatmaps(rows: list[dict], destination: Path) -> None:
    subjects = sorted({row["subject"] for row in rows})
    rois = list(ROI_NAMES.values())
    lookup = {(row["subject"], row["roi"]): row for row in rows if row["scope"] == "bilateral"}
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.6), constrained_layout=True)
    panels = (
        ("reassigned_fraction", "Reassigned fraction", "viridis"),
        ("mean_correlation_delta", "Adaptive - Fixed correlation", "RdBu_r"),
    )
    for axis, (metric, title, cmap) in zip(axes, panels):
        matrix = np.asarray([[lookup[(subject, roi)][metric] for roi in rois] for subject in subjects])
        limit = None if metric == "reassigned_fraction" else float(np.max(np.abs(matrix)))
        image = axis.imshow(
            matrix,
            aspect="auto",
            cmap=cmap,
            vmin=None if limit is None else -limit,
            vmax=None if limit is None else limit,
        )
        axis.set_xticks(np.arange(len(rois)), rois)
        axis.set_yticks(np.arange(len(subjects)), subjects)
        axis.set_title(title)
        figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    figure.savefig(destination, dpi=180)
    plt.close(figure)


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=root / "clip2brain_results")
    parser.add_argument("--subjects", default="1,2,3,4,5,6,7,8")
    parser.add_argument("--bootstrap-repetitions", type=int, default=100_000)
    parser.add_argument("--bootstrap-seed", type=int, default=42)
    args = parser.parse_args()
    subjects = [int(x) for x in args.subjects.split(",")]
    encoding_dir = args.output_dir.resolve() / "encoding"
    rows = analyze(encoding_dir, subjects)
    statistics = group_statistics(
        rows, subjects, args.bootstrap_repetitions, args.bootstrap_seed
    )
    destination = encoding_dir / "benchmark_v2_individual_routing_analysis"
    destination.mkdir(parents=True, exist_ok=True)
    with (destination / "individual_routing_per_subject.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report = {
        "status": "complete",
        "protocol_id": PROTOCOL_ID,
        "analysis": "subject-specific pRF route adaptation",
        "subjects": subjects,
        "route_displacement_units": "normalized 7x7 patch-grid coordinates",
        "rows": rows,
        "group_statistics": statistics,
    }
    (destination / "individual_routing_statistics.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    plot_heatmaps(rows, destination / "individual_routing_heatmaps.png")
    print(json.dumps([
        row for row in statistics
        if row["scope"] == "bilateral" and row["metric"] in (
            "reassigned_fraction", "mean_correlation_delta"
        )
    ], indent=2))


if __name__ == "__main__":
    main()
