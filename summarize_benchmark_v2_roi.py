"""Analyze benchmark-v2 performance by retinotopic ROI and hemisphere."""

from __future__ import annotations

import argparse
import csv
import itertools
import json
from pathlib import Path

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np

PROTOCOL_ID = "benchmark_v2_clip2brain_ordered_15pct"
ROI_NAMES = {
    1: "V1v",
    2: "V1d",
    3: "V2v",
    4: "V2d",
    5: "V3v",
    6: "V3d",
    7: "hV4",
}
MODEL_ROOTS = {
    "uniform": "benchmark_v2_vit_b32_patch_uniform",
    "shuffled_prf": "benchmark_v2_vit_b32_prf_center_shuffled",
    "generic_adaptive": "benchmark_v2_vit_b32_generic_grid_adaptive",
    "fixed_prf_center": "benchmark_v2_vit_b32_prf_center_fixed",
    "prf_adaptive": "benchmark_v2_vit_b32_prf_adaptive",
}

CONTRASTS = {
    "prf_adaptive_minus_fixed": ("prf_adaptive", "fixed_prf_center"),
    "fixed_minus_shuffled": ("fixed_prf_center", "shuffled_prf"),
    "fixed_minus_uniform": ("fixed_prf_center", "uniform"),
    "prf_adaptive_minus_generic": ("prf_adaptive", "generic_adaptive"),
}

SCOPES = ("lh", "rh", "bilateral")
METRICS = ("correlation", "r2")


def find_subject_root(data_dir: Path, subject: int) -> Path:
    subject_name = f"subj{subject:02d}"
    candidates = sorted(data_dir.glob(f"{subject_name}-*-1-001/{subject_name}"))
    if len(candidates) != 1:
        raise FileNotFoundError(
            f"Expected one data root for {subject_name}, found {len(candidates)}"
        )
    return candidates[0]


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def exact_sign_flip_p(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=np.float64)
    observed = abs(float(values.mean()))
    signs = np.asarray(list(itertools.product((-1.0, 1.0), repeat=values.size)))
    permuted = np.abs((signs * values).mean(axis=1))
    return float(np.mean(permuted >= observed - 1e-15))


def holm_adjust(p_values: np.ndarray) -> np.ndarray:
    """Return Holm family-wise-error adjusted p-values."""
    p_values = np.asarray(p_values, dtype=np.float64)
    order = np.argsort(p_values, kind="stable")
    adjusted_sorted = np.empty_like(p_values)
    running = 0.0
    count = p_values.size
    for rank, index in enumerate(order):
        running = max(running, (count - rank) * p_values[index])
        adjusted_sorted[rank] = min(running, 1.0)
    adjusted = np.empty_like(p_values)
    adjusted[order] = adjusted_sorted
    return adjusted


def bootstrap_weights(
    n_subjects: int, repetitions: int, seed: int
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, n_subjects, size=(repetitions, n_subjects))
    return np.eye(n_subjects, dtype=np.float64)[indices].sum(axis=1) / n_subjects


def bootstrap_mean_ci(values: np.ndarray, weights: np.ndarray) -> list[float]:
    means = weights @ np.asarray(values, dtype=np.float64)
    return [float(x) for x in np.quantile(means, [0.025, 0.975])]


def descriptive_statistics(values: np.ndarray, weights: np.ndarray) -> dict:
    values = np.asarray(values, dtype=np.float64)
    return {
        "subject_mean": float(values.mean()),
        "subject_sd": float(values.std(ddof=1)),
        "bootstrap_95_ci": bootstrap_mean_ci(values, weights),
    }


def paired_statistics(values: np.ndarray, weights: np.ndarray) -> dict:
    values = np.asarray(values, dtype=np.float64)
    standard_deviation = float(values.std(ddof=1))
    return {
        "mean_delta": float(values.mean()),
        "bootstrap_95_ci": bootstrap_mean_ci(values, weights),
        "exact_two_sided_sign_flip_p": exact_sign_flip_p(values),
        "paired_dz": (
            float(values.mean() / standard_deviation)
            if standard_deviation > 0
            else None
        ),
        "positive_subjects": int(np.sum(values > 0)),
        "negative_subjects": int(np.sum(values < 0)),
        "zero_subjects": int(np.sum(values == 0)),
    }


def load_subject_metrics(
    encoding_dir: Path, subject: int
) -> dict[str, dict[str, dict[str, np.ndarray]]]:
    subject_name = f"subj{subject:02d}"
    loaded: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    reference: dict[str, dict[str, np.ndarray]] = {}
    for model, root in MODEL_ROOTS.items():
        subject_dir = encoding_dir / root / subject_name
        summary_path = subject_dir / "summary.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if summary["protocol_id"] != PROTOCOL_ID:
            raise ValueError(f"Wrong protocol in {summary_path}")
        loaded[model] = {}
        for hemisphere in ("lh", "rh"):
            metrics_path = subject_dir / hemisphere / "metrics.npz"
            with np.load(metrics_path) as archive:
                values = {
                    name: np.asarray(archive[name])
                    for name in ("correlation", "r2", "reliable_mask", "visual_roi")
                }
            if model == next(iter(MODEL_ROOTS)):
                reference[hemisphere] = values
            else:
                np.testing.assert_array_equal(
                    values["reliable_mask"], reference[hemisphere]["reliable_mask"]
                )
                np.testing.assert_array_equal(
                    values["visual_roi"], reference[hemisphere]["visual_roi"]
                )

            reliable = values["reliable_mask"]
            visual_roi = values["visual_roi"]
            for label, roi in ROI_NAMES.items():
                mask = reliable & (visual_roi == label)
                reported = summary["hemispheres"][hemisphere]["roi_summary"][roi]
                if int(mask.sum()) != int(reported["vertices"]):
                    raise ValueError(f"ROI count mismatch: {subject_name} {model} {hemisphere} {roi}")
                for metric in METRICS:
                    direct = float(np.mean(values[metric][mask]))
                    np.testing.assert_allclose(
                        direct,
                        reported[f"mean_{metric}"],
                        rtol=0,
                        atol=2e-7,
                        err_msg=f"ROI mean mismatch: {subject_name} {model} {hemisphere} {roi} {metric}",
                    )
            loaded[model][hemisphere] = values
    return loaded


def build_records(
    encoding_dir: Path, subjects: list[int]
) -> tuple[list[dict], dict[tuple[str, str, str, str], np.ndarray]]:
    records = []
    collected: dict[tuple[str, str, str, str], list[float]] = {}
    for subject in subjects:
        loaded = load_subject_metrics(encoding_dir, subject)
        subject_name = f"subj{subject:02d}"
        for roi_label, roi in ROI_NAMES.items():
            for model in MODEL_ROOTS:
                hemisphere_rows = {}
                for hemisphere in ("lh", "rh"):
                    values = loaded[model][hemisphere]
                    mask = values["reliable_mask"] & (values["visual_roi"] == roi_label)
                    row = {
                        "subject": subject_name,
                        "scope": hemisphere,
                        "roi": roi,
                        "model": model,
                        "vertices": int(mask.sum()),
                        "correlation": float(np.mean(values["correlation"][mask])),
                        "r2": float(np.mean(values["r2"][mask])),
                    }
                    records.append(row)
                    hemisphere_rows[hemisphere] = row
                counts = np.asarray(
                    [hemisphere_rows[h]["vertices"] for h in ("lh", "rh")],
                    dtype=np.int64,
                )
                bilateral = {
                    "subject": subject_name,
                    "scope": "bilateral",
                    "roi": roi,
                    "model": model,
                    "vertices": int(counts.sum()),
                }
                for metric in METRICS:
                    bilateral[metric] = float(
                        np.average(
                            [hemisphere_rows[h][metric] for h in ("lh", "rh")],
                            weights=counts,
                        )
                    )
                records.append(bilateral)

    for row in records:
        for metric in METRICS:
            key = (row["scope"], row["roi"], row["model"], metric)
            collected.setdefault(key, []).append(row[metric])
    arrays = {key: np.asarray(value, dtype=np.float64) for key, value in collected.items()}
    expected = len(subjects)
    for key, values in arrays.items():
        if values.size != expected:
            raise ValueError(f"Incomplete subject array for {key}: {values.size}")
    return records, arrays


def aggregate_statistics(
    arrays: dict[tuple[str, str, str, str], np.ndarray],
    weights: np.ndarray,
) -> tuple[list[dict], list[dict]]:
    model_statistics = []
    for scope in SCOPES:
        for roi in ROI_NAMES.values():
            for model in MODEL_ROOTS:
                for metric in METRICS:
                    values = arrays[(scope, roi, model, metric)]
                    model_statistics.append(
                        {
                            "scope": scope,
                            "roi": roi,
                            "model": model,
                            "metric": metric,
                            **descriptive_statistics(values, weights),
                        }
                    )

    contrast_statistics = []
    for scope in SCOPES:
        for metric in METRICS:
            for contrast, (left, right) in CONTRASTS.items():
                family = []
                for roi in ROI_NAMES.values():
                    difference = arrays[(scope, roi, left, metric)] - arrays[
                        (scope, roi, right, metric)
                    ]
                    row = {
                        "scope": scope,
                        "roi": roi,
                        "contrast": contrast,
                        "left_model": left,
                        "right_model": right,
                        "metric": metric,
                        **paired_statistics(difference, weights),
                    }
                    family.append(row)
                adjusted = holm_adjust(
                    np.asarray(
                        [row["exact_two_sided_sign_flip_p"] for row in family]
                    )
                )
                for row, p_value in zip(family, adjusted, strict=True):
                    row["holm_p_across_7_rois"] = float(p_value)
                    row["holm_family"] = f"{scope}:{metric}:{contrast}"
                contrast_statistics.extend(family)
    return model_statistics, contrast_statistics


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            output = {}
            for field in fields:
                value = row[field]
                if isinstance(value, float):
                    output[field] = f"{value:.10f}"
                elif isinstance(value, list):
                    output[field] = json.dumps(value)
                else:
                    output[field] = value
            writer.writerow(output)


def save_effect_maps(
    workspace: Path,
    encoding_dir: Path,
    destination: Path,
    subjects: list[int],
) -> dict:
    maps_dir = destination / "maps"
    maps_dir.mkdir(parents=True, exist_ok=True)
    vertex_count = 163842
    group_sums = {}
    group_counts = {}
    written_subject_maps = []

    for subject in subjects:
        subject_name = f"subj{subject:02d}"
        loaded = load_subject_metrics(encoding_dir, subject)
        subject_root = find_subject_root(workspace / "train_data", subject)
        for hemisphere in ("lh", "rh"):
            reference = loaded[next(iter(MODEL_ROOTS))][hemisphere]
            challenge_mask = np.load(
                subject_root
                / "roi_masks"
                / f"{hemisphere}.all-vertices_fsaverage_space.npy"
            ).astype(bool)
            if challenge_mask.shape != (vertex_count,):
                raise ValueError(f"Unexpected fsaverage mask shape for {subject_name} {hemisphere}")
            if int(challenge_mask.sum()) != reference["correlation"].size:
                raise ValueError(f"Challenge map length mismatch for {subject_name} {hemisphere}")

            output = {
                "reliable_mask": reference["reliable_mask"],
                "visual_roi": reference["visual_roi"].astype(np.int16),
                "fsaverage_challenge_mask": challenge_mask,
            }
            for contrast, (left, right) in CONTRASTS.items():
                for metric in METRICS:
                    key = f"{contrast}_{metric}"
                    effect = (
                        loaded[left][hemisphere][metric]
                        - loaded[right][hemisphere][metric]
                    ).astype(np.float32)
                    effect[~reference["reliable_mask"]] = np.nan
                    output[key] = effect

                    full = np.full(vertex_count, np.nan, dtype=np.float32)
                    full[challenge_mask] = effect
                    finite = np.isfinite(full)
                    group_key = (hemisphere, key)
                    group_sums.setdefault(
                        group_key, np.zeros(vertex_count, dtype=np.float64)
                    )[finite] += full[finite]
                    group_counts.setdefault(
                        group_key, np.zeros(vertex_count, dtype=np.int16)
                    )[finite] += 1

            path = maps_dir / f"{subject_name}_{hemisphere}_challenge_effects.npz"
            np.savez_compressed(path, **output)
            written_subject_maps.append(str(path))

    group_output = {}
    gifti_files = []
    for (hemisphere, key), total in group_sums.items():
        count = group_counts[(hemisphere, key)]
        mean = np.full(vertex_count, np.nan, dtype=np.float32)
        np.divide(total, count, out=mean, where=count > 0)
        group_output[f"{hemisphere}_{key}_mean"] = mean
        group_output[f"{hemisphere}_{key}_n_subjects"] = count
        gifti_path = maps_dir / f"group_{key}_{hemisphere}.func.gii"
        data_array = nib.gifti.GiftiDataArray(
            mean, intent="NIFTI_INTENT_SHAPE", datatype="NIFTI_TYPE_FLOAT32"
        )
        nib.save(nib.gifti.GiftiImage(darrays=[data_array]), gifti_path)
        gifti_files.append(str(gifti_path))
    group_path = maps_dir / "group_fsaverage_effect_maps.npz"
    np.savez_compressed(group_path, **group_output)
    return {
        "space": "fsaverage 163842 vertices per hemisphere",
        "subject_maps": written_subject_maps,
        "group_archive": str(group_path),
        "group_gifti_maps": gifti_files,
        "group_mean_definition": "equal-subject mean at each finite reliable vertex",
    }


def plot_bilateral_heatmap(contrast_statistics: list[dict], path: Path) -> None:
    rows = [
        row
        for row in contrast_statistics
        if row["scope"] == "bilateral" and row["metric"] == "correlation"
    ]
    matrix = np.asarray(
        [
            [
                next(
                    row["mean_delta"]
                    for row in rows
                    if row["contrast"] == contrast and row["roi"] == roi
                )
                for roi in ROI_NAMES.values()
            ]
            for contrast in CONTRASTS
        ]
    )
    labels = [
        "Adaptive - Fixed",
        "Fixed - Shuffled",
        "Fixed - Uniform",
        "Adaptive - Generic",
    ]
    limit = float(np.max(np.abs(matrix)))
    fig, ax = plt.subplots(figsize=(9.2, 4.4), constrained_layout=True)
    image = ax.imshow(matrix, cmap="RdBu_r", vmin=-limit, vmax=limit, aspect="auto")
    ax.set_xticks(np.arange(len(ROI_NAMES)), labels=list(ROI_NAMES.values()))
    ax.set_yticks(np.arange(len(labels)), labels=labels)
    ax.set_title("Benchmark-v2 bilateral ROI effects (correlation)")
    for y in range(matrix.shape[0]):
        for x in range(matrix.shape[1]):
            row = next(
                row
                for row in rows
                if row["contrast"] == list(CONTRASTS)[y]
                and row["roi"] == list(ROI_NAMES.values())[x]
            )
            marker = "*" if row["holm_p_across_7_rois"] < 0.05 else ""
            ax.text(x, y, f"{matrix[y, x]:.3f}{marker}", ha="center", va="center", fontsize=9)
    colorbar = fig.colorbar(image, ax=ax, shrink=0.85)
    colorbar.set_label("Mean subject-level correlation difference")
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_adaptive_fixed_subjects(
    records: list[dict], path: Path
) -> None:
    bilateral = {
        (row["subject"], row["roi"], row["model"]): row["correlation"]
        for row in records
        if row["scope"] == "bilateral"
    }
    subjects = sorted({row["subject"] for row in records})
    rois = list(ROI_NAMES.values())
    fig, ax = plt.subplots(figsize=(9.2, 5.0), constrained_layout=True)
    for subject in subjects:
        values = [
            bilateral[(subject, roi, "prf_adaptive")]
            - bilateral[(subject, roi, "fixed_prf_center")]
            for roi in rois
        ]
        ax.plot(rois, values, marker="o", alpha=0.55, linewidth=1.1, label=subject)
    ax.axhline(0, color="black", linewidth=0.9)
    ax.set_ylabel("Adaptive - Fixed correlation")
    ax.set_title("Subject-level adaptive routing gain by bilateral ROI")
    ax.legend(ncol=4, fontsize=8, frameon=False)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main() -> None:
    workspace = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=workspace / "clip2brain_results"
    )
    parser.add_argument("--subjects", default="1,2,3,4,5,6,7,8")
    parser.add_argument("--bootstrap-repetitions", type=int, default=100_000)
    parser.add_argument("--bootstrap-seed", type=int, default=42)
    args = parser.parse_args()

    subjects = [int(value) for value in args.subjects.split(",")]
    output_dir = args.output_dir.resolve()
    encoding_dir = output_dir / "encoding"
    destination = encoding_dir / "benchmark_v2_roi_analysis"
    destination.mkdir(parents=True, exist_ok=True)

    records, arrays = build_records(encoding_dir, subjects)
    weights = bootstrap_weights(
        len(subjects), args.bootstrap_repetitions, args.bootstrap_seed
    )
    model_statistics, contrast_statistics = aggregate_statistics(arrays, weights)
    map_manifest = save_effect_maps(
        workspace, encoding_dir, destination, subjects
    )

    per_subject_path = destination / "benchmark_v2_roi_per_subject.csv"
    model_path = destination / "benchmark_v2_roi_model_statistics.csv"
    contrast_path = destination / "benchmark_v2_roi_contrasts.csv"
    write_csv(
        per_subject_path,
        records,
        ["subject", "scope", "roi", "model", "vertices", "correlation", "r2"],
    )
    write_csv(
        model_path,
        model_statistics,
        [
            "scope", "roi", "model", "metric", "subject_mean", "subject_sd",
            "bootstrap_95_ci",
        ],
    )
    write_csv(
        contrast_path,
        contrast_statistics,
        [
            "scope", "roi", "contrast", "left_model", "right_model", "metric",
            "mean_delta", "bootstrap_95_ci", "exact_two_sided_sign_flip_p",
            "holm_p_across_7_rois", "paired_dz", "positive_subjects",
            "negative_subjects", "zero_subjects", "holm_family",
        ],
    )

    heatmap_path = destination / "benchmark_v2_roi_bilateral_correlation_heatmap.png"
    subjects_path = destination / "benchmark_v2_adaptive_fixed_roi_subjects.png"
    plot_bilateral_heatmap(contrast_statistics, heatmap_path)
    plot_adaptive_fixed_subjects(records, subjects_path)

    report = {
        "status": "complete",
        "protocol_id": PROTOCOL_ID,
        "analysis": "held-out ROI analysis without model retraining",
        "subjects": subjects,
        "inference_unit": "subject",
        "rois": list(ROI_NAMES.values()),
        "scopes": list(SCOPES),
        "models": MODEL_ROOTS,
        "contrasts": {
            name: {"left": pair[0], "right": pair[1]}
            for name, pair in CONTRASTS.items()
        },
        "aggregation": {
            "within_hemisphere": "equal reliable-vertex mean within ROI",
            "bilateral": "reliable-vertex-count-weighted hemisphere mean within subject",
            "between_subject": "equal-subject mean",
        },
        "bootstrap": {
            "method": "nonparametric percentile bootstrap over subjects",
            "repetitions": args.bootstrap_repetitions,
            "seed": args.bootstrap_seed,
        },
        "hypothesis_test": "two-sided exact sign-flip over all 2^8 subject sign assignments",
        "multiplicity": (
            "Holm FWER correction across seven ROIs within each "
            "scope x metric x contrast family"
        ),
        "model_statistics": model_statistics,
        "contrast_statistics": contrast_statistics,
        "artifacts": {
            "per_subject_csv": str(per_subject_path),
            "model_statistics_csv": str(model_path),
            "contrast_statistics_csv": str(contrast_path),
            "bilateral_heatmap": str(heatmap_path),
            "adaptive_fixed_subject_plot": str(subjects_path),
            "effect_maps": map_manifest,
        },
        "verification": {
            "subject_model_hemisphere_archives_checked": len(subjects) * len(MODEL_ROOTS) * 2,
            "roi_summary_means_checked": len(subjects) * len(MODEL_ROOTS) * 2 * len(ROI_NAMES) * len(METRICS),
            "per_subject_records": len(records),
            "model_statistics_records": len(model_statistics),
            "contrast_statistics_records": len(contrast_statistics),
        },
    }
    statistics_path = destination / "benchmark_v2_roi_statistics.json"
    write_json(statistics_path, report)
    print(json.dumps(report["verification"], indent=2))
    print(statistics_path)


if __name__ == "__main__":
    main()
