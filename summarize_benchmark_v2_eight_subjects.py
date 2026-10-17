"""Aggregate complete benchmark-v2 results with subject-level inference."""

from __future__ import annotations

import argparse
import csv
import itertools
import json
from pathlib import Path

import numpy as np

from benchmark_v2 import PROTOCOL_ID
from reproduce_algonauts import write_json


MODEL_ROOTS = {
    "clip2brain_vit_b32": "clip2brain_source_vit_b32_equivalent",
    "clip2brain_rn50": "clip2brain_source_rn50_equivalent",
    "unstructured": "benchmark_v2_vit_b32_multilayer_unstructured",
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
    "prf_adaptive_minus_clip2brain_vit_b32": (
        "prf_adaptive",
        "clip2brain_vit_b32",
    ),
    "prf_adaptive_minus_clip2brain_rn50": (
        "prf_adaptive",
        "clip2brain_rn50",
    ),
}


def bilateral_metrics(summary: dict) -> tuple[float, float, int]:
    """Return within-subject vertex-weighted correlation, R2, and count."""
    hemispheres = summary["hemispheres"]
    counts = np.asarray(
        [hemispheres[h]["reliable_visual_vertices"] for h in ("lh", "rh")],
        dtype=np.int64,
    )
    total = int(counts.sum())
    values = []
    for metric in ("correlation", "r2"):
        reported_name = f"mean_{metric}_reliable_visual"
        per_hemisphere = np.asarray(
            [hemispheres[h][reported_name] for h in ("lh", "rh")],
            dtype=np.float64,
        )
        values.append(float(np.average(per_hemisphere, weights=counts)))
    reported = summary.get("bilateral_vertex_weighted")
    if reported is not None:
        np.testing.assert_allclose(
            values,
            [reported["correlation"], reported["r2"]],
            rtol=0,
            atol=1e-7,
        )
    return values[0], values[1], total


def bootstrap_mean_ci(
    values: np.ndarray, rng: np.random.Generator, repetitions: int
) -> list[float]:
    indices = rng.integers(0, values.size, size=(repetitions, values.size))
    means = values[indices].mean(axis=1)
    return [float(x) for x in np.quantile(means, [0.025, 0.975])]


def exact_sign_flip_p(values: np.ndarray) -> float:
    """Two-sided exact paired randomization p-value for the mean difference."""
    observed = abs(float(values.mean()))
    signs = np.asarray(list(itertools.product((-1.0, 1.0), repeat=values.size)))
    permuted = np.abs((signs * values).mean(axis=1))
    return float(np.mean(permuted >= observed - 1e-15))


def paired_statistics(
    values: np.ndarray, rng: np.random.Generator, repetitions: int
) -> dict:
    standard_deviation = float(values.std(ddof=1))
    return {
        "mean_delta": float(values.mean()),
        "bootstrap_95_ci": bootstrap_mean_ci(values, rng, repetitions),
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


def aggregate(
    output_dir: Path,
    subjects: list[int],
    bootstrap_repetitions: int,
    bootstrap_seed: int,
) -> dict:
    per_subject: dict[str, dict] = {}
    arrays = {
        model: {"correlation": [], "r2": []} for model in MODEL_ROOTS
    }
    for subject in subjects:
        subject_name = f"subj{subject:02d}"
        per_subject[subject_name] = {}
        expected_vertices = None
        for model, root in MODEL_ROOTS.items():
            summary_path = output_dir / "encoding" / root / subject_name / "summary.json"
            if not summary_path.exists():
                raise FileNotFoundError(f"Incomplete benchmark: {summary_path}")
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            if summary["protocol_id"] != PROTOCOL_ID:
                raise ValueError(f"Wrong protocol in {summary_path}")
            correlation, r2, vertices = bilateral_metrics(summary)
            if expected_vertices is None:
                expected_vertices = vertices
            elif vertices != expected_vertices:
                raise ValueError(
                    f"Evaluation vertex count differs for {subject_name}: "
                    f"{model} has {vertices}, expected {expected_vertices}"
                )
            per_subject[subject_name][model] = {
                "correlation": correlation,
                "r2": r2,
                "reliable_visual_vertices": vertices,
            }
            arrays[model]["correlation"].append(correlation)
            arrays[model]["r2"].append(r2)

    rng = np.random.default_rng(bootstrap_seed)
    models = {}
    for model, metrics in arrays.items():
        models[model] = {}
        for metric, raw in metrics.items():
            values = np.asarray(raw, dtype=np.float64)
            models[model][metric] = {
                "subject_mean": float(values.mean()),
                "subject_sd": float(values.std(ddof=1)),
                "bootstrap_95_ci": bootstrap_mean_ci(
                    values, rng, bootstrap_repetitions
                ),
            }

    contrasts = {}
    for contrast, (left, right) in CONTRASTS.items():
        contrasts[contrast] = {}
        for metric in ("correlation", "r2"):
            differences = np.asarray(arrays[left][metric]) - np.asarray(
                arrays[right][metric]
            )
            contrasts[contrast][metric] = paired_statistics(
                differences, rng, bootstrap_repetitions
            )

    return {
        "status": "complete",
        "protocol_id": PROTOCOL_ID,
        "inference_unit": "subject",
        "within_subject_aggregation": "reliable-vertex-count-weighted hemispheres",
        "between_subject_aggregation": "equal-weight subject mean",
        "subjects": subjects,
        "bootstrap": {
            "method": "paired/nonparametric percentile over subjects",
            "repetitions": bootstrap_repetitions,
            "seed": bootstrap_seed,
        },
        "sign_flip": "two-sided exact enumeration over all subject signs",
        "per_subject": per_subject,
        "models": models,
        "contrasts": contrasts,
    }


def write_subject_csv(path: Path, report: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        fieldnames = ["subject", "model", "correlation", "r2", "vertices"]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for subject, models in report["per_subject"].items():
            for model, metrics in models.items():
                writer.writerow(
                    {
                        "subject": subject,
                        "model": model,
                        "correlation": f'{metrics["correlation"]:.10f}',
                        "r2": f'{metrics["r2"]:.10f}',
                        "vertices": metrics["reliable_visual_vertices"],
                    }
                )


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
    report = aggregate(
        args.output_dir.resolve(),
        subjects,
        args.bootstrap_repetitions,
        args.bootstrap_seed,
    )
    destination = (
        args.output_dir.resolve()
        / "encoding"
        / "benchmark_v2_eight_subject_statistics.json"
    )
    write_json(destination, report)
    write_subject_csv(
        destination.with_name("benchmark_v2_eight_subject_per_subject.csv"), report
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
