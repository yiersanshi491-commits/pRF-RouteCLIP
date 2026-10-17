"""Verify and summarize external image-model baselines under benchmark-v2."""

from __future__ import annotations

import argparse
import csv
import itertools
import json
from pathlib import Path

import numpy as np


EXTERNAL_MODELS = {
    "imagenet_resnet50": {
        "label": "ImageNet ResNet-50",
        "root": "benchmark_v2_external_imagenet_resnet50",
    },
    "dinov2_vits14": {
        "label": "DINOv2 ViT-S/14",
        "root": "benchmark_v2_external_dinov2_vits14",
    },
}

REFERENCE_MODELS = (
    "clip2brain_vit_b32",
    "clip2brain_rn50",
    "prf_adaptive",
)


def subject_bootstrap_ci(values: np.ndarray, samples: int, seed: int) -> list[float]:
    rng = np.random.RandomState(seed)
    indices = rng.randint(0, values.size, size=(samples, values.size))
    means = values[indices].mean(axis=1)
    return np.percentile(means, [2.5, 97.5]).astype(float).tolist()


def exact_sign_flip_p(values: np.ndarray) -> float:
    observed = abs(float(values.mean()))
    signs = np.asarray(list(itertools.product((-1.0, 1.0), repeat=values.size)))
    null = np.abs(np.mean(signs * values[None, :], axis=1))
    return float(np.mean(null >= observed - 1e-15))


def model_statistics(values: np.ndarray, samples: int, seed: int) -> dict[str, object]:
    return {
        "mean": float(values.mean()),
        "standard_deviation": float(values.std(ddof=1)),
        "subject_bootstrap_95ci": subject_bootstrap_ci(values, samples, seed),
        "per_subject": values.astype(float).tolist(),
    }


def paired_statistics(values: np.ndarray, samples: int, seed: int) -> dict[str, object]:
    standard_deviation = float(values.std(ddof=1))
    return {
        "mean_delta": float(values.mean()),
        "subject_bootstrap_95ci": subject_bootstrap_ci(values, samples, seed),
        "positive_subjects": int(np.sum(values > 0)),
        "subjects": int(values.size),
        "exact_two_sided_sign_flip_p": exact_sign_flip_p(values),
        "paired_dz": (
            float(values.mean() / standard_deviation)
            if standard_deviation > 0
            else None
        ),
        "per_subject_delta": values.astype(float).tolist(),
    }


def weighted_hemisphere_metric(summary: dict[str, object], metric: str) -> float:
    hemispheres = summary["hemispheres"]
    counts = np.asarray(
        [hemispheres[hemisphere]["reliable_visual_vertices"] for hemisphere in ("lh", "rh")],
        dtype=np.float64,
    )
    values = np.asarray(
        [hemispheres[hemisphere][metric] for hemisphere in ("lh", "rh")],
        dtype=np.float64,
    )
    return float(np.average(values, weights=counts))


def verify_external_subject(
    encoding_root: Path,
    subject: int,
    model_name: str,
    model_root: str,
) -> dict[str, float | int]:
    subject_name = f"subj{subject:02d}"
    root = encoding_root / model_root / subject_name
    summary_path = root / "summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(summary_path)
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if summary["subject"] != subject or summary["model"] != model_name:
        raise AssertionError(f"{subject_name} {model_name}: summary identity mismatch")
    if summary["protocol_id"] != "benchmark_v2_clip2brain_ordered_15pct":
        raise AssertionError(f"{subject_name} {model_name}: protocol mismatch")

    reference_root = encoding_root / "benchmark_v2_vit_b32_prf_adaptive" / subject_name
    np.testing.assert_array_equal(
        np.load(root / "heldout_nsd_ids.npy"),
        np.load(reference_root / "heldout_nsd_ids.npy"),
        err_msg=f"{subject_name} {model_name}: held-out NSD IDs differ",
    )

    total_vertices = 0
    direct_metrics: dict[str, list[np.ndarray]] = {"correlation": [], "r2": []}
    for hemisphere in ("lh", "rh"):
        with np.load(root / hemisphere / "metrics.npz") as current:
            current_mask = np.asarray(current["reliable_mask"], dtype=bool)
            current_correlation = np.asarray(current["correlation"], dtype=np.float64)
            current_r2 = np.asarray(current["r2"], dtype=np.float64)
        with np.load(reference_root / hemisphere / "metrics.npz") as reference:
            reference_mask = np.asarray(reference["reliable_mask"], dtype=bool)
        np.testing.assert_array_equal(
            current_mask,
            reference_mask,
            err_msg=f"{subject_name} {model_name} {hemisphere}: reliable mask differs",
        )
        vertices = int(current_mask.sum())
        if vertices != summary["hemispheres"][hemisphere]["reliable_visual_vertices"]:
            raise AssertionError(f"{subject_name} {model_name} {hemisphere}: vertex count mismatch")
        for metric, array in (("correlation", current_correlation), ("r2", current_r2)):
            values = array[current_mask]
            if not np.all(np.isfinite(values)):
                raise AssertionError(f"{subject_name} {model_name} {hemisphere}: non-finite {metric}")
            expected = summary["hemispheres"][hemisphere][
                f"mean_{metric}_reliable_visual"
            ]
            if not np.isclose(values.mean(), expected, atol=1e-7, rtol=0):
                raise AssertionError(f"{subject_name} {model_name} {hemisphere}: {metric} mismatch")
            direct_metrics[metric].append(values)
        total_vertices += vertices

    return {
        "vertices": total_vertices,
        "correlation": float(np.concatenate(direct_metrics["correlation"]).mean()),
        "r2": float(np.concatenate(direct_metrics["r2"]).mean()),
    }


def write_markdown(path: Path, report: dict[str, object]) -> None:
    lines = [
        "# Benchmark-v2 external baseline comparison",
        "",
        "All values use the frozen benchmark-v2 split and reliable V1-hV4 mask.",
        "Hemispheres are reliable-vertex-count weighted; subjects are equally weighted.",
        "",
        "| Model | Correlation mean +/- SD | 95% subject bootstrap CI | R2 mean +/- SD |",
        "|---|---:|---:|---:|",
    ]
    for model_name, statistics in report["model_statistics"].items():
        correlation = statistics["correlation"]
        r2 = statistics["r2"]
        lines.append(
            f"| {report['model_labels'][model_name]} | "
            f"{correlation['mean']:.5f} +/- {correlation['standard_deviation']:.5f} | "
            f"[{correlation['subject_bootstrap_95ci'][0]:.5f}, "
            f"{correlation['subject_bootstrap_95ci'][1]:.5f}] | "
            f"{r2['mean']:.5f} +/- {r2['standard_deviation']:.5f} |"
        )
    lines.extend(
        [
            "",
            "| Contrast | Mean correlation delta | 95% CI | Positive subjects | Exact p | dz |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for contrast, statistics in report["contrasts"].items():
        correlation = statistics["correlation"]
        lines.append(
            f"| {contrast} | {correlation['mean_delta']:+.5f} | "
            f"[{correlation['subject_bootstrap_95ci'][0]:+.5f}, "
            f"{correlation['subject_bootstrap_95ci'][1]:+.5f}] | "
            f"{correlation['positive_subjects']}/{correlation['subjects']} | "
            f"{correlation['exact_two_sided_sign_flip_p']:.7f} | "
            f"{correlation['paired_dz']:.3f} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    workspace = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=workspace / "clip2brain_results")
    parser.add_argument("--bootstrap-samples", type=int, default=100000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    encoding_root = args.output_dir.resolve() / "encoding"
    reference_path = encoding_root / "benchmark_v2_eight_subject_statistics.json"
    reference = json.loads(reference_path.read_text(encoding="utf-8"))
    subjects = list(range(1, 9))
    per_subject: dict[str, dict[str, dict[str, float | int]]] = {}
    values: dict[str, dict[str, np.ndarray]] = {}

    for model_name, specification in EXTERNAL_MODELS.items():
        rows = [
            verify_external_subject(
                encoding_root, subject, model_name, specification["root"]
            )
            for subject in subjects
        ]
        per_subject[model_name] = {
            f"subj{subject:02d}": row for subject, row in zip(subjects, rows)
        }
        values[model_name] = {
            metric: np.asarray([row[metric] for row in rows], dtype=np.float64)
            for metric in ("correlation", "r2")
        }

    for model_name in REFERENCE_MODELS:
        values[model_name] = {
            metric: np.asarray(
                [
                    reference["per_subject"][f"subj{subject:02d}"][model_name][metric]
                    for subject in subjects
                ],
                dtype=np.float64,
            )
            for metric in ("correlation", "r2")
        }

    labels = {
        "imagenet_resnet50": "ImageNet ResNet-50",
        "dinov2_vits14": "DINOv2 ViT-S/14",
        "clip2brain_vit_b32": "Clip2Brain ViT-B/32",
        "clip2brain_rn50": "Clip2Brain RN50",
        "prf_adaptive": "pRF-RouteCLIP",
    }
    model_order = tuple(EXTERNAL_MODELS) + REFERENCE_MODELS
    contrasts = {
        "pRF-RouteCLIP - ImageNet ResNet-50": ("prf_adaptive", "imagenet_resnet50"),
        "pRF-RouteCLIP - DINOv2 ViT-S/14": ("prf_adaptive", "dinov2_vits14"),
        "ImageNet ResNet-50 - Clip2Brain ViT-B/32": (
            "imagenet_resnet50",
            "clip2brain_vit_b32",
        ),
        "DINOv2 ViT-S/14 - Clip2Brain ViT-B/32": (
            "dinov2_vits14",
            "clip2brain_vit_b32",
        ),
    }
    report: dict[str, object] = {
        "status": "complete",
        "protocol_id": reference["protocol_id"],
        "subjects": subjects,
        "inference_unit": "subject",
        "within_subject_aggregation": "reliable-vertex-count-weighted hemispheres",
        "between_subject_aggregation": "equal-weight subject mean",
        "bootstrap_samples": args.bootstrap_samples,
        "statistics_seed": args.seed,
        "model_labels": labels,
        "per_subject_external": per_subject,
        "model_statistics": {},
        "contrasts": {},
        "verification": {
            "heldout_nsd_ids_equal_to_prf_routeclip": True,
            "reliable_masks_equal_to_prf_routeclip": True,
            "saved_metrics_recomputed": True,
        },
    }
    for model_name in model_order:
        report["model_statistics"][model_name] = {
            metric: model_statistics(values[model_name][metric], args.bootstrap_samples, args.seed)
            for metric in ("correlation", "r2")
        }
    for contrast, (model_name, comparator) in contrasts.items():
        report["contrasts"][contrast] = {
            metric: paired_statistics(
                values[model_name][metric] - values[comparator][metric],
                args.bootstrap_samples,
                args.seed,
            )
            for metric in ("correlation", "r2")
        }

    destination = encoding_root / "benchmark_v2_external_comparison"
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "summary.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    with (destination / "per_subject.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("subject", "model", "correlation", "r2", "vertices"))
        for model_name in model_order:
            for subject in subjects:
                subject_name = f"subj{subject:02d}"
                vertices = reference["per_subject"][subject_name]["prf_adaptive"][
                    "reliable_visual_vertices"
                ]
                writer.writerow(
                    (
                        subject,
                        model_name,
                        values[model_name]["correlation"][subject - 1],
                        values[model_name]["r2"][subject - 1],
                        vertices,
                    )
                )
    with (destination / "model_summary.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.writer(stream)
        writer.writerow(
            (
                "model",
                "label",
                "correlation_mean",
                "correlation_sd",
                "correlation_ci_low",
                "correlation_ci_high",
                "r2_mean",
                "r2_sd",
                "r2_ci_low",
                "r2_ci_high",
            )
        )
        for model_name in model_order:
            statistics = report["model_statistics"][model_name]
            correlation = statistics["correlation"]
            r2 = statistics["r2"]
            writer.writerow(
                (
                    model_name,
                    labels[model_name],
                    correlation["mean"],
                    correlation["standard_deviation"],
                    *correlation["subject_bootstrap_95ci"],
                    r2["mean"],
                    r2["standard_deviation"],
                    *r2["subject_bootstrap_95ci"],
                )
            )
    with (destination / "contrast_summary.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.writer(stream)
        writer.writerow(
            (
                "contrast",
                "correlation_delta",
                "correlation_ci_low",
                "correlation_ci_high",
                "positive_subjects",
                "subjects",
                "exact_p",
                "paired_dz",
            )
        )
        for contrast, statistics in report["contrasts"].items():
            correlation = statistics["correlation"]
            writer.writerow(
                (
                    contrast,
                    correlation["mean_delta"],
                    *correlation["subject_bootstrap_95ci"],
                    correlation["positive_subjects"],
                    correlation["subjects"],
                    correlation["exact_two_sided_sign_flip_p"],
                    correlation["paired_dz"],
                )
            )
    write_markdown(destination / "REPORT.md", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
