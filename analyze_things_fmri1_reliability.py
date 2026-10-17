"""Reliability-aware analysis for the THINGS-fMRI1 encoding benchmark."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr


PROTOCOL_ID = "things_fmri1_principal_v2"
METHODS = {
    "global_clip": "Global CLIP",
    "fixed_prf_center": "Fixed pRF-center",
    "prf_routeclip": "pRF-RouteCLIP",
}
ROI_NAMES = {1: "V1", 2: "V2", 3: "V3", 4: "hV4"}


def load_bilateral_metrics(
    output_dir: Path, subject: str, method: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    parts = []
    for hemisphere in ("lh", "rh"):
        path = (
            output_dir
            / "encoding"
            / PROTOCOL_ID
            / method
            / subject
            / hemisphere
            / "metrics.npz"
        )
        with np.load(path) as archive:
            parts.append(
                (
                    np.asarray(archive["voxel_indices"], dtype=np.int64),
                    np.asarray(archive["correlation"], dtype=np.float64),
                    np.asarray(archive["r2"], dtype=np.float64),
                )
            )
    indices = np.concatenate([part[0] for part in parts])
    order = np.argsort(indices)
    if np.unique(indices).size != indices.size:
        raise ValueError(f"Duplicate voxel indices in {method}")
    return (
        indices[order],
        np.concatenate([part[1] for part in parts])[order],
        np.concatenate([part[2] for part in parts])[order],
    )


def reliability_strata(noise_ceiling_pct: np.ndarray) -> dict[str, np.ndarray]:
    nc = np.asarray(noise_ceiling_pct, dtype=np.float64)
    finite = np.isfinite(nc)
    positive = finite & (nc > 0)
    if not np.any(positive):
        raise ValueError("No voxels have a positive single-trial noise ceiling")
    median = float(np.median(nc[finite]))
    return {
        "all": finite,
        "nc_positive": positive,
        "nc_gt_2pct": finite & (nc > 2.0),
        "nc_gt_5pct": finite & (nc > 5.0),
        "top50pct": finite & (nc >= median),
    }


def summarize_mask(
    mask: np.ndarray,
    noise_ceiling_pct: np.ndarray,
    correlation: np.ndarray,
    r2: np.ndarray,
) -> dict[str, float | int | None]:
    mask = np.asarray(mask, dtype=bool)
    nc_pct = np.asarray(noise_ceiling_pct, dtype=np.float64)[mask]
    corr = np.asarray(correlation, dtype=np.float64)[mask]
    raw_r2 = np.asarray(r2, dtype=np.float64)[mask]
    valid = np.isfinite(nc_pct) & np.isfinite(corr) & np.isfinite(raw_r2)
    nc_pct = nc_pct[valid]
    corr = corr[valid]
    raw_r2 = raw_r2[valid]
    if nc_pct.size == 0:
        return {"voxels": 0}
    positive = nc_pct > 0
    normalized = raw_r2[positive] / (nc_pct[positive] / 100.0)
    ceiling_r = np.sqrt(nc_pct[positive] / 100.0)
    return {
        "voxels": int(nc_pct.size),
        "positive_nc_voxels": int(np.sum(positive)),
        "mean_noise_ceiling_pct": float(np.mean(nc_pct)),
        "median_noise_ceiling_pct": float(np.median(nc_pct)),
        "mean_correlation": float(np.mean(corr)),
        "median_correlation": float(np.median(corr)),
        "mean_r2": float(np.mean(raw_r2)),
        "median_r2": float(np.median(raw_r2)),
        "mean_nc_corrected_r2": (
            float(np.mean(normalized)) if normalized.size else None
        ),
        "median_nc_corrected_r2": (
            float(np.median(normalized)) if normalized.size else None
        ),
        "ratio_of_mean_r2_to_mean_nc": (
            float(np.mean(raw_r2[positive]) / np.mean(nc_pct[positive] / 100.0))
            if normalized.size
            else None
        ),
        "mean_correlation_ceiling": (
            float(np.mean(ceiling_r)) if ceiling_r.size else None
        ),
        "ratio_of_mean_r_to_mean_ceiling": (
            float(np.mean(corr[positive]) / np.mean(ceiling_r))
            if ceiling_r.size
            else None
        ),
    }


def quartile_masks(noise_ceiling_pct: np.ndarray) -> dict[str, np.ndarray]:
    nc = np.asarray(noise_ceiling_pct, dtype=np.float64)
    finite = np.isfinite(nc)
    values = nc[finite]
    edges = np.quantile(values, [0.25, 0.5, 0.75])
    return {
        "Q1_lowest": finite & (nc <= edges[0]),
        "Q2": finite & (nc > edges[0]) & (nc <= edges[1]),
        "Q3": finite & (nc > edges[1]) & (nc <= edges[2]),
        "Q4_highest": finite & (nc > edges[2]),
    }


def finite_spearman(x: np.ndarray, y: np.ndarray) -> dict[str, float | int]:
    valid = np.isfinite(x) & np.isfinite(y)
    if np.sum(valid) < 3:
        return {"n": int(np.sum(valid)), "rho": float("nan"), "pvalue": float("nan")}
    result = spearmanr(x[valid], y[valid])
    return {"n": int(np.sum(valid)), "rho": float(result.statistic), "pvalue": float(result.pvalue)}


def analyze(output_dir: Path, subject: str) -> dict:
    metadata_path = (
        output_dir / "prepared" / PROTOCOL_ID / subject / "voxel_metadata.npz"
    )
    with np.load(metadata_path) as metadata:
        nc = np.asarray(metadata["noise_ceiling"], dtype=np.float64)
        nc_test = np.asarray(metadata["noise_ceiling_testset"], dtype=np.float64)
        roi = np.asarray(metadata["visual_roi"], dtype=np.int16)

    metrics = {}
    reference_indices = None
    for method in METHODS:
        indices, correlation, r2 = load_bilateral_metrics(output_dir, subject, method)
        if reference_indices is None:
            reference_indices = indices
        else:
            np.testing.assert_array_equal(indices, reference_indices)
        metrics[method] = {"correlation": correlation, "r2": r2}
    np.testing.assert_array_equal(reference_indices, np.arange(nc.size))

    strata = reliability_strata(nc)
    model_summaries = {
        method: {
            name: summarize_mask(mask, nc, values["correlation"], values["r2"])
            for name, mask in strata.items()
        }
        for method, values in metrics.items()
    }

    comparisons = {
        "fixed_minus_global": ("fixed_prf_center", "global_clip"),
        "adaptive_minus_fixed": ("prf_routeclip", "fixed_prf_center"),
        "adaptive_minus_global": ("prf_routeclip", "global_clip"),
    }
    delta_summaries = {}
    for comparison, (current, reference) in comparisons.items():
        delta_summaries[comparison] = {}
        for name, mask in strata.items():
            delta_summaries[comparison][name] = summarize_mask(
                mask,
                nc,
                metrics[current]["correlation"] - metrics[reference]["correlation"],
                metrics[current]["r2"] - metrics[reference]["r2"],
            )

    quartiles = {}
    for name, mask in quartile_masks(nc).items():
        quartiles[name] = {
            "noise_ceiling": {
                "voxels": int(np.sum(mask)),
                "minimum_pct": float(np.min(nc[mask])),
                "maximum_pct": float(np.max(nc[mask])),
                "median_pct": float(np.median(nc[mask])),
            },
            "models": {
                method: summarize_mask(
                    mask, nc, values["correlation"], values["r2"]
                )
                for method, values in metrics.items()
            },
            "adaptive_minus_fixed": summarize_mask(
                mask,
                nc,
                metrics["prf_routeclip"]["correlation"]
                - metrics["fixed_prf_center"]["correlation"],
                metrics["prf_routeclip"]["r2"]
                - metrics["fixed_prf_center"]["r2"],
            ),
        }

    roi_summaries = {}
    for code, label in ROI_NAMES.items():
        roi_mask = roi == code
        roi_summaries[label] = {
            method: {
                name: summarize_mask(
                    roi_mask & mask, nc, values["correlation"], values["r2"]
                )
                for name, mask in strata.items()
            }
            for method, values in metrics.items()
        }

    reliability_associations = {
        method: finite_spearman(nc, values["correlation"])
        for method, values in metrics.items()
    }
    reliability_associations["adaptive_minus_fixed"] = finite_spearman(
        nc,
        metrics["prf_routeclip"]["correlation"]
        - metrics["fixed_prf_center"]["correlation"],
    )

    return {
        "status": "complete",
        "protocol_id": PROTOCOL_ID,
        "subject": subject,
        "noise_ceiling_units": "percentage of explainable variance",
        "nc_corrected_r2_definition": "raw voxelwise R2 / (nc_singletrial / 100)",
        "nc_corrected_values_clipped": False,
        "interpretation": (
            "Descriptive single-subject reliability analysis; masks are fixed from "
            "official reliability metadata and shared by all models."
        ),
        "noise_ceiling": {
            "voxels": int(nc.size),
            "singletrial_mean_pct": float(np.mean(nc)),
            "singletrial_median_pct": float(np.median(nc)),
            "repeat12_mean_pct": float(np.mean(nc_test)),
            "repeat12_median_pct": float(np.median(nc_test)),
        },
        "models": model_summaries,
        "comparisons": delta_summaries,
        "reliability_quartiles": quartiles,
        "roi": roi_summaries,
        "spearman_noise_ceiling_vs_correlation": reliability_associations,
    }


def write_csv(path: Path, report: dict) -> None:
    rows = []
    for method, strata in report["models"].items():
        for stratum, summary in strata.items():
            rows.append({"kind": "model", "name": method, "stratum": stratum, **summary})
    for comparison, strata in report["comparisons"].items():
        for stratum, summary in strata.items():
            rows.append(
                {"kind": "comparison", "name": comparison, "stratum": stratum, **summary}
            )
    fields = sorted({key for row in rows for key in row})
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def fmt(value: float | int | None, digits: int = 5) -> str:
    if value is None:
        return "NA"
    if isinstance(value, int):
        return str(value)
    return f"{value:.{digits}f}"


def write_markdown(path: Path, report: dict) -> None:
    lines = [
        f"# THINGS-fMRI1 {report['subject']} reliability-aware encoding analysis",
        "",
        "## Noise ceiling",
        "",
        "| Target | Mean explainable variance | Median explainable variance |",
        "|---|---:|---:|",
        f"| Single trial | {report['noise_ceiling']['singletrial_mean_pct']:.3f}% | {report['noise_ceiling']['singletrial_median_pct']:.3f}% |",
        f"| 12-repeat mean | {report['noise_ceiling']['repeat12_mean_pct']:.3f}% | {report['noise_ceiling']['repeat12_median_pct']:.3f}% |",
        "",
        "## Reliability-stratified model results",
        "",
        "`NC-corrected R2` is computed voxelwise as raw `R2 / (NC / 100)` and is not clipped.",
        "",
        "| Stratum | Model | Voxels | Mean r | Mean R2 | Median NC-corrected R2 | Ratio of mean R2 to mean NC |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    display_strata = ("all", "nc_gt_2pct", "nc_gt_5pct", "top50pct")
    for stratum in display_strata:
        for method, label in METHODS.items():
            values = report["models"][method][stratum]
            lines.append(
                "| "
                + " | ".join(
                    [
                        stratum,
                        label,
                        fmt(values.get("voxels"), 0),
                        fmt(values.get("mean_correlation")),
                        fmt(values.get("mean_r2")),
                        fmt(values.get("median_nc_corrected_r2")),
                        fmt(values.get("ratio_of_mean_r2_to_mean_nc")),
                    ]
                )
                + " |"
            )
    lines.extend(
        [
            "",
            "## Paired model differences",
            "",
            "| Stratum | Comparison | Voxels | Delta mean r | Delta mean R2 | Median delta NC-corrected R2 |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for stratum in display_strata:
        for comparison in ("fixed_minus_global", "adaptive_minus_fixed"):
            values = report["comparisons"][comparison][stratum]
            lines.append(
                "| "
                + " | ".join(
                    [
                        stratum,
                        comparison,
                        fmt(values.get("voxels"), 0),
                        fmt(values.get("mean_correlation")),
                        fmt(values.get("mean_r2")),
                        fmt(values.get("median_nc_corrected_r2")),
                    ]
                )
                + " |"
            )
    lines.extend(
        [
            "",
            "## Reliability quartiles",
            "",
            "| Quartile | NC range | RouteCLIP mean r | Adaptive - Fixed mean r |",
            "|---|---:|---:|---:|",
        ]
    )
    for name, values in report["reliability_quartiles"].items():
        nc_values = values["noise_ceiling"]
        lines.append(
            f"| {name} | {nc_values['minimum_pct']:.3f}% to {nc_values['maximum_pct']:.3f}% | "
            f"{values['models']['prf_routeclip']['mean_correlation']:.5f} | "
            f"{values['adaptive_minus_fixed']['mean_correlation']:.5f} |"
        )
    lines.extend(
        [
            "",
            "## Interpretation boundary",
            "",
            "These summaries describe one deeply sampled subject. Reliability thresholds are based only on official THINGS-fMRI1 metadata and are shared by all models; they are not selected from model performance. Image-level bootstrap and multi-subject inference remain separate analyses.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=root / "clip2brain_results")
    parser.add_argument("--subject", choices=("sub-01", "sub-02", "sub-03"), default="sub-01")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    output_dir = args.output_dir.resolve()
    report = analyze(output_dir, args.subject)
    destination = output_dir / "analysis" / PROTOCOL_ID / args.subject / "reliability"
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "reliability_analysis.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    write_csv(destination / "reliability_summary.csv", report)
    write_markdown(destination / "RELIABILITY_ANALYSIS.md", report)
    print(destination / "RELIABILITY_ANALYSIS.md")


if __name__ == "__main__":
    main()
