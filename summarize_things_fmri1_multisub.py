"""Aggregate the frozen three-subject THINGS-fMRI1 encoding experiments."""

from __future__ import annotations

import argparse
import csv
import itertools
import json
from pathlib import Path

import numpy as np


SUBJECTS = ("sub-01", "sub-02", "sub-03")
METHODS = ("global_clip", "fixed_prf_center", "prf_routeclip")
PRINCIPAL_PROTOCOL = "things_fmri1_principal_v2"
REPEAT_PROTOCOL = "things_fmri1_repeat100_v2"


def read_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def method_summary(root: Path, protocol: str, method: str, subject: str) -> dict:
    return read_json(root / "encoding" / protocol / method / subject / "summary.json")


def verification(root: Path, protocol: str, subject: str) -> dict:
    return read_json(root / "verification" / protocol / subject / "verification.json")


def reliability(root: Path, subject: str) -> dict:
    return read_json(
        root
        / "analysis"
        / PRINCIPAL_PROTOCOL
        / subject
        / "reliability"
        / "reliability_analysis.json"
    )


def exact_sign_flip_p(values: list[float]) -> float:
    observed = abs(float(np.mean(values)))
    statistics = []
    for signs in itertools.product((-1.0, 1.0), repeat=len(values)):
        statistics.append(abs(float(np.mean(np.asarray(values) * signs))))
    return float(np.mean(np.asarray(statistics) >= observed - 1e-15))


def make_row(subject: str, root: Path) -> dict[str, float | int | str]:
    principal = {
        method: method_summary(root, PRINCIPAL_PROTOCOL, method, subject)
        for method in METHODS
    }
    repeat = {
        method: method_summary(root, REPEAT_PROTOCOL, method, subject)
        for method in METHODS
    }
    principal_verify = verification(root, PRINCIPAL_PROTOCOL, subject)
    repeat_verify = verification(root, REPEAT_PROTOCOL, subject)
    rel = reliability(root, subject)
    p = {
        method: principal[method]["bilateral_voxel_weighted"]["correlation"]
        for method in METHODS
    }
    r = {
        method: repeat[method]["bilateral_voxel_weighted"]["correlation"]
        for method in METHODS
    }
    single = {
        method: repeat[method]["bilateral_voxel_weighted"][
            "mean_session_single_trial_correlation"
        ]
        for method in METHODS
    }
    p_ci = principal_verify["comparisons"]["adaptive_minus_fixed"][
        "image_bootstrap_95_ci"
    ]
    r_ci = repeat_verify["comparisons"]["adaptive_minus_fixed"][
        "image_bootstrap_95_ci"
    ]
    nc_gt5_route = rel["models"]["prf_routeclip"]["nc_gt_5pct"]
    nc_gt5_delta = rel["comparisons"]["adaptive_minus_fixed"]["nc_gt_5pct"]
    quartiles = rel["reliability_quartiles"]
    return {
        "subject": subject,
        "voxels": rel["noise_ceiling"]["voxels"],
        "nc_singletrial_mean_pct": rel["noise_ceiling"]["singletrial_mean_pct"],
        "nc_singletrial_median_pct": rel["noise_ceiling"]["singletrial_median_pct"],
        "nc_repeat12_mean_pct": rel["noise_ceiling"]["repeat12_mean_pct"],
        "nc_repeat12_median_pct": rel["noise_ceiling"]["repeat12_median_pct"],
        "principal_global_r": p["global_clip"],
        "principal_fixed_r": p["fixed_prf_center"],
        "principal_route_r": p["prf_routeclip"],
        "principal_fixed_minus_global": p["fixed_prf_center"] - p["global_clip"],
        "principal_route_minus_fixed": p["prf_routeclip"] - p["fixed_prf_center"],
        "principal_route_minus_fixed_ci_low": p_ci[0],
        "principal_route_minus_fixed_ci_high": p_ci[1],
        "principal_nc_gt5_voxels": nc_gt5_route["voxels"],
        "principal_route_nc_gt5_r": nc_gt5_route["mean_correlation"],
        "principal_route_minus_fixed_nc_gt5": nc_gt5_delta["mean_correlation"],
        "principal_q1_route_minus_fixed": quartiles["Q1_lowest"][
            "adaptive_minus_fixed"
        ]["mean_correlation"],
        "principal_q2_route_minus_fixed": quartiles["Q2"]["adaptive_minus_fixed"][
            "mean_correlation"
        ],
        "principal_q3_route_minus_fixed": quartiles["Q3"]["adaptive_minus_fixed"][
            "mean_correlation"
        ],
        "principal_q4_route_minus_fixed": quartiles["Q4_highest"][
            "adaptive_minus_fixed"
        ]["mean_correlation"],
        "repeat_global_single_session_r": single["global_clip"],
        "repeat_fixed_single_session_r": single["fixed_prf_center"],
        "repeat_route_single_session_r": single["prf_routeclip"],
        "repeat_global_r": r["global_clip"],
        "repeat_fixed_r": r["fixed_prf_center"],
        "repeat_route_r": r["prf_routeclip"],
        "repeat_fixed_minus_global": r["fixed_prf_center"] - r["global_clip"],
        "repeat_route_minus_fixed": r["prf_routeclip"] - r["fixed_prf_center"],
        "repeat_route_minus_fixed_ci_low": r_ci[0],
        "repeat_route_minus_fixed_ci_high": r_ci[1],
        "repeat_route_amplification": r["prf_routeclip"] / single["prf_routeclip"],
    }


def numeric_summary(rows: list[dict], column: str) -> dict:
    values = np.asarray([float(row[column]) for row in rows], dtype=np.float64)
    return {
        "mean": float(np.mean(values)),
        "sd": float(np.std(values, ddof=1)),
        "minimum": float(np.min(values)),
        "maximum": float(np.max(values)),
        "positive_subjects": int(np.sum(values > 0)),
        "subjects": int(values.size),
        "exact_two_sided_sign_flip_p": exact_sign_flip_p(values.tolist()),
    }


def write_markdown(path: Path, rows: list[dict], stats: dict) -> None:
    lines = [
        "# THINGS-fMRI1 three-subject encoding summary",
        "",
        "## Principal single-trial benchmark",
        "",
        "| Subject | Voxels | Global | Fixed | RouteCLIP | Route - Fixed | 95% image-bootstrap CI |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['subject']} | {row['voxels']} | {row['principal_global_r']:.5f} | "
            f"{row['principal_fixed_r']:.5f} | {row['principal_route_r']:.5f} | "
            f"{row['principal_route_minus_fixed']:+.5f} | "
            f"[{row['principal_route_minus_fixed_ci_low']:.5f}, "
            f"{row['principal_route_minus_fixed_ci_high']:.5f}] |"
        )
    lines.extend(
        [
            "",
            "Equal-weighted subject means: "
            f"Global `{stats['means']['principal_global_r']:.5f}`, "
            f"Fixed `{stats['means']['principal_fixed_r']:.5f}`, "
            f"RouteCLIP `{stats['means']['principal_route_r']:.5f}`. "
            f"Route - Fixed is `{stats['principal_route_minus_fixed']['mean']:+.5f}` "
            f"with 3/3 positive subjects; the exact two-sided sign-flip p value is "
            f"`{stats['principal_route_minus_fixed']['exact_two_sided_sign_flip_p']:.2f}`.",
            "",
            "## Reliability control",
            "",
            "| Subject | Single-trial NC mean | RouteCLIP all | RouteCLIP NC>5% | Route - Fixed NC>5% |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for row in rows:
        lines.append(
            f"| {row['subject']} | {row['nc_singletrial_mean_pct']:.3f}% | "
            f"{row['principal_route_r']:.5f} | {row['principal_route_nc_gt5_r']:.5f} | "
            f"{row['principal_route_minus_fixed_nc_gt5']:+.5f} |"
        )
    lines.extend(
        [
            "",
            "## Independent 100-image, 12-repeat mean test",
            "",
            "| Subject | Global | Fixed | RouteCLIP | Route - Fixed | 95% image-bootstrap CI |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in rows:
        lines.append(
            f"| {row['subject']} | {row['repeat_global_r']:.5f} | "
            f"{row['repeat_fixed_r']:.5f} | {row['repeat_route_r']:.5f} | "
            f"{row['repeat_route_minus_fixed']:+.5f} | "
            f"[{row['repeat_route_minus_fixed_ci_low']:.5f}, "
            f"{row['repeat_route_minus_fixed_ci_high']:.5f}] |"
        )
    lines.extend(
        [
            "",
            "Equal-weighted subject means: "
            f"Global `{stats['means']['repeat_global_r']:.5f}`, "
            f"Fixed `{stats['means']['repeat_fixed_r']:.5f}`, "
            f"RouteCLIP `{stats['means']['repeat_route_r']:.5f}`; "
            f"Route - Fixed `{stats['repeat_route_minus_fixed']['mean']:+.5f}` "
            "with 3/3 positive subjects.",
            "",
            "The three subjects are deeply sampled but n=3 is insufficient for conventional "
            "group-level significance. Subject-level direction and image-bootstrap intervals are "
            "reported descriptively.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sub01-output", default=root / "clip2brain_results_rerun_sub01_ica_v3", type=Path
    )
    parser.add_argument(
        "--multisub-output",
        default=root / "clip2brain_results_rerun_things_multisub_v1",
        type=Path,
    )
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    roots = {
        "sub-01": args.sub01_output.resolve(),
        "sub-02": args.multisub_output.resolve(),
        "sub-03": args.multisub_output.resolve(),
    }
    destination = (
        args.output_dir.resolve()
        if args.output_dir
        else args.multisub_output.resolve() / "analysis" / "things_fmri1_multisub_v1"
    )
    destination.mkdir(parents=True, exist_ok=True)
    rows = [make_row(subject, roots[subject]) for subject in SUBJECTS]
    csv_path = destination / "things_fmri1_per_subject.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    mean_columns = (
        "principal_global_r",
        "principal_fixed_r",
        "principal_route_r",
        "repeat_global_r",
        "repeat_fixed_r",
        "repeat_route_r",
        "principal_route_nc_gt5_r",
        "principal_route_minus_fixed_nc_gt5",
    )
    stats = {
        "status": "complete",
        "subjects": list(SUBJECTS),
        "inference_boundary": (
            "Descriptive three-subject replication; n=3 exact sign-flip tests have minimum "
            "two-sided p=0.25 and do not support conventional group significance."
        ),
        "means": {
            column: float(np.mean([float(row[column]) for row in rows]))
            for column in mean_columns
        },
        "principal_route_minus_fixed": numeric_summary(
            rows, "principal_route_minus_fixed"
        ),
        "repeat_route_minus_fixed": numeric_summary(rows, "repeat_route_minus_fixed"),
        "principal_fixed_minus_global": numeric_summary(
            rows, "principal_fixed_minus_global"
        ),
        "repeat_fixed_minus_global": numeric_summary(rows, "repeat_fixed_minus_global"),
    }
    with (destination / "things_fmri1_multisub_summary.json").open(
        "w", encoding="utf-8"
    ) as stream:
        json.dump(stats, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
    write_markdown(destination / "THINGS_FMRI1_MULTISUB_REPORT.md", rows, stats)
    print(destination)


if __name__ == "__main__":
    main()
