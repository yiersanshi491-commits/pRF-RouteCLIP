"""Summarize the eight-subject joint-pRF versus canonical fwRF experiment."""

from __future__ import annotations

import csv
import itertools
import json
from pathlib import Path

import numpy as np


SUBJECTS = tuple(range(1, 9))
JOINT_ROOT = "benchmark_v2_caffenet_joint_prf_k64_s3_fwrf_solver"
CANONICAL_ROOT = "benchmark_v2_canonical_deepnet_fwrf"
BOOTSTRAP_REPETITIONS = 100_000
BOOTSTRAP_SEED = 42
NONINFERIORITY_MARGIN_R = 0.005

# This value was corrected from the original run log after timing audit.
TIMING_OVERRIDES_HOURS = {"subj05": {"canonical": 9.117}}


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def bootstrap_mean_ci(
    values: np.ndarray, rng: np.random.Generator, repetitions: int
) -> list[float]:
    indices = rng.integers(0, values.size, size=(repetitions, values.size))
    means = values[indices].mean(axis=1)
    return [float(value) for value in np.quantile(means, (0.025, 0.975))]


def sign_flip_distribution(values: np.ndarray) -> np.ndarray:
    signs = np.asarray(
        list(itertools.product((-1.0, 1.0), repeat=values.size)),
        dtype=np.float64,
    )
    return (signs * values).mean(axis=1)


def paired_statistics(
    values: np.ndarray,
    rng: np.random.Generator,
    *,
    noninferiority_margin: float | None = None,
) -> dict:
    null = sign_flip_distribution(values)
    observed = float(values.mean())
    result = {
        "mean_delta": observed,
        "subject_sd": float(values.std(ddof=1)),
        "bootstrap_95_ci": bootstrap_mean_ci(
            values, rng, BOOTSTRAP_REPETITIONS
        ),
        "exact_two_sided_sign_flip_p": float(
            np.mean(np.abs(null) >= abs(observed) - 1e-15)
        ),
        "paired_dz": float(observed / values.std(ddof=1)),
        "positive_subjects": int(np.sum(values > 0)),
        "negative_subjects": int(np.sum(values < 0)),
        "zero_subjects": int(np.sum(values == 0)),
    }
    if noninferiority_margin is not None:
        shifted = values + noninferiority_margin
        shifted_null = sign_flip_distribution(shifted)
        observed_shifted = float(shifted.mean())
        result["noninferiority"] = {
            "margin": noninferiority_margin,
            "null": f"mean_delta <= -{noninferiority_margin}",
            "observed_mean_delta_plus_margin": observed_shifted,
            "exact_one_sided_shifted_sign_flip_p": float(
                np.mean(shifted_null >= observed_shifted - 1e-15)
            ),
            "bootstrap_ci_lower_exceeds_negative_margin": bool(
                result["bootstrap_95_ci"][0] > -noninferiority_margin
            ),
        }
    return result


def runtime_hours(path: Path) -> float | None:
    if not path.exists():
        return None
    report = read_json(path)
    seconds = report.get("total_active_seconds")
    return float(seconds) / 3600 if seconds is not None else None


def main() -> None:
    workspace = Path(__file__).resolve().parent.parent
    encoding_root = workspace / "clip2brain_results" / "encoding"
    rows = []

    for subject in SUBJECTS:
        subject_name = f"subj{subject:02d}"
        joint_dir = encoding_root / JOINT_ROOT / subject_name
        canonical_dir = encoding_root / CANONICAL_ROOT / subject_name
        joint = read_json(joint_dir / "summary.json")
        canonical = read_json(canonical_dir / "summary.json")
        joint_verification = read_json(joint_dir / "verification.json")
        canonical_verification = read_json(canonical_dir / "verification.json")
        if joint["status"] != "complete" or canonical["status"] != "complete":
            raise ValueError(f"Incomplete result for {subject_name}")
        if (
            joint_verification["status"] != "verified"
            or canonical_verification["status"] != "verified"
        ):
            raise ValueError(f"Unverified result for {subject_name}")

        joint_hours = runtime_hours(joint_dir / "runtime_metrics.json")
        canonical_hours = runtime_hours(canonical_dir / "runtime_metrics.json")
        overrides = TIMING_OVERRIDES_HOURS.get(subject_name, {})
        joint_hours = overrides.get("joint", joint_hours)
        canonical_hours = overrides.get("canonical", canonical_hours)

        row = {
            "subject": subject_name,
            "joint_r": float(joint["overall_mean_correlation"]),
            "canonical_r": float(canonical["overall_mean_correlation"]),
            "joint_r2": float(joint["overall_mean_r2"]),
            "canonical_r2": float(canonical["overall_mean_r2"]),
            "joint_hours": joint_hours,
            "canonical_hours": canonical_hours,
        }
        row["delta_r"] = row["joint_r"] - row["canonical_r"]
        row["delta_r2"] = row["joint_r2"] - row["canonical_r2"]
        row["speedup"] = (
            canonical_hours / joint_hours
            if joint_hours is not None and canonical_hours is not None
            else None
        )
        rows.append(row)

    rng = np.random.default_rng(BOOTSTRAP_SEED)
    delta_r = np.asarray([row["delta_r"] for row in rows])
    delta_r2 = np.asarray([row["delta_r2"] for row in rows])
    timed_rows = [row for row in rows if row["speedup"] is not None]
    joint_hours = np.asarray([row["joint_hours"] for row in timed_rows])
    canonical_hours = np.asarray([row["canonical_hours"] for row in timed_rows])
    speedups = np.asarray([row["speedup"] for row in timed_rows])

    report = {
        "status": "complete",
        "subjects": list(SUBJECTS),
        "inference_unit": "subject",
        "models": {
            "joint_prf": {
                "candidate_count_per_hemisphere": 192,
                "mean_r": float(np.mean([row["joint_r"] for row in rows])),
                "mean_r2": float(np.mean([row["joint_r2"] for row in rows])),
            },
            "canonical_fwrf": {
                "candidate_count_per_hemisphere": 2250,
                "mean_r": float(np.mean([row["canonical_r"] for row in rows])),
                "mean_r2": float(
                    np.mean([row["canonical_r2"] for row in rows])
                ),
            },
        },
        "candidate_compression": {
            "factor": 2250 / 192,
            "reduction_fraction": 1 - 192 / 2250,
        },
        "paired_statistics": {
            "correlation": paired_statistics(
                delta_r, rng, noninferiority_margin=NONINFERIORITY_MARGIN_R
            ),
            "r2": paired_statistics(delta_r2, rng),
        },
        "efficiency": {
            "timed_subjects": [row["subject"] for row in timed_rows],
            "timing_scope": (
                "candidate construction, pooling, fitting, held-out prediction, "
                "and evaluation; shared activation extraction excluded"
            ),
            "mean_joint_hours": float(joint_hours.mean()),
            "mean_canonical_hours": float(canonical_hours.mean()),
            "ratio_of_mean_hours": float(canonical_hours.mean() / joint_hours.mean()),
            "mean_within_subject_speedup": float(speedups.mean()),
            "speedup_range": [float(speedups.min()), float(speedups.max())],
            "timing_overrides_hours": TIMING_OVERRIDES_HOURS,
        },
        "per_subject": rows,
        "bootstrap": {
            "method": "paired nonparametric percentile bootstrap over subjects",
            "repetitions": BOOTSTRAP_REPETITIONS,
            "seed": BOOTSTRAP_SEED,
        },
        "noninferiority_note": (
            "The absolute r margin was fixed before the final eight-subject "
            "aggregation but was not externally preregistered."
        ),
    }

    output_json = encoding_root / "joint_prf_canonical_eight_subject_statistics.json"
    output_csv = encoding_root / "joint_prf_canonical_eight_subject_per_subject.csv"
    output_json.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    with output_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
