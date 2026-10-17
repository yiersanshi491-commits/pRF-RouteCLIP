"""Prepare all three feature caches required by the primary benchmark-v2 run."""

from __future__ import annotations

import argparse
from pathlib import Path

from prepare_benchmark_v2_patch_features import prepare_subject
from prepare_multisplit_patch_features import extract_raw_tokens
from reproduce_roi_banded import extract_features


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--subjects", type=int, nargs="+", default=list(range(1, 9)))
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if any(subject not in range(1, 9) for subject in args.subjects):
        parser.error("subjects must be within 1-8")
    workspace = args.workspace.resolve()
    output_dir = args.output_dir.resolve()
    for subject in dict.fromkeys(args.subjects):
        extract_features(
            workspace=workspace, output_dir=output_dir, subject=subject,
            batch_size=args.batch_size, num_workers=args.num_workers,
            limit=None, force=args.force,
        )
        extract_raw_tokens(
            workspace=workspace, output_dir=output_dir, subject=subject,
            batch_size=args.batch_size, num_workers=args.num_workers,
            force=args.force,
        )
        prepare_subject(
            output_dir=output_dir, subject=subject, pca_components=64,
            pca_sample_tokens=16000, transform_batch_size=100, seed=42,
            force=args.force,
        )


if __name__ == "__main__":
    main()
