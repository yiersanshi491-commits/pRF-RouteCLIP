"""Formal THINGS-fMRI1 multi-subject benchmark for pRF-RouteCLIP.

Only the dataset preparation layer is specific to THINGS-fMRI1. Feature
extraction, pRF template construction, source-equivalent ridge fitting, and
the three encoding models are reused from the frozen CNeuroMod benchmark.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from tqdm import tqdm

import cneuromod_benchmark as shared
from benchmark_v2 import OUTER_SEED, OUTER_TEST_SIZE, outer_split
from reproduce_algonauts import atomic_save_npy, write_json


PROTOCOL_ID = "things_fmri1_principal_v2"
SUBJECT = "sub-01"
PRF_R2_THRESHOLD = 0.10
DEFAULT_VOLUME_X_SIZE = 72
EXPECTED_VOXEL_ROWS = {
    "sub-01": 211339,
    "sub-02": 226950,
    "sub-03": 189164,
}
EXPECTED_VOLUME_X_SIZES = {
    "sub-01": 72,
    "sub-02": 72,
    "sub-03": 71,
}
ROI_NAMES = shared.ROI_NAMES
HEMISPHERE_NAMES = shared.HEMISPHERE_NAMES


def configure_shared(subject: str | None = None) -> None:
    """Point the frozen shared model code at this dataset's artifact roots."""
    global SUBJECT
    if subject is not None:
        if subject not in {"sub-01", "sub-02", "sub-03"}:
            raise ValueError(f"Unsupported THINGS-fMRI1 subject: {subject}")
        SUBJECT = subject
    shared.PROTOCOL_ID = PROTOCOL_ID
    shared.SUBJECT = SUBJECT


def source_paths(data_root: Path) -> dict[str, Path]:
    metadata_root = (
        data_root
        / "derivatives"
        / "ICA-betas"
        / SUBJECT
        / "voxel-metadata"
    )
    return {
        "responses": metadata_root / f"{SUBJECT}_task-things_voxel-wise-responses.h5",
        "voxel_metadata": metadata_root / f"{SUBJECT}_task-things_voxel-metadata.tsv",
        "stimulus_metadata": metadata_root
        / f"{SUBJECT}_task-things_stimulus-metadata.tsv",
        "stimuli": data_root / "stimuli" / "images_fmri",
    }


def prepared_root(output_dir: Path) -> Path:
    return output_dir / "prepared" / PROTOCOL_ID / SUBJECT


def polar_to_xy(
    eccentricity: np.ndarray, polar_angle_degrees: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Convert the official east-origin, counterclockwise pRF convention."""
    radians = np.deg2rad(np.asarray(polar_angle_degrees, dtype=np.float64))
    eccentricity = np.asarray(eccentricity, dtype=np.float64)
    x = eccentricity * np.cos(radians)
    y = eccentricity * np.sin(radians)
    return x.astype(np.float32), y.astype(np.float32)


def hemisphere_from_voxel_x(
    voxel_x: np.ndarray, volume_x_size: int = DEFAULT_VOLUME_X_SIZE
) -> np.ndarray:
    """Map zero-based left-to-right anatomical array indices to lh/rh codes."""
    values = np.asarray(voxel_x)
    if volume_x_size <= 1 or np.any((values < 0) | (values >= volume_x_size)):
        raise ValueError("voxel_x lies outside the zero-based subject volume")
    return np.where(values < volume_x_size / 2, 0, 1).astype(np.int8)


def load_principal_stimuli(data_root: Path) -> tuple[pd.DataFrame, list[Path]]:
    paths = source_paths(data_root)
    table = pd.read_csv(paths["stimulus_metadata"])
    required = {
        "trial_type",
        "session",
        "run",
        "subject_id",
        "trial_id",
        "stimulus",
        "concept",
    }
    if not required.issubset(table.columns):
        raise ValueError(f"Missing stimulus metadata columns: {required - set(table.columns)}")
    if len(table) != 9840:
        raise ValueError(f"Expected 9840 presented trials, found {len(table)}")

    principal = table.loc[table["trial_type"] == "train"].copy()
    if len(principal) != 8640 or principal["stimulus"].nunique() != 8640:
        raise ValueError("Expected 8640 unique principal-image trials")
    principal["response_trial_index"] = principal.index.to_numpy(dtype=np.int32)
    # A filename-canonical order is stable across subjects and independent of scan order.
    principal = principal.sort_values("stimulus", kind="stable").reset_index(drop=True)
    if not principal["stimulus"].is_monotonic_increasing:
        raise ValueError("Canonical stimulus ordering failed")

    image_paths = [
        paths["stimuli"] / str(row.concept) / str(row.stimulus)
        for row in principal.itertuples(index=False)
    ]
    missing = [path for path in image_paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            f"Missing {len(missing)} principal images; first missing: {missing[0]}"
        )
    return principal, image_paths


def load_voxel_metadata(
    data_root: Path, prf_r2_threshold: float = PRF_R2_THRESHOLD
) -> tuple[dict[str, np.ndarray], pd.DataFrame]:
    columns = [
        "voxel_id",
        "subject_id",
        "voxel_x",
        "voxel_y",
        "voxel_z",
        "nc_singletrial",
        "nc_testset",
        "splithalf_uncorrected",
        "splithalf_corrected",
        "prf-eccentricity",
        "prf-polarangle",
        "prf-rsquared",
        "prf-size",
        *ROI_NAMES.values(),
    ]
    table = pd.read_csv(source_paths(data_root)["voxel_metadata"], usecols=columns)
    expected_rows = EXPECTED_VOXEL_ROWS[SUBJECT]
    if len(table) != expected_rows:
        raise ValueError(f"Expected {expected_rows} voxel rows, found {len(table)}")
    voxel_ids = table["voxel_id"].to_numpy(dtype=np.int64)
    if not np.array_equal(voxel_ids, np.arange(len(table), dtype=np.int64)):
        raise ValueError("Voxel metadata order is not identical to voxel_id order")
    volume_x_size = EXPECTED_VOLUME_X_SIZES[SUBJECT]
    voxel_x = table["voxel_x"].to_numpy(dtype=np.int16)
    if np.any((voxel_x < 0) | (voxel_x >= volume_x_size)):
        raise ValueError("voxel_x lies outside the documented subject volume")
    if int(voxel_x.max()) != volume_x_size - 1:
        raise ValueError("voxel_x does not reach the documented final volume column")

    roi_columns = list(ROI_NAMES.values())
    roi_membership = table[roi_columns].fillna(0).to_numpy() != 0
    if np.any(roi_membership.sum(axis=1) > 1):
        raise ValueError("V1-hV4 masks overlap")
    numeric = table[
        ["prf-eccentricity", "prf-polarangle", "prf-rsquared", "prf-size"]
    ].to_numpy(dtype=np.float64)
    reliable = (
        (roi_membership.sum(axis=1) == 1)
        & np.isfinite(numeric).all(axis=1)
        & (table["prf-size"].to_numpy() > 0)
        & (table["prf-rsquared"].to_numpy() >= prf_r2_threshold)
    )
    positions = np.flatnonzero(reliable).astype(np.int32)
    if positions.size == 0:
        raise ValueError("No reliable V1-hV4 voxels passed the pRF threshold")

    selected = table.iloc[positions]
    x_degrees, y_degrees = polar_to_xy(
        selected["prf-eccentricity"].to_numpy(),
        selected["prf-polarangle"].to_numpy(),
    )
    hemisphere = hemisphere_from_voxel_x(
        selected["voxel_x"].to_numpy(), volume_x_size=volume_x_size
    )
    visual_roi = (np.argmax(roi_membership[positions], axis=1) + 1).astype(np.int8)
    left_contralateral = float(np.mean(x_degrees[hemisphere == 0] > 0))
    right_contralateral = float(np.mean(x_degrees[hemisphere == 1] < 0))
    if min(left_contralateral, right_contralateral) < 0.75:
        raise ValueError("pRF and anatomical hemisphere conventions are inconsistent")

    metadata = {
        # Shared model code uses beta_positions as the selected response-row map.
        "beta_positions": positions,
        "voxel_ids": voxel_ids[positions].astype(np.int32),
        "voxel_ijk": selected[["voxel_x", "voxel_y", "voxel_z"]].to_numpy(
            dtype=np.int16
        ),
        "hemisphere": hemisphere,
        "visual_roi": visual_roi,
        "x_degrees": x_degrees,
        "y_degrees": y_degrees,
        "size": selected["prf-size"].to_numpy(dtype=np.float32),
        "prf_r2": selected["prf-rsquared"].to_numpy(dtype=np.float32),
        "eccentricity": selected["prf-eccentricity"].to_numpy(dtype=np.float32),
        "polar_angle_degrees": selected["prf-polarangle"].to_numpy(dtype=np.float32),
        "noise_ceiling": selected["nc_singletrial"].to_numpy(dtype=np.float32),
        "noise_ceiling_testset": selected["nc_testset"].to_numpy(dtype=np.float32),
        "splithalf_uncorrected": selected["splithalf_uncorrected"].to_numpy(
            dtype=np.float32
        ),
        "splithalf_corrected": selected["splithalf_corrected"].to_numpy(
            dtype=np.float32
        ),
        "volume_x_size": np.asarray(volume_x_size, dtype=np.int16),
        "midline_x": np.asarray(volume_x_size / 2, dtype=np.float32),
        "left_contralateral_fraction": np.asarray(left_contralateral),
        "right_contralateral_fraction": np.asarray(right_contralateral),
    }
    return metadata, table


def validate_response_axes(response_path: Path, voxel_ids: np.ndarray) -> None:
    with h5py.File(response_path, "r") as archive:
        group = archive["ResponseData"]
        values = group["block0_values"]
        stored_ids = np.asarray(group["block1_values"][:, 0], dtype=np.int64)
        axis = np.asarray(group["axis1"], dtype=np.int64)
        if values.shape != (voxel_ids.size, 9840):
            raise ValueError(f"Unexpected response matrix shape: {values.shape}")
        np.testing.assert_array_equal(stored_ids, voxel_ids)
        np.testing.assert_array_equal(axis, voxel_ids)


def prepare_dataset(
    data_root: Path,
    output_dir: Path,
    prf_r2_threshold: float,
    force: bool,
) -> None:
    destination = prepared_root(output_dir)
    manifest_path = destination / "manifest.json"
    responses_path = destination / "responses.npy"
    metadata_path = destination / "voxel_metadata.npz"
    if all(path.exists() for path in (manifest_path, responses_path, metadata_path)) and not force:
        current = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (
            current.get("status") == "complete"
            and current.get("protocol_id") == PROTOCOL_ID
            and current.get("prf_r2_threshold") == prf_r2_threshold
        ):
            print(f"Valid prepared cache found at {destination}; skipping")
            return

    principal, image_paths = load_principal_stimuli(data_root)
    metadata, voxel_table = load_voxel_metadata(data_root, prf_r2_threshold)
    paths = source_paths(data_root)
    validate_response_axes(paths["responses"], voxel_table["voxel_id"].to_numpy())
    trial_indices = principal["response_trial_index"].to_numpy(dtype=np.int32)
    voxel_positions = np.asarray(metadata["beta_positions"], dtype=np.int64)
    outer_train, heldout = outer_split(
        len(principal), test_size=OUTER_TEST_SIZE, seed=OUTER_SEED
    )

    destination.mkdir(parents=True, exist_ok=True)
    temporary = responses_path.with_suffix(".tmp.npy")
    responses = np.lib.format.open_memmap(
        temporary,
        mode="w+",
        dtype=np.float32,
        shape=(len(principal), voxel_positions.size),
    )
    with h5py.File(paths["responses"], "r") as archive:
        values = archive["ResponseData/block0_values"]
        batch_size = 128
        for start in tqdm(
            range(0, voxel_positions.size, batch_size), desc="Load THINGS-fMRI voxels"
        ):
            stop = min(voxel_positions.size, start + batch_size)
            selected_rows = np.asarray(
                values[voxel_positions[start:stop], :], dtype=np.float32
            )
            responses[:, start:stop] = selected_rows[:, trial_indices].T
    responses.flush()
    if not np.isfinite(responses).all():
        raise ValueError("Prepared response matrix contains non-finite values")
    del responses
    temporary.replace(responses_path)

    np.savez_compressed(metadata_path, **metadata)
    atomic_save_npy(destination / "response_trial_indices.npy", trial_indices)
    atomic_save_npy(destination / "outer_train_indices.npy", outer_train)
    atomic_save_npy(destination / "heldout_indices.npy", heldout)
    image_names = principal["stimulus"].astype(str).tolist()
    write_json(
        manifest_path,
        {
            "status": "complete",
            "protocol_id": PROTOCOL_ID,
            "dataset": "THINGS-fMRI1 / OpenNeuro ds004192",
            "subject": SUBJECT,
            "sample_selection": "trial_type == train; one response per principal image",
            "sample_order": "ascending stimulus filename, stable across subjects",
            "samples": len(principal),
            "outer_train_samples": int(outer_train.size),
            "heldout_samples": int(heldout.size),
            "outer_seed": OUTER_SEED,
            "outer_test_size": OUTER_TEST_SIZE,
            "prf_r2_threshold": prf_r2_threshold,
            "prf_r2_units": "fraction_0_to_1",
            "voxel_selection": "independent pRF R2 and non-overlapping V1-V3/hV4 masks",
            "reliable_visual_voxels": int(voxel_positions.size),
            "voxel_coordinate_origin": "zero-based array indices",
            "hemisphere_convention": (
                f"voxel_x < {int(metadata['volume_x_size']) / 2:g} is lh; "
                f"voxel_x >= {int(metadata['volume_x_size']) / 2:g} is rh"
            ),
            "pRF_angle_convention": "east-origin, counterclockwise-positive degrees",
            "hemisphere_voxels": {
                name: int(np.sum(metadata["hemisphere"] == code))
                for code, name in HEMISPHERE_NAMES.items()
            },
            "roi_voxels": {
                name: int(np.sum(metadata["visual_roi"] == label))
                for label, name in ROI_NAMES.items()
            },
            "response_source": "author ICA-denoised single-trial response table",
            "response_hdf5_shape": [int(voxel_table.shape[0]), 9840],
            "excluded_repeated_test_trials": 1200,
            "excluded_repeated_test_images": 100,
            "image_names": image_names,
            "image_relative_paths": [
                str(path.relative_to(data_root)).replace("\\", "/")
                for path in image_paths
            ],
            "stimulus_order_sha256": hashlib.sha256(
                json.dumps(
                    image_names, ensure_ascii=True, separators=(",", ":")
                ).encode("utf-8")
            ).hexdigest(),
            "response_trial_indices_sha256": shared.arrays_sha256(trial_indices),
            "outer_train_indices_sha256": shared.arrays_sha256(outer_train),
            "heldout_indices_sha256": shared.arrays_sha256(heldout),
        },
    )
    print(
        f"Prepared {len(principal)} images x {voxel_positions.size} reliable visual voxels"
    )


def build_parser() -> argparse.ArgumentParser:
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=("prepare", "smoke", "extract", "global", "fixed", "adaptive", "run"),
    )
    parser.add_argument(
        "--data-root", type=Path, default=root / "things-fmri1-ds004192"
    )
    parser.add_argument(
        "--output-dir", type=Path, default=root / "clip2brain_results"
    )
    parser.add_argument(
        "--subject", choices=("sub-01", "sub-02", "sub-03"), default="sub-01"
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--image-batch-size", type=int, default=1000)
    parser.add_argument("--target-batch-size", type=int, default=64)
    parser.add_argument("--alpha-batch-size", type=int, default=1)
    parser.add_argument(
        "--pca-sample-tokens", type=int, default=shared.PCA_SAMPLE_TOKENS
    )
    parser.add_argument("--prf-r2-threshold", type=float, default=PRF_R2_THRESHOLD)
    parser.add_argument("--smoke-images", type=int, default=4)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--refit-only", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    configure_shared(args.subject)
    data_root = args.data_root.resolve()
    output_dir = args.output_dir.resolve()
    if args.command in ("prepare", "run"):
        prepare_dataset(data_root, output_dir, args.prf_r2_threshold, args.force)

    if args.command == "smoke":
        shared.smoke_test(data_root, output_dir, args.smoke_images)
    if args.command in ("extract", "run"):
        shared.extract_features(
            data_root,
            output_dir,
            args.batch_size,
            args.num_workers,
            args.pca_sample_tokens,
            args.force,
        )
    fit_kwargs = {
        "data_root": data_root,
        "output_dir": output_dir,
        "target_batch_size": args.target_batch_size,
        "alpha_batch_size": args.alpha_batch_size,
        "force": args.force,
    }
    if args.command in ("global", "run"):
        shared.fit_global(**fit_kwargs)
    if args.command in ("fixed", "run"):
        shared.fit_fixed(image_batch_size=args.image_batch_size, **fit_kwargs)
    if args.command in ("adaptive", "run"):
        shared.fit_adaptive(
            image_batch_size=args.image_batch_size,
            refit_only=args.refit_only,
            **fit_kwargs,
        )


if __name__ == "__main__":
    main()
