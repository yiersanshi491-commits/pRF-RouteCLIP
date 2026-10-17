"""Formal CNeuroMod-THINGS sub-01 benchmark for pRF-RouteCLIP.

The model and ridge implementation are shared with benchmark-v2.  This module
only adapts CNeuroMod imagewise GLMsingle betas and volumetric pRF/ROI maps to
that frozen protocol.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
from pathlib import Path

import clip
import h5py
import joblib
import nibabel as nib
import numpy as np
import torch
import torchextractor as tx
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from torch.utils.data import DataLoader
from tqdm import tqdm

from benchmark_v2 import (
    INNER_SEED,
    OUTER_SEED,
    OUTER_TEST_SIZE,
    fit_source_equivalent_ridge,
    outer_split,
)
from reproduce_algonauts import atomic_save_npy, write_json
from reproduce_benchmark_v2_prf import adaptive_selection_split, save_npz_atomic
from reproduce_learned_spatial_assignment import pool_template_features
from reproduce_prf_patch import patch_tokens
from reproduce_roi_banded import (
    ImagePathDataset,
    LAYER_NAMES,
    MODEL_NAME,
    MODULE_NAMES,
)


PROTOCOL_ID = "cneuromod_things_sub01_complete3_v1"
SUBJECT = "sub-01"
PATCH_GRID = 7
PATCH_COUNT = PATCH_GRID**2
RAW_CHANNELS = 768
PCA_COMPONENTS = 64
PCA_SAMPLE_TOKENS = 16_000
STIMULUS_DEGREES = 10.0
PRF_R2_THRESHOLD = 0.10
TEMPLATE_COUNT = 16
CLUSTER_SEED = 42
ROI_NAMES = {1: "V1", 2: "V2", 3: "V3", 4: "hV4"}
HEMISPHERE_NAMES = {0: "lh", 1: "rh"}


def arrays_sha256(*arrays: np.ndarray) -> str:
    digest = hashlib.sha256()
    for array in arrays:
        values = np.ascontiguousarray(array)
        digest.update(str(values.dtype).encode("ascii"))
        digest.update(str(values.shape).encode("ascii"))
        digest.update(values.tobytes())
    return digest.hexdigest()


def find_one(root: Path, pattern: str) -> Path:
    matches = sorted(root.glob(pattern))
    if len(matches) != 1:
        raise FileNotFoundError(
            f"Expected one match for {pattern!r} below {root}, found {len(matches)}"
        )
    return matches[0]


def source_paths(data_root: Path) -> dict[str, Path]:
    return {
        "betas": find_one(
            data_root,
            "THINGS/glmsingle/sub-01/glmsingle/output/"
            "*imageBetas_desc-zscore_statseries.h5",
        ),
        "design": find_one(
            data_root,
            "THINGS/glmsingle/sub-01/glmsingle/input/*imgDesignNumbers.json",
        ),
        "noise_ceiling": find_one(
            data_root,
            "THINGS/glmsingle/sub-01/glmsingle/output/*noiseCeilings*.nii.gz",
        ),
        "clean_mask": find_one(
            data_root,
            "THINGS/glmsingle/sub-01/glmsingle/input/*unionNonNaN_mask.nii",
        ),
        "prf_r2": find_one(
            data_root, "retinotopy/prf/sub-01/prf/output/*stat-R2*.nii.gz"
        ),
        "prf_x": find_one(
            data_root, "retinotopy/prf/sub-01/prf/output/*stat-x*.nii.gz"
        ),
        "prf_y": find_one(
            data_root, "retinotopy/prf/sub-01/prf/output/*stat-y*.nii.gz"
        ),
        "prf_size": find_one(
            data_root, "retinotopy/prf/sub-01/prf/output/*stat-rfsize*.nii.gz"
        ),
        "stimuli": data_root
        / "THINGS/fmriprep/sourcedata/things/stimuli/images_fmri",
    }


def feature_root(output_dir: Path) -> Path:
    return output_dir / "features" / PROTOCOL_ID / SUBJECT


def prepared_root(output_dir: Path) -> Path:
    return output_dir / "prepared" / PROTOCOL_ID / SUBJECT


def result_root(output_dir: Path, method: str) -> Path:
    return output_dir / "encoding" / PROTOCOL_ID / method / SUBJECT


def load_complete_image_table(data_root: Path) -> list[dict[str, object]]:
    paths = source_paths(data_root)
    design = json.loads(paths["design"].read_text(encoding="utf-8"))
    image_lookup = {
        path.stem: path for path in paths["stimuli"].rglob("*.jpg")
    }
    rows = []
    with h5py.File(paths["betas"], "r") as archive:
        for image_name in archive:
            group = archive[image_name]
            if not isinstance(group, h5py.Group):
                continue
            repetitions = int(group["num_reps"][0])
            blanks = int(group["blanks"][0])
            if repetitions != 3 or blanks != 0:
                continue
            design_name = f"{image_name}.jpg"
            if design_name not in design:
                raise KeyError(f"Missing design number for {design_name}")
            if image_name not in image_lookup:
                raise FileNotFoundError(f"Missing stimulus for {image_name}")
            rows.append(
                {
                    "image_name": image_name,
                    "design_number": int(design[design_name]),
                    "path": image_lookup[image_name],
                    "num_reps": repetitions,
                    "blanks": blanks,
                }
            )
    rows.sort(key=lambda row: int(row["design_number"]))
    design_numbers = np.asarray([row["design_number"] for row in rows])
    if np.unique(design_numbers).size != design_numbers.size:
        raise ValueError("Selected design numbers are not unique")
    if len(rows) != 3247:
        raise ValueError(f"Expected 3247 complete-response images, found {len(rows)}")
    return rows


def load_volume(path: Path) -> tuple[nib.Nifti1Image, np.ndarray]:
    image = nib.load(path)
    return image, np.asanyarray(image.dataobj)


def load_voxel_metadata(
    data_root: Path, prf_r2_threshold: float = PRF_R2_THRESHOLD
) -> dict[str, np.ndarray]:
    paths = source_paths(data_root)
    clean_image, clean_values = load_volume(paths["clean_mask"])
    clean = clean_values > 0
    arrays = {}
    for name in ("noise_ceiling", "prf_r2", "prf_x", "prf_y", "prf_size"):
        image, values = load_volume(paths[name])
        if image.shape != clean_image.shape or not np.allclose(
            image.affine, clean_image.affine
        ):
            raise ValueError(f"{name} is not aligned to the GLMsingle mask")
        arrays[name] = values.astype(np.float32, copy=False)

    visual_roi = np.zeros(clean.shape, dtype=np.int8)
    for label, roi_name in ROI_NAMES.items():
        roi_path = find_one(
            data_root,
            "retinotopy/prf/sub-01/rois/"
            f"*res-func_model-npythy_label-{roi_name}_desc-nn_mask.nii.gz",
        )
        roi_image, roi_values = load_volume(roi_path)
        if roi_image.shape != clean_image.shape or not np.allclose(
            roi_image.affine, clean_image.affine
        ):
            raise ValueError(f"{roi_name} is not aligned to the GLMsingle mask")
        roi = roi_values > 0
        if np.any((visual_roi > 0) & roi):
            raise ValueError(f"{roi_name} overlaps another visual ROI")
        visual_roi[roi] = label

    reliable = (
        clean
        & (visual_roi > 0)
        & np.isfinite(arrays["prf_x"])
        & np.isfinite(arrays["prf_y"])
        & np.isfinite(arrays["prf_size"])
        & np.isfinite(arrays["prf_r2"])
        & (arrays["prf_size"] > 0)
        & (arrays["prf_r2"] >= prf_r2_threshold)
    )
    reliable_linear = np.flatnonzero(reliable.reshape(-1))
    clean_linear = np.flatnonzero(clean.reshape(-1))
    clean_position = np.full(clean.size, -1, dtype=np.int32)
    clean_position[clean_linear] = np.arange(clean_linear.size, dtype=np.int32)
    beta_positions = clean_position[reliable_linear]
    if np.any(beta_positions < 0):
        raise ValueError("A reliable voxel lies outside the GLMsingle clean mask")

    ijk = np.column_stack(np.unravel_index(reliable_linear, clean.shape))
    xyz = nib.affines.apply_affine(clean_image.affine, ijk)
    hemisphere = np.where(xyz[:, 0] < 0, 0, 1).astype(np.int8)
    metadata = {
        "beta_positions": beta_positions,
        "volume_linear_indices": reliable_linear.astype(np.int32),
        "hemisphere": hemisphere,
        "visual_roi": visual_roi.reshape(-1)[reliable_linear],
        "x_degrees": arrays["prf_x"].reshape(-1)[reliable_linear],
        "y_degrees": arrays["prf_y"].reshape(-1)[reliable_linear],
        "size": arrays["prf_size"].reshape(-1)[reliable_linear],
        "prf_r2": arrays["prf_r2"].reshape(-1)[reliable_linear],
        "noise_ceiling": arrays["noise_ceiling"].reshape(-1)[reliable_linear],
        "world_xyz": xyz.astype(np.float32),
        "mask_shape": np.asarray(clean.shape, dtype=np.int16),
        "mask_affine": clean_image.affine.astype(np.float64),
    }
    if beta_positions.size == 0 or np.unique(beta_positions).size != beta_positions.size:
        raise ValueError("Reliable voxel mapping is empty or duplicated")
    return metadata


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
    if (
        manifest_path.exists()
        and responses_path.exists()
        and metadata_path.exists()
        and not force
    ):
        current = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (
            current.get("protocol_id") == PROTOCOL_ID
            and current.get("prf_r2_threshold") == prf_r2_threshold
            and current.get("status") == "complete"
        ):
            print(f"Valid prepared cache found at {destination}; skipping")
            return

    rows = load_complete_image_table(data_root)
    metadata = load_voxel_metadata(data_root, prf_r2_threshold)
    image_names = [str(row["image_name"]) for row in rows]
    design_numbers = np.asarray(
        [int(row["design_number"]) for row in rows], dtype=np.int32
    )
    train_indices, heldout_indices = outer_split(
        len(rows), test_size=OUTER_TEST_SIZE, seed=OUTER_SEED
    )
    destination.mkdir(parents=True, exist_ok=True)
    temporary = responses_path.with_suffix(".tmp.npy")
    responses = np.lib.format.open_memmap(
        temporary,
        mode="w+",
        dtype=np.float32,
        shape=(len(rows), metadata["beta_positions"].size),
    )
    beta_path = source_paths(data_root)["betas"]
    beta_positions = np.asarray(metadata["beta_positions"], dtype=np.int64)
    with h5py.File(beta_path, "r") as archive:
        mask_array = np.asarray(archive["mask_array"]) > 0
        if int(mask_array.sum()) != 221272:
            raise ValueError("Unexpected HDF5 clean-mask voxel count")
        for index, image_name in enumerate(tqdm(image_names, desc="Load betas")):
            responses[index] = np.asarray(
                archive[image_name]["betas"][beta_positions], dtype=np.float32
            )
    responses.flush()
    if not np.isfinite(responses).all():
        raise ValueError("Prepared response matrix contains non-finite values")
    del responses
    temporary.replace(responses_path)

    np.savez_compressed(metadata_path, **metadata)
    atomic_save_npy(destination / "design_numbers.npy", design_numbers)
    atomic_save_npy(destination / "outer_train_indices.npy", train_indices)
    atomic_save_npy(destination / "heldout_indices.npy", heldout_indices)
    write_json(
        manifest_path,
        {
            "status": "complete",
            "protocol_id": PROTOCOL_ID,
            "dataset": "CNeuroMod-THINGS",
            "subject": SUBJECT,
            "sample_selection": "num_reps == 3 and blanks == 0",
            "sample_order": "ascending author imgDesignNumber",
            "samples": len(rows),
            "outer_train_samples": int(train_indices.size),
            "heldout_samples": int(heldout_indices.size),
            "outer_seed": OUTER_SEED,
            "outer_test_size": OUTER_TEST_SIZE,
            "prf_r2_threshold": prf_r2_threshold,
            "prf_r2_units": "fraction_0_to_1",
            "voxel_selection": "independent pRF R2 and V1-V3/hV4 masks",
            "reliable_visual_voxels": int(beta_positions.size),
            "hemisphere_voxels": {
                name: int(np.sum(metadata["hemisphere"] == code))
                for code, name in HEMISPHERE_NAMES.items()
            },
            "roi_voxels": {
                name: int(np.sum(metadata["visual_roi"] == label))
                for label, name in ROI_NAMES.items()
            },
            "response_source": "author GLMsingle imagewise session-zscored betas",
            "image_names": image_names,
            "image_relative_paths": [
                str(Path(row["path"]).relative_to(data_root)).replace("\\", "/")
                for row in rows
            ],
            "design_numbers_sha256": arrays_sha256(design_numbers),
            "outer_train_indices_sha256": arrays_sha256(train_indices),
            "heldout_indices_sha256": arrays_sha256(heldout_indices),
        },
    )
    print(
        f"Prepared {len(rows)} images x {beta_positions.size} reliable visual voxels"
    )


def load_prepared(
    data_root: Path, output_dir: Path
) -> tuple[dict, np.ndarray, dict[str, np.ndarray], list[Path]]:
    source = prepared_root(output_dir)
    manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    if manifest["protocol_id"] != PROTOCOL_ID:
        raise ValueError("Prepared data use the wrong protocol")
    responses = np.load(source / "responses.npy", mmap_mode="r")
    with np.load(source / "voxel_metadata.npz") as archive:
        metadata = {name: np.asarray(archive[name]) for name in archive.files}
    image_paths = [data_root / path for path in manifest["image_relative_paths"]]
    if not all(path.exists() for path in image_paths):
        raise FileNotFoundError("One or more prepared stimulus paths are missing")
    if responses.shape != (manifest["samples"], manifest["reliable_visual_voxels"]):
        raise ValueError("Prepared response shape differs from its manifest")
    return manifest, responses, metadata, image_paths


def image_loader(
    image_paths: list[Path], preprocess, batch_size: int, num_workers: int
) -> DataLoader:
    return DataLoader(
        ImagePathDataset(image_paths, preprocess),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )


def load_clip_model(device: torch.device):
    """Load a verified local CLIP cache without the package's full-file read."""
    cached_model = Path.home() / ".cache" / "clip" / "ViT-B-32.pt"
    source = str(cached_model) if cached_model.is_file() and cached_model.stat().st_size else MODEL_NAME
    return clip.load(source, device=device)


def extract_features(
    data_root: Path,
    output_dir: Path,
    batch_size: int,
    num_workers: int,
    pca_sample_tokens: int,
    force: bool,
) -> None:
    manifest, _, _, image_paths = load_prepared(data_root, output_dir)
    source = prepared_root(output_dir)
    outer_train = np.load(source / "outer_train_indices.npy")
    destination = feature_root(output_dir)
    feature_manifest_path = destination / "manifest.json"
    expected_shape = (len(image_paths), PATCH_COUNT, PCA_COMPONENTS)
    expected_files = [
        destination / f"all_{name}_patch_pca.npy" for name in LAYER_NAMES[:-1]
    ] + [destination / "all_final.npy"]
    if feature_manifest_path.exists() and all(path.exists() for path in expected_files) and not force:
        current = json.loads(feature_manifest_path.read_text(encoding="utf-8"))
        if current.get("protocol_id") == PROTOCOL_ID:
            print(f"Valid feature cache found at {destination}; skipping")
            return

    destination.mkdir(parents=True, exist_ok=True)
    pca_dir = destination / "pca"
    pca_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.RandomState(OUTER_SEED)
    sample_images = rng.choice(outer_train, size=pca_sample_tokens, replace=True)
    sample_patches = rng.randint(0, PATCH_COUNT, size=pca_sample_tokens)
    order = np.argsort(sample_images, kind="stable")
    sample_images = sample_images[order]
    sample_patches = sample_patches[order]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, preprocess = load_clip_model(device)
    model.eval()
    extractor = tx.Extractor(model.visual, list(MODULE_NAMES))
    samples = {name: [] for name in LAYER_NAMES[:-1]}
    cursor = 0
    with torch.inference_mode():
        for images in tqdm(
            image_loader(image_paths, preprocess, batch_size, num_workers),
            desc="CNeuroMod patch PCA sample",
            unit="batch",
        ):
            start, stop = cursor, cursor + images.shape[0]
            left = np.searchsorted(sample_images, start, side="left")
            right = np.searchsorted(sample_images, stop, side="left")
            if right > left:
                images = images.to(device, non_blocking=True).to(model.dtype)
                tokens, _ = patch_tokens(extractor, images)
                local_images = torch.as_tensor(
                    sample_images[left:right] - start, device=device, dtype=torch.long
                )
                local_patches = torch.as_tensor(
                    sample_patches[left:right], device=device, dtype=torch.long
                )
                for name, values in tokens.items():
                    samples[name].append(
                        values[local_images, local_patches].cpu().numpy()
                    )
            cursor = stop

    pcas = {}
    explained_variance = {}
    for name in LAYER_NAMES[:-1]:
        values = np.concatenate(samples[name], axis=0).astype(np.float32)
        if values.shape != (pca_sample_tokens, RAW_CHANNELS):
            raise ValueError(f"Unexpected PCA sample shape for {name}: {values.shape}")
        pca = PCA(
            n_components=PCA_COMPONENTS,
            whiten=True,
            svd_solver="randomized",
            random_state=OUTER_SEED,
        )
        pca.fit(values)
        pcas[name] = pca
        explained_variance[name] = float(pca.explained_variance_ratio_.sum())
        joblib.dump(pca, pca_dir / f"{name}.joblib")
        print(f"{name}: training-only PCA variance={explained_variance[name]:.4f}")
    del samples, values

    maps = {}
    temporary_paths = {}
    for name in LAYER_NAMES[:-1]:
        final_path = destination / f"all_{name}_patch_pca.npy"
        temporary = final_path.with_suffix(".tmp.npy")
        temporary_paths[name] = (temporary, final_path)
        maps[name] = np.lib.format.open_memmap(
            temporary, mode="w+", dtype=np.float16, shape=expected_shape
        )
    final_path = destination / "all_final.npy"
    final_temporary = final_path.with_suffix(".tmp.npy")
    final_map = np.lib.format.open_memmap(
        final_temporary,
        mode="w+",
        dtype=np.float32,
        shape=(len(image_paths), int(model.visual.output_dim)),
    )
    cursor = 0
    with torch.inference_mode():
        for images in tqdm(
            image_loader(image_paths, preprocess, batch_size, num_workers),
            desc="CNeuroMod patch PCA transform",
            unit="batch",
        ):
            images = images.to(device, non_blocking=True).to(model.dtype)
            tokens, final = patch_tokens(extractor, images)
            stop = cursor + images.shape[0]
            for name, values in tokens.items():
                flat = values.cpu().numpy().reshape(-1, values.shape[-1])
                reduced = pcas[name].transform(flat).reshape(
                    images.shape[0], PATCH_COUNT, PCA_COMPONENTS
                )
                maps[name][cursor:stop] = reduced.astype(np.float16)
            final_map[cursor:stop] = final.cpu().numpy().astype(np.float32)
            cursor = stop
    for values in maps.values():
        values.flush()
    final_map.flush()
    # Windows will not atomically rename an mmap while the loop variable holds it.
    del values, maps, final_map, model, extractor
    gc.collect()
    for name in LAYER_NAMES[:-1]:
        temporary, path = temporary_paths[name]
        temporary.replace(path)
    final_temporary.replace(final_path)
    write_json(
        feature_manifest_path,
        {
            "status": "complete",
            "protocol_id": PROTOCOL_ID,
            "subject": SUBJECT,
            "model": MODEL_NAME,
            "layers": list(LAYER_NAMES[:-1]),
            "representation": "7x7 patch tokens plus full final embedding",
            "samples": len(image_paths),
            "patch_grid": PATCH_GRID,
            "pca_components_per_layer": PCA_COMPONENTS,
            "pca_fit_rows": "outer training only",
            "pca_sample_tokens": pca_sample_tokens,
            "pca_seed": OUTER_SEED,
            "pca_sample_pairs_sha256": arrays_sha256(
                sample_images, sample_patches
            ),
            "explained_variance": explained_variance,
            "final_embedding_dimensions": int(final_path.stat().st_size > 0 and 512),
            "sample_manifest_sha256": hashlib.sha256(
                json.dumps(manifest["image_names"], ensure_ascii=True).encode("utf-8")
            ).hexdigest(),
        },
    )


def load_features(output_dir: Path) -> tuple[dict[str, np.ndarray], np.ndarray]:
    source = feature_root(output_dir)
    manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    if manifest["protocol_id"] != PROTOCOL_ID:
        raise ValueError("Feature cache uses the wrong protocol")
    patches = {
        name: np.load(source / f"all_{name}_patch_pca.npy", mmap_mode="r")
        for name in LAYER_NAMES[:-1]
    }
    final = np.asarray(np.load(source / "all_final.npy", mmap_mode="r"), dtype=np.float32)
    return patches, final


def patch_centers(stimulus_degrees: float = STIMULUS_DEGREES) -> np.ndarray:
    patch_width = stimulus_degrees / PATCH_GRID
    horizontal = np.linspace(
        -stimulus_degrees / 2 + patch_width / 2,
        stimulus_degrees / 2 - patch_width / 2,
        PATCH_GRID,
    )
    x, y = np.meshgrid(horizontal, horizontal[::-1])
    return np.column_stack([x.reshape(-1), y.reshape(-1)]).astype(np.float32)


def gaussian_weights(
    x: np.ndarray,
    y: np.ndarray,
    size: np.ndarray,
    stimulus_degrees: float = STIMULUS_DEGREES,
) -> np.ndarray:
    centers = patch_centers(stimulus_degrees)
    patch_width = stimulus_degrees / PATCH_GRID
    effective_sigma = np.sqrt(
        np.maximum(np.asarray(size, dtype=np.float32)[:, None], 1e-3) ** 2
        + patch_width**2 / 12
    )
    squared_distance = (
        (np.asarray(x, dtype=np.float32)[:, None] - centers[None, :, 0]) ** 2
        + (np.asarray(y, dtype=np.float32)[:, None] - centers[None, :, 1]) ** 2
    )
    logits = -squared_distance / (2 * effective_sigma**2)
    logits -= logits.max(axis=1, keepdims=True)
    weights = np.exp(logits)
    weights /= weights.sum(axis=1, keepdims=True)
    return weights.astype(np.float32)


def build_center_template_bank(
    metadata: dict[str, np.ndarray], hemisphere: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    voxel_indices = np.flatnonzero(metadata["hemisphere"] == hemisphere)
    fixed_size = float(np.median(metadata["size"][voxel_indices]))
    weights = gaussian_weights(
        metadata["x_degrees"][voxel_indices],
        metadata["y_degrees"][voxel_indices],
        np.full(voxel_indices.size, fixed_size, dtype=np.float32),
    )
    kmeans = KMeans(
        n_clusters=TEMPLATE_COUNT,
        random_state=CLUSTER_SEED,
        n_init=20,
        algorithm="lloyd",
    )
    assignments = kmeans.fit_predict(weights).astype(np.int16)
    template_weights = np.maximum(kmeans.cluster_centers_, 0).astype(np.float32)
    template_weights /= template_weights.sum(axis=1, keepdims=True)
    return voxel_indices, assignments, template_weights, fixed_size


def summarize_metrics(
    correlation: np.ndarray,
    r2: np.ndarray,
    voxel_indices: np.ndarray,
    metadata: dict[str, np.ndarray],
) -> dict:
    roi_summary = {}
    for label, name in ROI_NAMES.items():
        local = metadata["visual_roi"][voxel_indices] == label
        roi_summary[name] = {
            "voxels": int(local.sum()),
            "mean_correlation": float(np.nanmean(correlation[local])),
            "mean_r2": float(np.nanmean(r2[local])),
        }
    return {
        "voxels": int(voxel_indices.size),
        "mean_correlation": float(np.nanmean(correlation)),
        "mean_r2": float(np.nanmean(r2)),
        "roi_summary": roi_summary,
    }


def bilateral_summary(hemispheres: dict[str, dict]) -> dict[str, float]:
    total = sum(summary["voxels"] for summary in hemispheres.values())
    return {
        metric: float(
            sum(
                summary["voxels"] * summary[f"mean_{metric}"]
                for summary in hemispheres.values()
            )
            / total
        )
        for metric in ("correlation", "r2")
    }


def fit_global(
    data_root: Path,
    output_dir: Path,
    target_batch_size: int,
    alpha_batch_size: int,
    force: bool,
) -> None:
    destination = result_root(output_dir, "global_clip")
    summary_path = destination / "summary.json"
    if summary_path.exists() and not force:
        print(f"Completed Global CLIP result found at {summary_path}; skipping")
        return
    _, responses, metadata, _ = load_prepared(data_root, output_dir)
    _, final = load_features(output_dir)
    source = prepared_root(output_dir)
    outer_train = np.load(source / "outer_train_indices.npy")
    heldout = np.load(source / "heldout_indices.npy")
    destination.mkdir(parents=True, exist_ok=True)
    summaries = {}
    for hemisphere, name in HEMISPHERE_NAMES.items():
        voxel_indices = np.flatnonzero(metadata["hemisphere"] == hemisphere)
        result = fit_source_equivalent_ridge(
            final[outer_train],
            np.asarray(responses[np.ix_(outer_train, voxel_indices)]),
            final[heldout],
            np.asarray(responses[np.ix_(heldout, voxel_indices)]),
            inner_seed=INNER_SEED,
            target_batch_size=target_batch_size,
            alpha_batch_size=alpha_batch_size,
        )
        hemisphere_dir = destination / name
        hemisphere_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            hemisphere_dir / "metrics.npz",
            voxel_indices=voxel_indices,
            prediction=result.prediction,
            correlation=result.correlation.astype(np.float32),
            r2=result.r2.astype(np.float32),
            best_alphas=result.best_alphas,
        )
        summaries[name] = summarize_metrics(
            result.correlation, result.r2, voxel_indices, metadata
        )
    write_json(
        summary_path,
        {
            "status": "complete",
            "protocol_id": PROTOCOL_ID,
            "method": "global_full_512D_CLIP_source_equivalent_ridge",
            "model": MODEL_NAME,
            "outer_train_samples": int(outer_train.size),
            "heldout_samples": int(heldout.size),
            "hemispheres": summaries,
            "bilateral_voxel_weighted": bilateral_summary(summaries),
        },
    )


def fit_fixed(
    data_root: Path,
    output_dir: Path,
    image_batch_size: int,
    target_batch_size: int,
    alpha_batch_size: int,
    force: bool,
) -> None:
    destination = result_root(output_dir, "fixed_prf_center")
    summary_path = destination / "summary.json"
    if summary_path.exists() and not force:
        print(f"Completed Fixed pRF-center result found at {summary_path}; skipping")
        return
    _, responses, metadata, _ = load_prepared(data_root, output_dir)
    patches, final = load_features(output_dir)
    source = prepared_root(output_dir)
    outer_train = np.load(source / "outer_train_indices.npy")
    heldout = np.load(source / "heldout_indices.npy")
    destination.mkdir(parents=True, exist_ok=True)
    summaries = {}
    for hemisphere, name in HEMISPHERE_NAMES.items():
        voxel_indices, assignments, template_weights, fixed_size = (
            build_center_template_bank(metadata, hemisphere)
        )
        local_responses = np.asarray(responses[:, voxel_indices])
        correlation = np.full(voxel_indices.size, np.nan, dtype=np.float32)
        r2 = np.full_like(correlation, np.nan)
        best_alphas = np.full(voxel_indices.size, np.nan, dtype=np.float64)
        prediction = np.full(
            (heldout.size, voxel_indices.size), np.nan, dtype=np.float64
        )
        hemisphere_dir = destination / name
        hemisphere_dir.mkdir(parents=True, exist_ok=True)
        progress_path = hemisphere_dir / "progress.npz"
        completed = np.zeros(TEMPLATE_COUNT, dtype=bool)
        if progress_path.exists() and not force:
            with np.load(progress_path) as progress:
                correlation = np.asarray(progress["correlation"])
                r2 = np.asarray(progress["r2"])
                best_alphas = np.asarray(progress["best_alphas"])
                prediction = np.asarray(progress["prediction"])
                completed = np.asarray(progress["completed"])
        for template in range(TEMPLATE_COUNT):
            local = np.flatnonzero(assignments == template)
            if completed[template]:
                continue
            print(f"{name} fixed template {template + 1}/{TEMPLATE_COUNT}: {local.size}")
            features = pool_template_features(
                patches, final, template_weights[template], image_batch_size
            )
            result = fit_source_equivalent_ridge(
                features[outer_train],
                local_responses[np.ix_(outer_train, local)],
                features[heldout],
                local_responses[np.ix_(heldout, local)],
                inner_seed=INNER_SEED,
                target_batch_size=target_batch_size,
                alpha_batch_size=alpha_batch_size,
            )
            correlation[local] = result.correlation
            r2[local] = result.r2
            best_alphas[local] = result.best_alphas
            prediction[:, local] = result.prediction
            completed[template] = True
            save_npz_atomic(
                progress_path,
                correlation=correlation,
                r2=r2,
                best_alphas=best_alphas,
                prediction=prediction,
                completed=completed,
            )
            del features, result
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        np.savez_compressed(
            hemisphere_dir / "metrics.npz",
            voxel_indices=voxel_indices,
            prediction=prediction,
            correlation=correlation,
            r2=r2,
            best_alphas=best_alphas,
            measured_assignments=assignments,
            template_weights=template_weights,
        )
        summaries[name] = {
            **summarize_metrics(correlation, r2, voxel_indices, metadata),
            "fixed_size_degrees": fixed_size,
        }
    write_json(
        summary_path,
        {
            "status": "complete",
            "protocol_id": PROTOCOL_ID,
            "method": "fixed_pRF_center_local_global_CLIP",
            "model": MODEL_NAME,
            "stimulus_degrees": STIMULUS_DEGREES,
            "templates_per_hemisphere": TEMPLATE_COUNT,
            "patch_layers": list(LAYER_NAMES[:-1]),
            "pca_components_per_layer": PCA_COMPONENTS,
            "final_embedding_dimensions": 512,
            "total_features_per_template": 4 * PCA_COMPONENTS + 512,
            "hemispheres": summaries,
            "bilateral_voxel_weighted": bilateral_summary(summaries),
        },
    )


def fit_adaptive(
    data_root: Path,
    output_dir: Path,
    image_batch_size: int,
    target_batch_size: int,
    alpha_batch_size: int,
    force: bool,
    refit_only: bool = False,
) -> None:
    destination = result_root(output_dir, "prf_routeclip")
    summary_path = destination / "summary.json"
    if summary_path.exists() and not force and not refit_only:
        print(f"Completed pRF-RouteCLIP result found at {summary_path}; skipping")
        return
    fixed_root = result_root(output_dir, "fixed_prf_center")
    if not (fixed_root / "summary.json").exists():
        raise FileNotFoundError("Run Fixed pRF-center before pRF-RouteCLIP")
    _, responses, metadata, _ = load_prepared(data_root, output_dir)
    patches, final = load_features(output_dir)
    source = prepared_root(output_dir)
    outer_train = np.load(source / "outer_train_indices.npy")
    heldout = np.load(source / "heldout_indices.npy")
    inner_fit, inner_validation = adaptive_selection_split(outer_train)
    destination.mkdir(parents=True, exist_ok=True)
    summaries = {}
    for hemisphere, name in HEMISPHERE_NAMES.items():
        fixed_metrics_path = fixed_root / name / "metrics.npz"
        with np.load(fixed_metrics_path) as fixed:
            voxel_indices = np.asarray(fixed["voxel_indices"])
            measured_assignments = np.asarray(fixed["measured_assignments"])
            template_weights = np.asarray(fixed["template_weights"])
            fixed_correlation = np.asarray(fixed["correlation"])
            fixed_r2 = np.asarray(fixed["r2"])
        local_responses = np.asarray(responses[:, voxel_indices])
        hemisphere_dir = destination / name
        hemisphere_dir.mkdir(parents=True, exist_ok=True)
        selection_path = hemisphere_dir / "selection_progress.npz"
        candidate_mse = np.full(
            (TEMPLATE_COUNT, voxel_indices.size), np.nan, dtype=np.float32
        )
        candidate_correlation = np.full_like(candidate_mse, np.nan)
        selection_completed = np.zeros(TEMPLATE_COUNT, dtype=bool)
        if selection_path.exists() and (not force or refit_only):
            with np.load(selection_path) as progress:
                candidate_mse = np.asarray(progress["candidate_mse"])
                candidate_correlation = np.asarray(progress["candidate_correlation"])
                selection_completed = np.asarray(progress["completed"])
        for template in range(TEMPLATE_COUNT):
            if selection_completed[template]:
                continue
            print(f"{name} adaptive selection {template + 1}/{TEMPLATE_COUNT}")
            features = pool_template_features(
                patches, final, template_weights[template], image_batch_size
            )
            result = fit_source_equivalent_ridge(
                features[inner_fit],
                local_responses[inner_fit],
                features[inner_validation],
                local_responses[inner_validation],
                inner_seed=INNER_SEED,
                target_batch_size=target_batch_size,
                alpha_batch_size=alpha_batch_size,
            )
            residual = local_responses[inner_validation] - result.prediction
            candidate_mse[template] = np.mean(residual**2, axis=0, dtype=np.float64)
            candidate_correlation[template] = result.correlation
            selection_completed[template] = True
            save_npz_atomic(
                selection_path,
                candidate_mse=candidate_mse,
                candidate_correlation=candidate_correlation,
                completed=selection_completed,
            )
            del features, result, residual
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        learned_assignments = np.argmin(candidate_mse, axis=0).astype(np.int16)
        correlation = np.full(voxel_indices.size, np.nan, dtype=np.float32)
        r2 = np.full_like(correlation, np.nan)
        best_alphas = np.full(voxel_indices.size, np.nan, dtype=np.float64)
        prediction = np.full(
            (heldout.size, voxel_indices.size), np.nan, dtype=np.float64
        )
        refit_path = hemisphere_dir / "refit_progress.npz"
        refit_completed = np.zeros(TEMPLATE_COUNT, dtype=bool)
        if refit_path.exists() and not force and not refit_only:
            with np.load(refit_path) as progress:
                correlation = np.asarray(progress["correlation"])
                r2 = np.asarray(progress["r2"])
                best_alphas = np.asarray(progress["best_alphas"])
                prediction = np.asarray(progress["prediction"])
                refit_completed = np.asarray(progress["completed"])
        for template in range(TEMPLATE_COUNT):
            local = np.flatnonzero(learned_assignments == template)
            if refit_completed[template]:
                continue
            if local.size:
                print(
                    f"{name} adaptive refit {template + 1}/{TEMPLATE_COUNT}: "
                    f"{local.size}"
                )
                features = pool_template_features(
                    patches, final, template_weights[template], image_batch_size
                )
                result = fit_source_equivalent_ridge(
                    features[outer_train],
                    local_responses[np.ix_(outer_train, local)],
                    features[heldout],
                    local_responses[np.ix_(heldout, local)],
                    inner_seed=INNER_SEED,
                    target_batch_size=target_batch_size,
                    alpha_batch_size=alpha_batch_size,
                )
                correlation[local] = result.correlation
                r2[local] = result.r2
                best_alphas[local] = result.best_alphas
                prediction[:, local] = result.prediction
                del features, result
            refit_completed[template] = True
            save_npz_atomic(
                refit_path,
                correlation=correlation,
                r2=r2,
                best_alphas=best_alphas,
                prediction=prediction,
                completed=refit_completed,
            )
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        np.savez_compressed(
            hemisphere_dir / "metrics.npz",
            voxel_indices=voxel_indices,
            prediction=prediction,
            correlation=correlation,
            r2=r2,
            best_alphas=best_alphas,
            measured_assignments=measured_assignments,
            learned_assignments=learned_assignments,
            template_weights=template_weights,
            candidate_validation_mse=candidate_mse,
            candidate_validation_correlation=candidate_correlation,
        )
        summary = summarize_metrics(correlation, r2, voxel_indices, metadata)
        summary.update(
            {
                "fixed_mean_correlation": float(np.mean(fixed_correlation)),
                "fixed_mean_r2": float(np.mean(fixed_r2)),
                "adaptive_minus_fixed_correlation": float(
                    np.mean(correlation - fixed_correlation)
                ),
                "adaptive_minus_fixed_r2": float(np.mean(r2 - fixed_r2)),
                "measured_assignment_exact_agreement": float(
                    np.mean(learned_assignments == measured_assignments)
                ),
            }
        )
        summaries[name] = summary
    bilateral = bilateral_summary(summaries)
    total = sum(summary["voxels"] for summary in summaries.values())
    for metric in ("correlation", "r2"):
        fixed_value = sum(
            summary["voxels"] * summary[f"fixed_mean_{metric}"]
            for summary in summaries.values()
        ) / total
        bilateral[f"fixed_{metric}"] = float(fixed_value)
        bilateral[f"adaptive_minus_fixed_{metric}"] = float(
            bilateral[metric] - fixed_value
        )
    write_json(
        summary_path,
        {
            "status": "complete",
            "protocol_id": PROTOCOL_ID,
            "method": "pRF_informed_adaptive_local_global_CLIP",
            "model": MODEL_NAME,
            "candidate_bank": "same K=16 center-only pRF bank as Fixed",
            "adaptive_selection": {
                "fit_samples": int(inner_fit.size),
                "validation_samples": int(inner_validation.size),
                "source": "outer-training rows only",
                "criterion": "per-voxel validation MSE",
            },
            "hemispheres": summaries,
            "bilateral_voxel_weighted": bilateral,
        },
    )


def smoke_test(data_root: Path, output_dir: Path, images: int) -> None:
    manifest, responses, metadata, image_paths = load_prepared(data_root, output_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, preprocess = load_clip_model(device)
    extractor = tx.Extractor(model.visual, list(MODULE_NAMES))
    loader = image_loader(image_paths[:images], preprocess, images, 0)
    with torch.inference_mode():
        batch = next(iter(loader)).to(device).to(model.dtype)
        tokens, final = patch_tokens(extractor, batch)
    shapes = {name: tuple(values.shape) for name, values in tokens.items()}
    if any(shape != (images, PATCH_COUNT, RAW_CHANNELS) for shape in shapes.values()):
        raise ValueError(f"Unexpected patch-token shapes: {shapes}")
    if tuple(final.shape) != (images, 512):
        raise ValueError(f"Unexpected final CLIP shape: {tuple(final.shape)}")
    if responses.shape[0] != manifest["samples"]:
        raise ValueError("Smoke-test response count mismatch")
    print(
        json.dumps(
            {
                "status": "ok",
                "images": images,
                "response_shape": list(responses.shape),
                "reliable_voxels": int(metadata["beta_positions"].size),
                "patch_shapes": {key: list(value) for key, value in shapes.items()},
                "final_shape": list(final.shape),
            },
            indent=2,
        )
    )


def build_parser() -> argparse.ArgumentParser:
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=("prepare", "smoke", "extract", "global", "fixed", "adaptive", "run"),
    )
    parser.add_argument(
        "--data-root", type=Path, default=root / "cneuromod-things-1.0.1"
    )
    parser.add_argument(
        "--output-dir", type=Path, default=root / "clip2brain_results"
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--image-batch-size", type=int, default=1000)
    parser.add_argument("--target-batch-size", type=int, default=64)
    parser.add_argument("--alpha-batch-size", type=int, default=1)
    parser.add_argument("--pca-sample-tokens", type=int, default=PCA_SAMPLE_TOKENS)
    parser.add_argument("--prf-r2-threshold", type=float, default=PRF_R2_THRESHOLD)
    parser.add_argument("--smoke-images", type=int, default=4)
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--refit-only",
        action="store_true",
        help="Reuse adaptive selection checkpoints and rerun only final refits.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    data_root = args.data_root.resolve()
    output_dir = args.output_dir.resolve()
    if args.command in ("prepare", "run"):
        prepare_dataset(data_root, output_dir, args.prf_r2_threshold, args.force)
    if args.command == "smoke":
        smoke_test(data_root, output_dir, args.smoke_images)
    if args.command in ("extract", "run"):
        extract_features(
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
        fit_global(**fit_kwargs)
    if args.command in ("fixed", "run"):
        fit_fixed(image_batch_size=args.image_batch_size, **fit_kwargs)
    if args.command in ("adaptive", "run"):
        fit_adaptive(
            image_batch_size=args.image_batch_size,
            refit_only=args.refit_only,
            **fit_kwargs,
        )


if __name__ == "__main__":
    main()
