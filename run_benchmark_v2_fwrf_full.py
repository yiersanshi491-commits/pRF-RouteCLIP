"""Run the source-faithful canonical Deepnet-fwRF benchmark-v2 experiment.

The default invocation retains all 4,424 CaffeNet features, all 2,250
published pooling-field candidates, all reliable V1-hV4 vertices, 20 epochs
of plain SGD, and the frozen benchmark-v2 held-out images. Intermediate state
is disk-backed and resumable because the explicit model-space tensor is too
large for workstation memory.
"""

from __future__ import annotations

import argparse
import gc
import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from benchmark_v2 import OUTER_SEED, outer_split, source_order, vertex_metrics
from bvlc_caffenet import (
    FEATURE_NAMES,
    extract_activation_batch,
    load_network,
    validate_model_file,
)
from fwrf_canonical import (
    ALGORITHMIC_VIEW_DEGREES,
    CANDIDATE_COUNT,
    EPOCHS,
    FEATURE_COUNT,
    LEARNING_RATE,
    SAMPLE_BATCH_SIZE,
    canonical_grid,
    official_gaussian_banks,
    pool_feature_maps_streaming,
    source_sgd_candidate_batch_batched,
    streaming_fit_statistics,
    variance_selected_fc_indices,
)
from reproduce_algonauts import (
    atomic_save_npy,
    image_key,
    load_fmri,
    subject_paths,
    write_json,
)
from reproduce_clip2brain_source import reliable_visual_mask
from runtime_metrics import RuntimeRecorder, write_resource_report


PROTOCOL_ID = "benchmark_v2_canonical_deepnet_fwrf_ordered_15pct"
INNER_SEED = 42
INNER_VALIDATION_FRACTION = 0.20
ACTIVATION_SHAPES = {
    "conv1": (96, 55, 55),
    "conv2": (256, 27, 27),
    "conv3": (384, 13, 13),
    "conv4": (384, 13, 13),
    "conv5": (256, 13, 13),
    "fc6": (4096,),
    "fc7": (4096,),
    "fc8": (1000,),
}
ROI_NAMES = {
    1: "V1v",
    2: "V1d",
    3: "V2v",
    4: "V2d",
    5: "V3v",
    6: "V3d",
    7: "hV4",
}


def read_json(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def activation_paths(cache_dir: Path) -> list[Path]:
    return [cache_dir / f"{name}.npy" for name in FEATURE_NAMES]


def open_activation_maps(cache_dir: Path, mode: str = "r") -> list[np.ndarray]:
    return [np.load(path, mmap_mode=mode) for path in activation_paths(cache_dir)]


def load_ordered_paths(
    workspace: Path, subject: int
) -> tuple[list[Path], np.ndarray, np.ndarray]:
    paths = subject_paths(workspace, subject)
    images = list(paths["train_images"]) + list(paths["test_images"])
    nsd_ids = np.asarray([image_key(path)[1] for path in images], dtype=np.int32)
    order = source_order(nsd_ids)
    return [images[index] for index in order], nsd_ids[order], order


def source_inner_split(
    outer_training: np.ndarray, seed: int = INNER_SEED
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reproduce the source shuffle followed by a final 20% holdout."""
    order = np.arange(outer_training.size, dtype=np.int64)
    np.random.RandomState(seed).shuffle(order)
    shuffled = np.asarray(outer_training, dtype=np.int64)[order]
    holdout_size = int(round(shuffled.size * INNER_VALIDATION_FRACTION))
    return shuffled[:-holdout_size], shuffled[-holdout_size:], order


def prepare_activation_cache(
    workspace: Path,
    cache_dir: Path,
    subject: int,
    ordered_paths: list[Path],
    ordered_nsd_ids: np.ndarray,
    outer_training: np.ndarray,
    *,
    caffe_runtime_dir: Path,
    image_batch_size: int,
) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    runtime = RuntimeRecorder(
        cache_dir / "runtime_metrics.json",
        protocol_id=PROTOCOL_ID,
        subject=subject,
        model="bvlc_reference_caffenet_activation_cache",
    )
    manifest_path = cache_dir / "manifest.json"
    weights_path = caffe_runtime_dir / "bvlc_reference_caffenet.caffemodel"
    model_identity = validate_model_file(weights_path)
    expected = {
        "protocol_id": PROTOCOL_ID,
        "subject": subject,
        "samples": len(ordered_paths),
        "ordered_nsd_ids": ordered_nsd_ids.tolist(),
        "model_identity": model_identity,
        "activation_shapes": {
            name: [len(ordered_paths), *ACTIVATION_SHAPES[name]]
            for name in FEATURE_NAMES
        },
        "dtype": "float32",
    }
    manifest = read_json(manifest_path) if manifest_path.exists() else {}
    for key, value in expected.items():
        if key in manifest and manifest[key] != value:
            raise ValueError(f"Activation cache manifest mismatch for {key}")

    completed = int(manifest.get("completed_samples", 0))
    if completed == 0:
        required = sum(
            int(np.prod((len(ordered_paths), *shape))) * 4
            for shape in ACTIVATION_SHAPES.values()
        )
        free = shutil.disk_usage(cache_dir).free
        reserve = 12 * 1024**3
        if free < required + reserve:
            raise OSError(
                f"Need {required / 1024**3:.1f} GiB activation cache plus "
                f"12 GiB reserve, only {free / 1024**3:.1f} GiB free"
            )
        for name, path in zip(FEATURE_NAMES, activation_paths(cache_dir)):
            np.lib.format.open_memmap(
                path,
                mode="w+",
                dtype=np.float32,
                shape=(len(ordered_paths), *ACTIVATION_SHAPES[name]),
            ).flush()
        manifest = {
            **expected,
            "status": "extracting",
            "completed_samples": 0,
            "image_preprocessing": (
                "resize shortest side to 256, center crop 227, BGR, "
                "subtract BVLC Caffe channel means"
            ),
        }
        write_json(manifest_path, manifest)

    if completed < len(ordered_paths):
        network = load_network(
            caffe_runtime_dir / "deploy.prototxt", weights_path
        )
        maps = open_activation_maps(cache_dir, mode="r+")
        for start in range(completed, len(ordered_paths), image_batch_size):
            stop = min(start + image_batch_size, len(ordered_paths))
            batch_started = time.perf_counter()
            with runtime.stage("feature_extraction"):
                outputs = extract_activation_batch(network, ordered_paths[start:stop])
                for name, destination, values in zip(FEATURE_NAMES, maps, outputs):
                    expected_shape = (stop - start, *ACTIVATION_SHAPES[name])
                    if values.shape != expected_shape:
                        raise ValueError(
                            f"Unexpected {name} batch shape {values.shape}, "
                            f"expected {expected_shape}"
                        )
                    destination[start:stop] = values
                    destination.flush()
            elapsed = time.perf_counter() - batch_started
            manifest["completed_samples"] = stop
            manifest["status"] = "extracting" if stop < len(ordered_paths) else "complete"
            manifest["last_batch_seconds"] = elapsed
            write_json(manifest_path, manifest)
            if stop % max(image_batch_size * 10, 100) == 0 or stop == len(ordered_paths):
                print(f"activations {stop}/{len(ordered_paths)}")

    fc_path = cache_dir / "fc_indices.npz"
    if not fc_path.exists():
        maps = open_activation_maps(cache_dir)
        with runtime.stage("fc_selection"):
            selected = variance_selected_fc_indices(maps, outer_training)
            np.savez_compressed(fc_path, **selected)
        manifest = read_json(manifest_path)
        manifest["fc_selection"] = (
            "source np.var/argsort on all frozen outer-training images"
        )
        manifest["fc_indices_file"] = fc_path.name
        write_json(manifest_path, manifest)
    runtime.mark_status("complete")


def load_or_build_canonical_banks(
    workspace: Path,
    output_dir: Path,
    runtime: RuntimeRecorder,
) -> dict[int, np.ndarray]:
    """Persist the official 2,250-field bank so resumes do not rebuild it."""
    path = output_dir / "canonical_candidate_banks.npz"
    if path.exists():
        with np.load(path) as archive:
            banks = {size: np.asarray(archive[f"bank_{size}"]) for size in (13, 27, 55)}
    else:
        with runtime.stage("candidate_build"):
            grid = canonical_grid(ALGORITHMIC_VIEW_DEGREES)
            banks = official_gaussian_banks(
                grid,
                (55, 27, 13),
                ALGORITHMIC_VIEW_DEGREES,
                workspace / "_external" / "fwrf",
            )
            np.savez_compressed(
                path,
                bank_13=banks[13],
                bank_27=banks[27],
                bank_55=banks[55],
            )
    for size, values in banks.items():
        if values.shape != (CANDIDATE_COUNT, size, size):
            raise ValueError(f"Canonical bank {size} has shape {values.shape}")
        if not np.all(np.isfinite(values)):
            raise ValueError(f"Canonical bank {size} contains non-finite values")
    return banks


def load_responses(
    workspace: Path,
    subject: int,
    source_order_indices: np.ndarray,
    max_vertices: int | None,
) -> tuple[np.ndarray, list[dict[str, object]], dict[str, dict[str, np.ndarray]]]:
    responses: list[np.ndarray] = []
    metadata: list[dict[str, object]] = []
    hemisphere_data: dict[str, dict[str, np.ndarray]] = {}
    for hemisphere in ("lh", "rh"):
        prf_path = (
            workspace
            / "nsd_prf"
            / f"subj{subject:02d}"
            / "processed"
            / f"{hemisphere}_prf_challenge.npz"
        )
        reliable, visual_roi = reliable_visual_mask(prf_path, 10.0)
        vertices = np.flatnonzero(reliable)
        if max_vertices is not None:
            per_hemisphere = max(1, max_vertices // 2)
            vertices = vertices[:per_hemisphere]
        train, test, noise_ceiling = load_fmri(workspace, subject, hemisphere)
        combined = np.concatenate([train[:, vertices], test[:, vertices]], axis=0)
        responses.append(np.asarray(combined[source_order_indices], dtype=np.float32))
        metadata.extend(
            {
                "hemisphere": hemisphere,
                "vertex": int(vertex),
                "roi_label": int(visual_roi[vertex]),
            }
            for vertex in vertices
        )
        hemisphere_data[hemisphere] = {
            "reliable": reliable,
            "visual_roi": visual_roi,
            "vertices": vertices,
            "noise_ceiling": np.asarray(noise_ceiling, dtype=np.float32),
        }
    return np.concatenate(responses, axis=1), metadata, hemisphere_data


def open_state_array(
    path: Path,
    shape: tuple[int, ...],
    dtype,
    fill_value,
) -> np.memmap:
    if not path.exists():
        array = np.lib.format.open_memmap(path, mode="w+", dtype=dtype, shape=shape)
        array[...] = fill_value
        array.flush()
    array = np.load(path, mmap_mode="r+")
    if array.shape != shape or array.dtype != np.dtype(dtype):
        raise ValueError(f"State array mismatch: {path}")
    return array


def open_training_state(state_dir: Path, vertices: int) -> dict[str, np.memmap]:
    state_dir.mkdir(parents=True, exist_ok=True)
    return {
        "best_mse": open_state_array(
            state_dir / "best_validation_mse.npy", (vertices,), np.float32, np.inf
        ),
        "best_candidate": open_state_array(
            state_dir / "best_candidate.npy", (vertices,), np.int32, -1
        ),
        "best_epoch": open_state_array(
            state_dir / "best_epoch.npy", (vertices,), np.int16, -1
        ),
        "best_weights": open_state_array(
            state_dir / "best_weights.npy",
            (FEATURE_COUNT, vertices),
            np.float32,
            0.0,
        ),
        "best_bias": open_state_array(
            state_dir / "best_bias.npy", (vertices,), np.float32, 0.0
        ),
        "best_mean": open_state_array(
            state_dir / "best_model_space_mean.npy",
            (FEATURE_COUNT, vertices),
            np.float32,
            0.0,
        ),
        "best_std": open_state_array(
            state_dir / "best_model_space_std.npy",
            (FEATURE_COUNT, vertices),
            np.float32,
            1.0,
        ),
    }


def flush_state(state: dict[str, np.memmap]) -> None:
    for array in state.values():
        array.flush()


def close_memmap(array: np.ndarray) -> None:
    """Flush and explicitly close a NumPy memmap for Windows cleanup."""
    if isinstance(array, np.memmap):
        array.flush()
        mapping = getattr(array, "_mmap", None)
        if mapping is not None:
            mapping.close()


def standardized_rows(
    model_space: np.ndarray,
    rows: np.ndarray,
    candidate_slice: slice,
    mean: np.ndarray,
    std: np.ndarray,
) -> np.ndarray:
    values = np.asarray(model_space[rows, :, candidate_slice], dtype=np.float32)
    values -= mean[:, candidate_slice][None, :, :]
    values /= std[:, candidate_slice][None, :, :]
    np.nan_to_num(values, copy=False)
    return values


def train_candidates(
    workspace: Path,
    cache_dir: Path,
    output_dir: Path,
    responses: np.ndarray,
    outer_training: np.ndarray,
    fit_rows: np.ndarray,
    validation_rows: np.ndarray,
    *,
    max_candidates: int,
    pool_candidate_batch: int,
    fit_candidate_batch: int,
    pool_sample_batch: int,
    statistics_sample_batch: int,
    device: torch.device,
    spatial_banks: dict[int, np.ndarray] | None = None,
    protocol_id: str = PROTOCOL_ID,
    runtime_path: Path | None = None,
    runtime_identity: dict[str, object] | None = None,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "run_manifest.json"
    manifest = read_json(manifest_path) if manifest_path.exists() else {
        "protocol_id": protocol_id,
        "status": "training",
        "next_pool_start": 0,
        "active_pool_start": None,
        "next_fit_local_start": 0,
        "max_candidates": max_candidates,
        "vertices": responses.shape[1],
    }
    if manifest["max_candidates"] != max_candidates:
        raise ValueError("Cannot resume with a different candidate count")
    if manifest["vertices"] != responses.shape[1]:
        raise ValueError("Cannot resume with a different vertex count")
    if manifest["protocol_id"] != protocol_id:
        raise ValueError("Cannot resume with a different protocol")
    runtime = RuntimeRecorder(
        runtime_path or output_dir / "runtime_metrics.json",
        protocol_id=protocol_id,
        **(runtime_identity or {}),
    )

    maps = open_activation_maps(cache_dir)
    with np.load(cache_dir / "fc_indices.npz") as archive:
        fc_indices = {name: np.asarray(archive[name]) for name in ("fc6", "fc7", "fc8")}
    if spatial_banks is None:
        grid = canonical_grid(ALGORITHMIC_VIEW_DEGREES)
        gaussian_banks = official_gaussian_banks(
            grid,
            (55, 27, 13),
            ALGORITHMIC_VIEW_DEGREES,
            workspace / "_external" / "fwrf",
        )
    else:
        gaussian_banks = spatial_banks
    state = open_training_state(output_dir / "state", responses.shape[1])
    temp_space_path = output_dir / "active_model_space.npy"
    temp_stats_path = output_dir / "active_model_space_stats.npz"
    y_fit = torch.as_tensor(responses[fit_rows], dtype=torch.float32, device=device)
    y_validation = torch.as_tensor(
        responses[validation_rows], dtype=torch.float32, device=device
    )

    pool_start = int(manifest["next_pool_start"])
    while pool_start < max_candidates:
        pool_stop = min(pool_start + pool_candidate_batch, max_candidates)
        active_start = manifest.get("active_pool_start")
        if (
            active_start != pool_start
            or not temp_space_path.exists()
            or not temp_stats_path.exists()
        ):
            candidate_count = pool_stop - pool_start
            model_space = np.lib.format.open_memmap(
                temp_space_path,
                mode="w+",
                dtype=np.float32,
                shape=(responses.shape[0], FEATURE_COUNT, candidate_count),
            )
            pool_started = time.perf_counter()
            with runtime.stage("candidate_pooling", device=device):
                pool_feature_maps_streaming(
                    maps,
                    gaussian_banks,
                    slice(pool_start, pool_stop),
                    fc_indices,
                    model_space,
                    sample_batch_size=pool_sample_batch,
                    device=device,
                )
                model_space.flush()
                mean, std = streaming_fit_statistics(
                    model_space,
                    outer_training,
                    sample_batch_size=statistics_sample_batch,
                )
                np.savez(temp_stats_path, mean=mean, std=std)
            manifest["active_pool_start"] = pool_start
            manifest["active_pool_stop"] = pool_stop
            manifest["next_fit_local_start"] = 0
            manifest["last_pool_seconds"] = time.perf_counter() - pool_started
            write_json(manifest_path, manifest)
        else:
            model_space = np.load(temp_space_path, mmap_mode="r")
            if model_space.shape[2] != pool_stop - pool_start:
                raise ValueError("Active model-space candidate count mismatch")
            with np.load(temp_stats_path) as archive:
                mean = np.asarray(archive["mean"])
                std = np.asarray(archive["std"])

        local_start = int(manifest.get("next_fit_local_start", 0))
        while local_start < pool_stop - pool_start:
            local_stop = min(local_start + fit_candidate_batch, pool_stop - pool_start)
            fit_started = time.perf_counter()
            candidate_slice = slice(local_start, local_stop)
            with runtime.stage("candidate_fit", device=device):
                x_fit = standardized_rows(
                    model_space, fit_rows, candidate_slice, mean, std
                )
                x_validation = standardized_rows(
                    model_space, validation_rows, candidate_slice, mean, std
                )
                result = source_sgd_candidate_batch_batched(
                    x_fit,
                    y_fit,
                    x_validation,
                    y_validation,
                    candidate_offset=pool_start + local_start,
                    device=device,
                )
                improved = result.best_mse < state["best_mse"]
                if np.any(improved):
                    vertices = np.flatnonzero(improved)
                    pool_local_candidates = result.best_candidate[vertices] - pool_start
                    state["best_mse"][vertices] = result.best_mse[vertices]
                    state["best_candidate"][vertices] = result.best_candidate[vertices]
                    state["best_epoch"][vertices] = result.best_epoch[vertices]
                    state["best_weights"][:, vertices] = result.best_weights[:, vertices]
                    state["best_bias"][vertices] = result.best_bias[vertices]
                    state["best_mean"][:, vertices] = mean[:, pool_local_candidates]
                    state["best_std"][:, vertices] = std[:, pool_local_candidates]
                flush_state(state)
            local_start = local_stop
            manifest["next_fit_local_start"] = local_start
            manifest["last_fit_seconds"] = time.perf_counter() - fit_started
            manifest["best_validation_mse_mean"] = float(
                np.mean(state["best_mse"])
            )
            write_json(manifest_path, manifest)
            print(
                f"candidates {pool_start + candidate_slice.start:04d}:"
                f"{pool_start + candidate_slice.stop:04d}, "
                f"best MSE={manifest['best_validation_mse_mean']:.7f}"
            )
            del x_fit, x_validation, result
            torch.cuda.empty_cache()

        pool_start = pool_stop
        manifest["next_pool_start"] = pool_start
        manifest["active_pool_start"] = None
        manifest["active_pool_stop"] = None
        manifest["next_fit_local_start"] = 0
        write_json(manifest_path, manifest)
        # Windows keeps the memmap file open while the Python reference is
        # alive, so release it before removing the candidate-block scratch
        # file.  The state arrays remain open for resumable progress.
        close_memmap(model_space)
        del model_space
        gc.collect()
        temp_space_path.unlink(missing_ok=True)
        temp_stats_path.unlink(missing_ok=True)

    manifest["status"] = "training_complete"
    manifest["completed_candidates"] = max_candidates
    write_json(manifest_path, manifest)


def predict_heldout(
    workspace: Path,
    cache_dir: Path,
    output_dir: Path,
    heldout_rows: np.ndarray,
    *,
    max_candidates: int,
    pool_candidate_batch: int,
    pool_sample_batch: int,
    device: torch.device,
    spatial_banks: dict[int, np.ndarray] | None = None,
    protocol_id: str = PROTOCOL_ID,
    runtime_path: Path | None = None,
    runtime_identity: dict[str, object] | None = None,
) -> np.ndarray:
    manifest_path = output_dir / "run_manifest.json"
    manifest = read_json(manifest_path)
    if manifest["protocol_id"] != protocol_id:
        raise ValueError("Prediction protocol differs from training protocol")
    if manifest["status"] not in ("training_complete", "predicting", "complete"):
        raise ValueError("Training must complete before held-out prediction")
    runtime = RuntimeRecorder(
        runtime_path or output_dir / "runtime_metrics.json",
        protocol_id=protocol_id,
        **(runtime_identity or {}),
    )
    state = open_training_state(output_dir / "state", int(manifest["vertices"]))
    if np.any(state["best_candidate"] < 0):
        raise ValueError("Some vertices have no selected candidate")
    prediction_path = output_dir / "heldout_predictions.npy"
    prediction = open_state_array(
        prediction_path,
        (heldout_rows.size, int(manifest["vertices"])),
        np.float32,
        np.nan,
    )
    if manifest["status"] == "complete" and np.all(np.isfinite(prediction)):
        return prediction

    maps = open_activation_maps(cache_dir)
    with np.load(cache_dir / "fc_indices.npz") as archive:
        fc_indices = {name: np.asarray(archive[name]) for name in ("fc6", "fc7", "fc8")}
    if spatial_banks is None:
        grid = canonical_grid(ALGORITHMIC_VIEW_DEGREES)
        gaussian_banks = official_gaussian_banks(
            grid,
            (55, 27, 13),
            ALGORITHMIC_VIEW_DEGREES,
            workspace / "_external" / "fwrf",
        )
    else:
        gaussian_banks = spatial_banks
    next_start = int(manifest.get("prediction_next_pool_start", 0))
    manifest["status"] = "predicting"
    write_json(manifest_path, manifest)
    temp_path = output_dir / "active_heldout_model_space.npy"
    for pool_start in range(next_start, max_candidates, pool_candidate_batch):
        pool_stop = min(pool_start + pool_candidate_batch, max_candidates)
        with runtime.stage("heldout_prediction", device=device):
            vertices_in_pool = np.flatnonzero(
                (state["best_candidate"] >= pool_start)
                & (state["best_candidate"] < pool_stop)
            )
            if vertices_in_pool.size:
                model_space = np.lib.format.open_memmap(
                    temp_path,
                    mode="w+",
                    dtype=np.float32,
                    shape=(heldout_rows.size, FEATURE_COUNT, pool_stop - pool_start),
                )
                pool_feature_maps_streaming(
                    maps,
                    gaussian_banks,
                    slice(pool_start, pool_stop),
                    fc_indices,
                    model_space,
                    sample_indices=heldout_rows,
                    sample_batch_size=pool_sample_batch,
                    device=device,
                )
                for candidate in np.unique(state["best_candidate"][vertices_in_pool]):
                    vertices = np.flatnonzero(state["best_candidate"] == candidate)
                    local_candidate = int(candidate) - pool_start
                    # Copy the candidate slice so it does not retain a Windows
                    # file mapping after the block-level memmap is closed.
                    raw = np.array(
                        model_space[:, :, local_candidate], dtype=np.float32, copy=True
                    )
                    reference = int(vertices[0])
                    standardized = (
                        raw - state["best_mean"][:, reference][None, :]
                    ) / state["best_std"][:, reference][None, :]
                    prediction[:, vertices] = (
                        standardized @ state["best_weights"][:, vertices]
                        + state["best_bias"][vertices]
                    )
                prediction.flush()
                del raw, standardized
                close_memmap(model_space)
                del model_space
        manifest["prediction_next_pool_start"] = pool_stop
        write_json(manifest_path, manifest)
        gc.collect()
        temp_path.unlink(missing_ok=True)
        print(f"held-out prediction candidates {pool_start:04d}:{pool_stop:04d}")

    # Also remove a stale scratch file when resuming after prediction values
    # were committed but cleanup was interrupted.
    gc.collect()
    temp_path.unlink(missing_ok=True)
    if not np.all(np.isfinite(prediction)):
        raise ValueError("Held-out prediction contains non-finite values")
    manifest["status"] = "prediction_complete"
    write_json(manifest_path, manifest)
    return prediction


def save_final_results(
    output_dir: Path,
    subject: int,
    responses: np.ndarray,
    prediction: np.ndarray,
    heldout_rows: np.ndarray,
    ordered_nsd_ids: np.ndarray,
    source_order_indices: np.ndarray,
    outer_training: np.ndarray,
    fit_rows: np.ndarray,
    validation_rows: np.ndarray,
    vertex_metadata: list[dict[str, object]],
    hemisphere_data: dict[str, dict[str, np.ndarray]],
    *,
    max_candidates: int,
    max_vertices: int | None,
) -> None:
    state = open_training_state(output_dir / "state", responses.shape[1])
    correlation, r2 = vertex_metrics(responses[heldout_rows], prediction)
    atomic_save_npy(output_dir / "source_order_indices.npy", source_order_indices)
    atomic_save_npy(output_dir / "outer_training_indices.npy", outer_training)
    atomic_save_npy(output_dir / "inner_fit_indices.npy", fit_rows)
    atomic_save_npy(output_dir / "inner_validation_indices.npy", validation_rows)
    atomic_save_npy(output_dir / "heldout_indices.npy", heldout_rows)
    atomic_save_npy(output_dir / "heldout_nsd_ids.npy", ordered_nsd_ids[heldout_rows])

    summaries: dict[str, object] = {}
    offset = 0
    for hemisphere in ("lh", "rh"):
        data = hemisphere_data[hemisphere]
        vertices = data["vertices"]
        count = vertices.size
        local = slice(offset, offset + count)
        full_correlation = np.full(data["reliable"].size, np.nan, dtype=np.float32)
        full_r2 = np.full(data["reliable"].size, np.nan, dtype=np.float32)
        full_candidate = np.full(data["reliable"].size, -1, dtype=np.int32)
        full_epoch = np.full(data["reliable"].size, -1, dtype=np.int16)
        full_mse = np.full(data["reliable"].size, np.nan, dtype=np.float32)
        full_correlation[vertices] = correlation[local]
        full_r2[vertices] = r2[local]
        full_candidate[vertices] = state["best_candidate"][local]
        full_epoch[vertices] = state["best_epoch"][local]
        full_mse[vertices] = state["best_mse"][local]
        destination = output_dir / hemisphere
        destination.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            destination / "metrics.npz",
            correlation=full_correlation,
            r2=full_r2,
            reliable_mask=data["reliable"],
            visual_roi=data["visual_roi"],
            noise_ceiling=data["noise_ceiling"],
            best_candidate=full_candidate,
            best_epoch=full_epoch,
            best_validation_mse=full_mse,
        )
        roi_summary = {}
        for label, name in ROI_NAMES.items():
            roi_mask = data["visual_roi"][vertices] == label
            roi_vertices = int(np.sum(roi_mask))
            roi_summary[name] = {
                "vertices": roi_vertices,
                "mean_correlation": (
                    float(np.mean(correlation[local][roi_mask]))
                    if roi_vertices
                    else None
                ),
                "mean_r2": (
                    float(np.mean(r2[local][roi_mask])) if roi_vertices else None
                ),
            }
        summaries[hemisphere] = {
            "reliable_visual_vertices": int(count),
            "mean_correlation_reliable_visual": float(np.mean(correlation[local])),
            "mean_r2_reliable_visual": float(np.mean(r2[local])),
            "roi_summary": roi_summary,
        }
        offset += count

    formal = max_candidates == CANDIDATE_COUNT and max_vertices is None
    summary = {
        "status": "complete" if formal else "diagnostic_reduced_not_for_main_table",
        "protocol_id": PROTOCOL_ID,
        "subject": subject,
        "model": "canonical_deepnet_fwrf",
        "external_repository_commit": "e144d4e0bcbc3dd10c0efa9381b94106f97106b6",
        "feature_count": FEATURE_COUNT,
        "candidate_count": max_candidates,
        "published_candidate_count": CANDIDATE_COUNT,
        "epochs": EPOCHS,
        "sample_batch_size": SAMPLE_BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "inner_validation_fraction": INNER_VALIDATION_FRACTION,
        "outer_seed": OUTER_SEED,
        "inner_seed": INNER_SEED,
        "heldout_samples": int(heldout_rows.size),
        "hemispheres": summaries,
        "overall_mean_correlation": float(np.mean(correlation)),
        "overall_mean_r2": float(np.mean(r2)),
        "vertex_metadata": vertex_metadata,
    }
    write_json(output_dir / "summary.json", summary)
    manifest = read_json(output_dir / "run_manifest.json")
    manifest["status"] = "complete"
    manifest["formal_full_scale"] = formal
    write_json(output_dir / "run_manifest.json", manifest)
    print(json.dumps(summary, indent=2))


def run(args: argparse.Namespace) -> None:
    workspace = args.workspace.resolve()
    subject_name = f"subj{args.subject:02d}"
    cache_dir = (
        args.activation_cache_dir
        or workspace / "clip2brain_results" / "features" / "canonical_deepnet_fwrf" / subject_name
    ).resolve()
    output_dir = (
        args.output_dir
        or workspace / "clip2brain_results" / "encoding" / "benchmark_v2_canonical_deepnet_fwrf" / subject_name
    ).resolve()
    ordered_paths, ordered_nsd_ids, source_order_indices = load_ordered_paths(
        workspace, args.subject
    )
    outer_training, heldout_rows = outer_split(
        len(ordered_paths), seed=OUTER_SEED
    )
    fit_rows, validation_rows, inner_order = source_inner_split(outer_training)
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, values in (
        ("ordered_nsd_ids.npy", ordered_nsd_ids),
        ("outer_training_indices.npy", outer_training),
        ("heldout_indices.npy", heldout_rows),
        ("inner_fit_indices.npy", fit_rows),
        ("inner_validation_indices.npy", validation_rows),
        ("inner_source_shuffle_order.npy", inner_order),
    ):
        if not (output_dir / name).exists():
            atomic_save_npy(output_dir / name, values)

    if args.phase in ("all", "extract"):
        prepare_activation_cache(
            workspace,
            cache_dir,
            args.subject,
            ordered_paths,
            ordered_nsd_ids,
            outer_training,
            caffe_runtime_dir=args.caffe_runtime_dir.resolve(),
            image_batch_size=args.image_batch,
        )
        if args.phase == "extract":
            return

    responses, vertex_metadata, hemisphere_data = load_responses(
        workspace,
        args.subject,
        source_order_indices,
        args.max_vertices,
    )
    max_candidates = args.max_candidates or CANDIDATE_COUNT
    if max_candidates <= 0 or max_candidates > CANDIDATE_COUNT:
        raise ValueError("max_candidates must be between 1 and 2250")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("The full canonical fwRF experiment requires CUDA")
    runtime_identity = {
        "subject": args.subject,
        "model": "canonical_deepnet_fwrf",
    }
    runtime = RuntimeRecorder(
        output_dir / "runtime_metrics.json",
        protocol_id=PROTOCOL_ID,
        **runtime_identity,
    )
    gaussian_banks = load_or_build_canonical_banks(workspace, output_dir, runtime)

    if args.phase in ("all", "fit"):
        train_candidates(
            workspace,
            cache_dir,
            output_dir,
            responses,
            outer_training,
            fit_rows,
            validation_rows,
            max_candidates=max_candidates,
            pool_candidate_batch=args.pool_candidate_batch,
            fit_candidate_batch=args.fit_candidate_batch,
            pool_sample_batch=args.pool_sample_batch,
            statistics_sample_batch=args.statistics_sample_batch,
            device=device,
            spatial_banks=gaussian_banks,
            runtime_path=output_dir / "runtime_metrics.json",
            runtime_identity=runtime_identity,
        )
        if args.phase == "fit":
            return

    prediction = predict_heldout(
        workspace,
        cache_dir,
        output_dir,
        heldout_rows,
        max_candidates=max_candidates,
        pool_candidate_batch=args.pool_candidate_batch,
        pool_sample_batch=args.pool_sample_batch,
        device=device,
        spatial_banks=gaussian_banks,
        runtime_path=output_dir / "runtime_metrics.json",
        runtime_identity=runtime_identity,
    )
    with runtime.stage("evaluation"):
        save_final_results(
            output_dir,
            args.subject,
            responses,
            prediction,
            heldout_rows,
            ordered_nsd_ids,
            source_order_indices,
            outer_training,
            fit_rows,
            validation_rows,
            vertex_metadata,
            hemisphere_data,
            max_candidates=max_candidates,
            max_vertices=args.max_vertices,
        )
    runtime.mark_status("complete")
    write_resource_report(
        output_dir,
        cache_dir,
        subject=args.subject,
        model="canonical_deepnet_fwrf",
    )


def build_parser() -> argparse.ArgumentParser:
    workspace = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=workspace)
    parser.add_argument("--subject", type=int, default=1)
    parser.add_argument(
        "--activation-cache-dir",
        type=Path,
        default=None,
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
    )
    parser.add_argument("--caffe-runtime-dir", type=Path, required=True)
    parser.add_argument("--phase", choices=("all", "extract", "fit", "predict"), default="all")
    parser.add_argument("--image-batch", type=int, default=8)
    parser.add_argument("--pool-candidate-batch", type=int, default=50)
    parser.add_argument("--fit-candidate-batch", type=int, default=5)
    parser.add_argument("--pool-sample-batch", type=int, default=48)
    parser.add_argument("--statistics-sample-batch", type=int, default=64)
    parser.add_argument(
        "--max-candidates",
        type=int,
        default=None,
        help="Diagnostic only; any value below 2250 is excluded from formal reporting",
    )
    parser.add_argument(
        "--max-vertices",
        type=int,
        default=None,
        help="Diagnostic only; reduced-vertex results are excluded from formal reporting",
    )
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())
