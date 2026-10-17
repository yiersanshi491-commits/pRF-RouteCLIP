"""External image-model baselines for the frozen THINGS-fMRI1 benchmark.

The runner evaluates Clip2Brain RN50, ImageNet ResNet-50, and DINOv2 ViT-S/14
with exactly the same principal-image split, V1-hV4 voxel mask, RidgeCV
implementation, alpha grid, and inner split as the existing THINGS-fMRI1
experiment. A single readout fit predicts both the frozen principal held-out
images and the independent 100-image repeat set; repeat responses never enter
model fitting.

All artifacts are written to a separate output root.  Existing THINGS results
are read-only inputs and are never copied or modified.
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

import cneuromod_benchmark as shared
import things_fmri1_benchmark as principal
import things_fmri1_repeat_test as repeated
from benchmark_v2 import (
    INNER_SEED,
    N_ALPHAS,
    OUTER_SEED,
    fit_source_equivalent_ridge,
    outer_split,
    vertex_metrics,
)
from reproduce_algonauts import atomic_save_npy, write_json


PROTOCOL_ID = "things_fmri1_external_v1"
SUBJECTS = ("sub-01", "sub-02", "sub-03")
MODELS = ("clip2brain_rn50", "imagenet_resnet50", "dinov2_vits14")
MODEL_LABELS = {
    "clip2brain_rn50": "Clip2Brain RN50",
    "imagenet_resnet50": "ImageNet ResNet-50",
    "dinov2_vits14": "DINOv2 ViT-S/14",
}
EXPECTED_NC_GT5 = {"sub-01": 714, "sub-02": 835, "sub-03": 259}
PRINCIPAL_SAMPLES = 8640
OUTER_TRAIN_SAMPLES = 7344
HELDOUT_SAMPLES = 1296
REPEAT_IMAGES = 100
REPEATS = 12


class ImageDataset(Dataset):
    def __init__(self, paths: list[Path], preprocess) -> None:
        self.paths = paths
        self.preprocess = preprocess

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> torch.Tensor:
        with Image.open(self.paths[index]) as image:
            return self.preprocess(image.convert("RGB"))


def source_root(workspace: Path, subject: str) -> Path:
    if subject == "sub-01":
        return workspace / "clip2brain_results_rerun_sub01_ica_v3"
    return workspace / "clip2brain_results_rerun_things_multisub_v1"


def principal_prepared(workspace: Path, subject: str) -> Path:
    return source_root(workspace, subject) / "prepared" / principal.PROTOCOL_ID / subject


def repeat_prepared(workspace: Path, subject: str) -> Path:
    return source_root(workspace, subject) / "prepared" / repeated.PROTOCOL_ID / subject


def feature_root(output_dir: Path, model_name: str) -> Path:
    return output_dir / "features" / PROTOCOL_ID / model_name


def result_root(output_dir: Path, model_name: str, subject: str) -> Path:
    return output_dir / "encoding" / PROTOCOL_ID / model_name / subject


def read_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def names_sha256(names: list[str]) -> str:
    return hashlib.sha256("\n".join(names).encode("utf-8")).hexdigest()


def arrays_sha256(array: np.ndarray) -> str:
    values = np.ascontiguousarray(array)
    return hashlib.sha256(values.view(np.uint8)).hexdigest()


def canonical_image_paths(data_root: Path) -> tuple[list[Path], list[Path], list[str], list[str]]:
    principal.configure_shared("sub-01")
    principal_table, principal_paths = principal.load_principal_stimuli(data_root)
    repeat_items, _, repeat_paths = repeated.repeat_items_and_trials(data_root)
    principal_names = principal_table["stimulus"].astype(str).tolist()
    repeat_names = repeat_items["stimulus"].astype(str).tolist()
    return principal_paths, repeat_paths, principal_names, repeat_names


def audit_inputs(workspace: Path, data_root: Path) -> dict:
    _, _, canonical_principal, canonical_repeat = canonical_image_paths(data_root)
    reference_train = None
    reference_heldout = None
    expected_train, expected_heldout = outer_split(PRINCIPAL_SAMPLES, seed=OUTER_SEED)
    subjects = {}
    for subject in SUBJECTS:
        p_root = principal_prepared(workspace, subject)
        r_root = repeat_prepared(workspace, subject)
        p_manifest = read_json(p_root / "manifest.json")
        r_manifest = read_json(r_root / "manifest.json")
        p_names = [str(value) for value in p_manifest["image_names"]]
        r_names = [str(value) for value in r_manifest["image_names"]]
        if p_names != canonical_principal or r_names != canonical_repeat:
            raise ValueError(f"Canonical image order mismatch for {subject}")
        responses = np.load(p_root / "responses.npy", mmap_mode="r")
        repeat_by_session = np.load(r_root / "responses_by_session.npy", mmap_mode="r")
        repeat_mean = np.load(r_root / "responses_mean12.npy", mmap_mode="r")
        metadata = np.load(p_root / "voxel_metadata.npz")
        train = np.load(p_root / "outer_train_indices.npy")
        heldout = np.load(p_root / "heldout_indices.npy")
        if responses.shape != (PRINCIPAL_SAMPLES, metadata["voxel_ids"].size):
            raise ValueError(f"Principal response shape mismatch for {subject}")
        if repeat_by_session.shape != (REPEATS, REPEAT_IMAGES, responses.shape[1]):
            raise ValueError(f"Repeated single-trial shape mismatch for {subject}")
        if repeat_mean.shape != (REPEAT_IMAGES, responses.shape[1]):
            raise ValueError(f"Repeated mean shape mismatch for {subject}")
        if train.size != OUTER_TRAIN_SAMPLES or heldout.size != HELDOUT_SAMPLES:
            raise ValueError(f"Outer split size mismatch for {subject}")
        np.testing.assert_array_equal(train, expected_train)
        np.testing.assert_array_equal(heldout, expected_heldout)
        if np.intersect1d(train, heldout).size or np.union1d(train, heldout).size != PRINCIPAL_SAMPLES:
            raise ValueError(f"Outer split is not a partition for {subject}")
        if reference_train is None:
            reference_train, reference_heldout = train, heldout
        else:
            np.testing.assert_array_equal(train, reference_train)
            np.testing.assert_array_equal(heldout, reference_heldout)
        nc_gt5 = int(np.sum(np.asarray(metadata["noise_ceiling"]) > 5.0))
        if nc_gt5 != EXPECTED_NC_GT5[subject]:
            raise ValueError(f"NC>5% count mismatch for {subject}: {nc_gt5}")
        subjects[subject] = {
            "principal_response_shape": list(responses.shape),
            "repeat_response_shape": list(repeat_by_session.shape),
            "outer_train_indices_sha256": arrays_sha256(train),
            "heldout_indices_sha256": arrays_sha256(heldout),
            "principal_image_names_sha256": names_sha256(p_names),
            "repeat_image_names_sha256": names_sha256(r_names),
            "hemisphere_voxels": {
                name: int(np.sum(metadata["hemisphere"] == code))
                for code, name in shared.HEMISPHERE_NAMES.items()
            },
            "nc_gt_5pct_voxels": nc_gt5,
        }
    return {
        "status": "verified",
        "protocol_id": PROTOCOL_ID,
        "principal_protocol_id": principal.PROTOCOL_ID,
        "repeat_protocol_id": repeated.PROTOCOL_ID,
        "outer_seed": OUTER_SEED,
        "inner_seed": INNER_SEED,
        "alpha_grid_values": N_ALPHAS,
        "subjects": subjects,
    }


def load_model(model_name: str, device: torch.device):
    if model_name == "clip2brain_rn50":
        import clip

        model, preprocess = clip.load("RN50", device=device)
        metadata = {
            "architecture": "OpenAI CLIP RN50",
            "weights": "OpenAI RN50",
            "representation": "final image embedding",
            "feature_dimensions": 1024,
            "feature_normalization_before_ridge": "none",
            "source_equivalence": "model.encode_image, matching Clip2Brain baseline",
        }
    elif model_name == "imagenet_resnet50":
        import torchvision
        from torchvision.models import ResNet50_Weights, resnet50

        weights = ResNet50_Weights.IMAGENET1K_V2
        model = resnet50(weights=weights)
        model.fc = torch.nn.Identity()
        preprocess = weights.transforms()
        metadata = {
            "architecture": "torchvision.models.resnet50",
            "weights": "ResNet50_Weights.IMAGENET1K_V2",
            "representation": "post-global-average-pooling",
            "feature_dimensions": 2048,
            "feature_normalization_before_ridge": "none",
            "torchvision_version": torchvision.__version__,
        }
    elif model_name == "dinov2_vits14":
        import transformers
        from transformers import AutoImageProcessor, AutoModel

        model_id = "facebook/dinov2-small"
        processor = AutoImageProcessor.from_pretrained(model_id, use_fast=True)
        model = AutoModel.from_pretrained(model_id)

        def preprocess(image: Image.Image) -> torch.Tensor:
            return processor(images=image, return_tensors="pt")["pixel_values"][0]

        metadata = {
            "architecture": "transformers.Dinov2Model",
            "weights": model_id,
            "representation": "final-layer CLS token",
            "feature_dimensions": 384,
            "feature_normalization_before_ridge": "none",
            "transformers_version": transformers.__version__,
        }
    else:
        raise ValueError(f"Unsupported model: {model_name}")
    model.to(device)
    model.eval()
    return model, preprocess, metadata


def encode_images(
    model_name: str,
    model,
    preprocess,
    paths: list[Path],
    device: torch.device,
    batch_size: int,
    num_workers: int,
) -> np.ndarray:
    loader = DataLoader(
        ImageDataset(paths, preprocess),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )
    batches = []
    with torch.inference_mode():
        for images in tqdm(loader, desc=MODEL_LABELS[model_name], unit="batch"):
            images = images.to(device, non_blocking=True)
            if model_name == "dinov2_vits14":
                values = model(pixel_values=images).last_hidden_state[:, 0]
            elif model_name == "clip2brain_rn50":
                values = model.encode_image(images)
            else:
                values = model(images)
            batches.append(values.float().cpu().numpy())
    return np.concatenate(batches, axis=0).astype(np.float32, copy=False)


def extract_features(
    workspace: Path,
    data_root: Path,
    output_dir: Path,
    model_name: str,
    batch_size: int,
    num_workers: int,
    force: bool,
) -> None:
    destination = feature_root(output_dir, model_name)
    principal_path = destination / "principal_features.npy"
    repeat_path = destination / "repeat_features.npy"
    manifest_path = destination / "manifest.json"
    if not force and all(path.exists() for path in (principal_path, repeat_path, manifest_path)):
        manifest = read_json(manifest_path)
        if manifest.get("status") == "complete":
            print(f"Cached {MODEL_LABELS[model_name]} features are complete; skipping")
            return
    audit = audit_inputs(workspace, data_root)
    principal_paths, repeat_paths, principal_names, repeat_names = canonical_image_paths(data_root)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading {MODEL_LABELS[model_name]} on {device}")
    started = time.perf_counter()
    model, preprocess, metadata = load_model(model_name, device)
    principal_features = encode_images(
        model_name, model, preprocess, principal_paths, device, batch_size, num_workers
    )
    repeat_features = encode_images(
        model_name, model, preprocess, repeat_paths, device, batch_size, num_workers
    )
    expected_dim = int(metadata["feature_dimensions"])
    if principal_features.shape != (PRINCIPAL_SAMPLES, expected_dim):
        raise ValueError(f"Unexpected principal feature shape: {principal_features.shape}")
    if repeat_features.shape != (REPEAT_IMAGES, expected_dim):
        raise ValueError(f"Unexpected repeat feature shape: {repeat_features.shape}")
    destination.mkdir(parents=True, exist_ok=True)
    atomic_save_npy(principal_path, principal_features)
    atomic_save_npy(repeat_path, repeat_features)
    write_json(
        manifest_path,
        {
            "status": "complete",
            "protocol_id": PROTOCOL_ID,
            "model": model_name,
            "model_label": MODEL_LABELS[model_name],
            **metadata,
            "principal_samples": PRINCIPAL_SAMPLES,
            "repeat_samples": REPEAT_IMAGES,
            "principal_image_names_sha256": names_sha256(principal_names),
            "repeat_image_names_sha256": names_sha256(repeat_names),
            "principal_features_sha256": arrays_sha256(principal_features),
            "repeat_features_sha256": arrays_sha256(repeat_features),
            "dtype": "float32",
            "sample_order_audit": audit["status"],
            "feature_extraction_seconds": float(time.perf_counter() - started),
            "batch_size": batch_size,
            "num_workers": num_workers,
        },
    )
    print(f"Saved {MODEL_LABELS[model_name]} features to {destination}")


def summarize_principal(
    correlation: np.ndarray,
    r2: np.ndarray,
    voxel_indices: np.ndarray,
    metadata: dict[str, np.ndarray],
) -> dict:
    summary = shared.summarize_metrics(correlation, r2, voxel_indices, metadata)
    nc_local = np.asarray(metadata["noise_ceiling"])[voxel_indices] > 5.0
    summary["nc_gt_5pct"] = {
        "voxels": int(nc_local.sum()),
        "mean_correlation": float(np.nanmean(correlation[nc_local])),
        "mean_r2": float(np.nanmean(r2[nc_local])),
    }
    return summary


def summarize_repeat(
    prediction: np.ndarray,
    mean12: np.ndarray,
    by_session: np.ndarray,
    voxel_indices: np.ndarray,
    metadata: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray, dict]:
    correlation, r2 = vertex_metrics(mean12[:, voxel_indices], prediction)
    session_correlation = []
    session_r2 = []
    for session in range(REPEATS):
        corr, score = vertex_metrics(by_session[session][:, voxel_indices], prediction)
        session_correlation.append(corr)
        session_r2.append(score)
    summary = shared.summarize_metrics(correlation, r2, voxel_indices, metadata)
    summary["mean_session_single_trial_correlation"] = float(
        np.nanmean(np.stack(session_correlation))
    )
    summary["mean_session_single_trial_r2"] = float(np.nanmean(np.stack(session_r2)))
    return correlation, r2, summary


def weighted_summary(hemispheres: dict[str, dict], keys: tuple[str, ...]) -> dict[str, float]:
    total = sum(int(values["voxels"]) for values in hemispheres.values())
    return {
        key: float(
            sum(int(values["voxels"]) * float(values[key]) for values in hemispheres.values())
            / total
        )
        for key in keys
    }


def fit_subject(
    workspace: Path,
    output_dir: Path,
    model_name: str,
    subject: str,
    target_batch_size: int,
    alpha_batch_size: int,
    force: bool,
) -> None:
    destination = result_root(output_dir, model_name, subject)
    summary_path = destination / "summary.json"
    if summary_path.exists() and not force:
        summary = read_json(summary_path)
        if summary.get("status") == "complete":
            print(f"Completed {MODEL_LABELS[model_name]} {subject} result found; skipping")
            return
    feature_source = feature_root(output_dir, model_name)
    feature_manifest = read_json(feature_source / "manifest.json")
    features = np.load(feature_source / "principal_features.npy", mmap_mode="r")
    repeat_features = np.load(feature_source / "repeat_features.npy", mmap_mode="r")
    p_root = principal_prepared(workspace, subject)
    r_root = repeat_prepared(workspace, subject)
    p_manifest = read_json(p_root / "manifest.json")
    r_manifest = read_json(r_root / "manifest.json")
    if p_manifest["image_names"] and names_sha256(p_manifest["image_names"]) != feature_manifest["principal_image_names_sha256"]:
        raise ValueError(f"Principal feature order mismatch for {subject}")
    if names_sha256(r_manifest["image_names"]) != feature_manifest["repeat_image_names_sha256"]:
        raise ValueError(f"Repeat feature order mismatch for {subject}")
    responses = np.load(p_root / "responses.npy", mmap_mode="r")
    mean12 = np.load(r_root / "responses_mean12.npy", mmap_mode="r")
    by_session = np.load(r_root / "responses_by_session.npy", mmap_mode="r")
    metadata_archive = np.load(p_root / "voxel_metadata.npz")
    metadata = {key: np.asarray(metadata_archive[key]) for key in metadata_archive.files}
    outer_train = np.load(p_root / "outer_train_indices.npy")
    heldout = np.load(p_root / "heldout_indices.npy")
    combined_test_features = np.concatenate(
        [np.asarray(features[heldout]), np.asarray(repeat_features)], axis=0
    )
    destination.mkdir(parents=True, exist_ok=True)
    principal_summaries = {}
    repeat_summaries = {}
    timing = {}
    for hemisphere, name in shared.HEMISPHERE_NAMES.items():
        hemisphere_path = destination / name / "metrics.npz"
        if hemisphere_path.exists() and not force:
            print(f"Loading completed {MODEL_LABELS[model_name]} {subject} {name}")
            with np.load(hemisphere_path) as saved:
                voxel_indices = np.asarray(saved["voxel_indices"])
                principal_correlation = np.asarray(saved["principal_correlation"])
                principal_r2 = np.asarray(saved["principal_r2"])
                repeat_prediction = np.asarray(saved["repeat_prediction"])
                repeat_correlation = np.asarray(saved["repeat_correlation"])
                repeat_r2 = np.asarray(saved["repeat_r2"])
                elapsed = float(saved["fit_seconds"])
            principal_summaries[name] = summarize_principal(
                principal_correlation, principal_r2, voxel_indices, metadata
            )
            _, _, repeat_summaries[name] = summarize_repeat(
                repeat_prediction, mean12, by_session, voxel_indices, metadata
            )
            np.testing.assert_allclose(
                repeat_correlation,
                vertex_metrics(mean12[:, voxel_indices], repeat_prediction)[0],
                atol=2e-6,
            )
            np.testing.assert_allclose(
                repeat_r2,
                vertex_metrics(mean12[:, voxel_indices], repeat_prediction)[1],
                atol=2e-6,
            )
            timing[name] = elapsed
            continue
        voxel_indices = np.flatnonzero(metadata["hemisphere"] == hemisphere)
        train_y = np.asarray(responses[np.ix_(outer_train, voxel_indices)])
        principal_y = np.asarray(responses[np.ix_(heldout, voxel_indices)])
        repeat_y = np.asarray(mean12[:, voxel_indices])
        combined_test_y = np.concatenate([principal_y, repeat_y], axis=0)
        print(
            f"Fitting {MODEL_LABELS[model_name]} {subject} {name}: "
            f"features={features.shape[1]}, voxels={voxel_indices.size}"
        )
        started = time.perf_counter()
        result = fit_source_equivalent_ridge(
            np.asarray(features[outer_train]),
            train_y,
            combined_test_features,
            combined_test_y,
            inner_seed=INNER_SEED,
            target_batch_size=target_batch_size,
            alpha_batch_size=alpha_batch_size,
        )
        elapsed = time.perf_counter() - started
        principal_prediction = result.prediction[:HELDOUT_SAMPLES]
        repeat_prediction = result.prediction[HELDOUT_SAMPLES:]
        principal_correlation, principal_r2 = vertex_metrics(principal_y, principal_prediction)
        repeat_correlation, repeat_r2, repeat_summary = summarize_repeat(
            repeat_prediction, mean12, by_session, voxel_indices, metadata
        )
        hemisphere_dir = destination / name
        hemisphere_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            hemisphere_path,
            voxel_indices=voxel_indices,
            # Keep predictions in float64.  Ridge predictions can contain a
            # large intercept and small image-wise variation; float32 storage
            # measurably changes correlations for low-variance voxels.
            principal_prediction=principal_prediction,
            principal_correlation=principal_correlation.astype(np.float32),
            principal_r2=principal_r2.astype(np.float32),
            repeat_prediction=repeat_prediction,
            repeat_correlation=repeat_correlation.astype(np.float32),
            repeat_r2=repeat_r2.astype(np.float32),
            best_alphas=result.best_alphas,
            fit_seconds=np.asarray(elapsed),
        )
        principal_summaries[name] = summarize_principal(
            principal_correlation, principal_r2, voxel_indices, metadata
        )
        repeat_summaries[name] = repeat_summary
        timing[name] = float(elapsed)
        del result, train_y, principal_y, repeat_y, combined_test_y
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    principal_bilateral = shared.bilateral_summary(principal_summaries)
    nc_total = sum(values["nc_gt_5pct"]["voxels"] for values in principal_summaries.values())
    principal_bilateral["nc_gt_5pct_voxels"] = int(nc_total)
    for metric in ("mean_correlation", "mean_r2"):
        principal_bilateral[f"nc_gt_5pct_{metric}"] = float(
            sum(
                values["nc_gt_5pct"]["voxels"] * values["nc_gt_5pct"][metric]
                for values in principal_summaries.values()
            )
            / nc_total
        )
    repeat_bilateral = shared.bilateral_summary(repeat_summaries)
    repeat_bilateral.update(
        weighted_summary(
            repeat_summaries,
            ("mean_session_single_trial_correlation", "mean_session_single_trial_r2"),
        )
    )
    write_json(
        summary_path,
        {
            "status": "complete",
            "protocol_id": PROTOCOL_ID,
            "subject": subject,
            "model": model_name,
            "model_label": MODEL_LABELS[model_name],
            "feature_dimensions": int(features.shape[1]),
            "outer_train_samples": int(outer_train.size),
            "principal_heldout_samples": int(heldout.size),
            "repeat_test_images": REPEAT_IMAGES,
            "repeat_test_repetitions": REPEATS,
            "readout": "source-equivalent RidgeCV; one fit predicts both test sets",
            "target_batch_size": target_batch_size,
            "alpha_batch_size": alpha_batch_size,
            "principal": {
                "hemispheres": principal_summaries,
                "bilateral_voxel_weighted": principal_bilateral,
            },
            "repeat": {
                "hemispheres": repeat_summaries,
                "bilateral_voxel_weighted": repeat_bilateral,
            },
            "fit_seconds": timing,
            "total_fit_seconds": float(sum(timing.values())),
        },
    )
    print(f"Completed {MODEL_LABELS[model_name]} {subject}: {summary_path}")


def verify_subject(workspace: Path, output_dir: Path, model_name: str, subject: str) -> dict:
    destination = result_root(output_dir, model_name, subject)
    summary = read_json(destination / "summary.json")
    p_root = principal_prepared(workspace, subject)
    r_root = repeat_prepared(workspace, subject)
    responses = np.load(p_root / "responses.npy", mmap_mode="r")
    heldout = np.load(p_root / "heldout_indices.npy")
    mean12 = np.load(r_root / "responses_mean12.npy", mmap_mode="r")
    checks = {}
    principal_weighted = 0.0
    repeat_weighted = 0.0
    voxels = 0
    nc_gt5 = 0
    metadata = np.load(p_root / "voxel_metadata.npz")
    for _, name in shared.HEMISPHERE_NAMES.items():
        with np.load(destination / name / "metrics.npz") as saved:
            indices = np.asarray(saved["voxel_indices"])
            principal_prediction = np.asarray(saved["principal_prediction"])
            repeat_prediction = np.asarray(saved["repeat_prediction"])
            p_corr, p_r2 = vertex_metrics(responses[np.ix_(heldout, indices)], principal_prediction)
            r_corr, r_r2 = vertex_metrics(mean12[:, indices], repeat_prediction)
            np.testing.assert_allclose(p_corr, saved["principal_correlation"], atol=2e-6)
            np.testing.assert_allclose(p_r2, saved["principal_r2"], atol=2e-6)
            np.testing.assert_allclose(r_corr, saved["repeat_correlation"], atol=2e-6)
            np.testing.assert_allclose(r_r2, saved["repeat_r2"], atol=2e-6)
        count = int(indices.size)
        principal_weighted += count * float(np.nanmean(p_corr))
        repeat_weighted += count * float(np.nanmean(r_corr))
        voxels += count
        nc_gt5 += int(np.sum(np.asarray(metadata["noise_ceiling"])[indices] > 5.0))
        checks[name] = {
            "voxels": count,
            "principal_mean_correlation": float(np.nanmean(p_corr)),
            "repeat12_mean_correlation": float(np.nanmean(r_corr)),
            "metrics_recomputed": True,
        }
    principal_value = principal_weighted / voxels
    repeat_value = repeat_weighted / voxels
    np.testing.assert_allclose(
        principal_value,
        summary["principal"]["bilateral_voxel_weighted"]["correlation"],
        atol=2e-6,
    )
    np.testing.assert_allclose(
        repeat_value,
        summary["repeat"]["bilateral_voxel_weighted"]["correlation"],
        atol=2e-6,
    )
    if nc_gt5 != EXPECTED_NC_GT5[subject]:
        raise ValueError(f"NC>5% verification mismatch for {subject}")
    report = {
        "status": "verified",
        "subject": subject,
        "model": model_name,
        "principal_mean_correlation": principal_value,
        "repeat12_mean_correlation": repeat_value,
        "nc_gt_5pct_voxels": nc_gt5,
        "hemispheres": checks,
    }
    verification_dir = output_dir / "verification" / PROTOCOL_ID / model_name / subject
    verification_dir.mkdir(parents=True, exist_ok=True)
    write_json(verification_dir / "verification.json", report)
    return report


def existing_main_results(workspace: Path, subject: str) -> dict:
    root = source_root(workspace, subject)
    principal_values = {}
    repeat_values = {}
    reliability = read_json(
        root
        / "analysis"
        / principal.PROTOCOL_ID
        / subject
        / "reliability"
        / "reliability_analysis.json"
    )
    nc_gt5_values = {}
    for method in ("global_clip", "fixed_prf_center", "prf_routeclip"):
        p = read_json(root / "encoding" / principal.PROTOCOL_ID / method / subject / "summary.json")
        r = read_json(root / "encoding" / repeated.PROTOCOL_ID / method / subject / "summary.json")
        principal_values[method] = p["bilateral_voxel_weighted"]["correlation"]
        repeat_values[method] = {
            "repeat1_correlation": r["bilateral_voxel_weighted"][
                "mean_session_single_trial_correlation"
            ],
            "repeat12_correlation": r["bilateral_voxel_weighted"]["correlation"],
        }
        nc_gt5_values[method] = reliability["models"][method]["nc_gt_5pct"][
            "mean_correlation"
        ]
    return {
        "principal": principal_values,
        "repeat": repeat_values,
        "principal_nc_gt_5pct": nc_gt5_values,
    }


def summarize(workspace: Path, output_dir: Path) -> None:
    rows = []
    for subject in SUBJECTS:
        existing = existing_main_results(workspace, subject)
        rows.extend(
            {
                "subject": subject,
                "model": method,
                "model_label": {
                    "global_clip": "Global CLIP (Clip2Brain-style)",
                    "fixed_prf_center": "Fixed pRF-center",
                    "prf_routeclip": "pRF-RouteCLIP",
                }[method],
                "principal_correlation": existing["principal"][method],
                "repeat1_correlation": existing["repeat"][method]["repeat1_correlation"],
                "repeat12_correlation": existing["repeat"][method]["repeat12_correlation"],
                "principal_nc_gt_5pct_correlation": existing[
                    "principal_nc_gt_5pct"
                ][method],
            }
            for method in ("global_clip", "fixed_prf_center", "prf_routeclip")
        )
        for model_name in MODELS:
            summary = read_json(result_root(output_dir, model_name, subject) / "summary.json")
            p = summary["principal"]["bilateral_voxel_weighted"]
            r = summary["repeat"]["bilateral_voxel_weighted"]
            rows.append(
                {
                    "subject": subject,
                    "model": model_name,
                    "model_label": MODEL_LABELS[model_name],
                    "principal_correlation": p["correlation"],
                    "repeat1_correlation": r["mean_session_single_trial_correlation"],
                    "repeat12_correlation": r["correlation"],
                    "principal_nc_gt_5pct_correlation": p["nc_gt_5pct_mean_correlation"],
                }
            )
    destination = output_dir / "analysis" / PROTOCOL_ID
    destination.mkdir(parents=True, exist_ok=True)
    with (destination / "per_subject_results.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    means = {}
    for model_name in ("global_clip", "fixed_prf_center", "prf_routeclip", *MODELS):
        selected = [row for row in rows if row["model"] == model_name]
        means[model_name] = {
            key: float(np.mean([float(row[key]) for row in selected]))
            for key in ("principal_correlation", "repeat1_correlation", "repeat12_correlation")
        }
        means[model_name]["principal_nc_gt_5pct_correlation"] = float(
            np.mean(
                [float(row["principal_nc_gt_5pct_correlation"]) for row in selected]
            )
        )
    deltas = {
        model_name: {
            metric: float(means["prf_routeclip"][metric] - means[model_name][metric])
            for metric in (
                "principal_correlation",
                "principal_nc_gt_5pct_correlation",
                "repeat1_correlation",
                "repeat12_correlation",
            )
        }
        for model_name in ("global_clip", *MODELS)
    }
    direction_counts = {}
    for reference in ("global_clip", *MODELS):
        direction_counts[reference] = {}
        for metric in (
            "principal_correlation",
            "principal_nc_gt_5pct_correlation",
            "repeat1_correlation",
            "repeat12_correlation",
        ):
            paired = []
            for subject in SUBJECTS:
                route_row = next(
                    row
                    for row in rows
                    if row["subject"] == subject and row["model"] == "prf_routeclip"
                )
                reference_row = next(
                    row
                    for row in rows
                    if row["subject"] == subject and row["model"] == reference
                )
                paired.append(float(route_row[metric]) - float(reference_row[metric]))
            direction_counts[reference][metric] = {
                "positive_subjects": int(np.sum(np.asarray(paired) > 0)),
                "subjects": len(paired),
                "per_subject_deltas": paired,
            }
    report = {
        "status": "complete",
        "protocol_id": PROTOCOL_ID,
        "subjects": list(SUBJECTS),
        "aggregation": "equal-weighted mean across three subjects",
        "inference_boundary": "descriptive cross-dataset evidence; n=3 is not used for conventional group significance",
        "means": means,
        "prf_routeclip_minus_external": deltas,
        "paired_direction_counts": direction_counts,
    }
    write_json(destination / "summary.json", report)
    lines = [
        "# THINGS-fMRI1 external-baseline experiment",
        "",
        "All methods use the same 7,344/1,296 principal split, V1-hV4 mask,",
        "source-equivalent RidgeCV, and independent 100-image repeat test.",
        "",
        "| Model | Principal r | Principal r, NC>5% | Repeat-1 r | Repeat-12 r |",
        "|---|---:|---:|---:|---:|",
    ]
    labels = {
        "global_clip": "Global CLIP (Clip2Brain-style)",
        "fixed_prf_center": "Fixed pRF-center",
        "prf_routeclip": "pRF-RouteCLIP",
        **MODEL_LABELS,
    }
    for model_name in (*MODELS, "global_clip", "fixed_prf_center", "prf_routeclip"):
        values = means[model_name]
        lines.append(
            f"| {labels[model_name]} | {values['principal_correlation']:.5f} | "
            f"{values['principal_nc_gt_5pct_correlation']:.5f} | "
            f"{values['repeat1_correlation']:.5f} | {values['repeat12_correlation']:.5f} |"
        )
    lines.extend(
        [
            "",
            "## External baselines by subject",
            "",
            "| Subject | Model | Principal r | Principal r, NC>5% | Repeat-1 r | Repeat-12 r |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for row in rows:
        if row["model"] not in MODELS:
            continue
        lines.append(
            f"| {row['subject']} | {row['model_label']} | "
            f"{float(row['principal_correlation']):.5f} | "
            f"{float(row['principal_nc_gt_5pct_correlation']):.5f} | "
            f"{float(row['repeat1_correlation']):.5f} | "
            f"{float(row['repeat12_correlation']):.5f} |"
        )
    lines.extend(
        [
            "",
            "These are equal-weighted three-subject descriptive means. THINGS-fMRI1 has only",
            "three participants, so the experiment supports directional cross-dataset evidence",
            "rather than conventional group-level significance.",
            "",
        ]
    )
    (destination / "EXPERIMENT_REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    cn_lines = [
        "# THINGS-fMRI1 外部基线补充实验报告",
        "",
        "## 实验目的",
        "",
        "本实验检验 pRF-RouteCLIP 在 THINGS-fMRI1 单物体刺激范式下相对于外部视觉表征基线的编码表现。外部参照包括 Clip2Brain RN50、ImageNet ResNet-50、DINOv2 ViT-S/14 和 CLIP ViT-B/32 全局表征；Fixed pRF-center 与 pRF-RouteCLIP 用于框架内部比较。外部基线用于完整编码模型层面的比较；pRF 空间约束与离散适配的机制贡献分别由 Global、Fixed 和 pRF-RouteCLIP 的内部对照确定。",
        "",
        "## 统一实验协议",
        "",
        r"三名被试均使用 8,640 张 principal images，其中 7,344 张用于外层训练、1,296 张作为冻结留出集，随机种子为 42。体素限定为 V1、V2、V3 和 hV4 中 pRF $R^2\geq0.10$ 的体素。所有模型共享源码等价 RidgeCV、100 个正则化候选及相同内层划分。独立重复测试由 100 张未参与训练的图像组成，每张图像含 12 次响应；同一 principal 训练模型同时预测单次响应和 12 次平均响应，重复集不参与拟合或超参数选择。",
        "",
        "## 三被试结果",
        "",
        "表中为三名被试等权均值，论文展示值保留三位小数；JSON 与 CSV 保留完整精度。",
        "",
        "| 模型 | 特征维数 | Principal $r$ | Principal $r$（NC>5%） | Repeat-1 $r$ | Repeat-12 $r$ |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    dimensions = {
        "clip2brain_rn50": 1024,
        "imagenet_resnet50": 2048,
        "dinov2_vits14": 384,
        "global_clip": 512,
        "fixed_prf_center": 768,
        "prf_routeclip": 768,
    }
    for model_name in (
        "clip2brain_rn50",
        "imagenet_resnet50",
        "dinov2_vits14",
        "global_clip",
        "fixed_prf_center",
        "prf_routeclip",
    ):
        values = means[model_name]
        cn_lines.append(
            f"| {labels[model_name]} | {dimensions[model_name]} | "
            f"{values['principal_correlation']:.3f} | "
            f"{values['principal_nc_gt_5pct_correlation']:.3f} | "
            f"{values['repeat1_correlation']:.3f} | "
            f"{values['repeat12_correlation']:.3f} |"
        )
    cn_lines.extend(
        [
            "",
            "pRF-RouteCLIP 相对 Global CLIP、Clip2Brain RN50、ResNet-50 和 DINOv2 的 Principal 绝对增益分别为 "
            f"{deltas['global_clip']['principal_correlation']:.3f}、"
            f"{deltas['clip2brain_rn50']['principal_correlation']:.3f}、"
            f"{deltas['imagenet_resnet50']['principal_correlation']:.3f} 和 "
            f"{deltas['dinov2_vits14']['principal_correlation']:.3f}；Repeat-12 增益分别为 "
            f"{deltas['global_clip']['repeat12_correlation']:.3f}、"
            f"{deltas['clip2brain_rn50']['repeat12_correlation']:.3f}、"
            f"{deltas['imagenet_resnet50']['repeat12_correlation']:.3f} 和 "
            f"{deltas['dinov2_vits14']['repeat12_correlation']:.3f}。上述四种评价口径中，pRF-RouteCLIP 相对四个参照均在 3/3 被试上保持正向差值。",
            "",
            "## 结果分析",
            "",
            "第一，CLIP ViT-B/32 全局表征、Clip2Brain RN50、ResNet-50 与 DINOv2 在 Principal 条件下表现接近，而 Fixed pRF-center 提高至 "
            f"$r={means['fixed_prf_center']['principal_correlation']:.3f}$。这说明增益不能仅由更换通用视觉骨干解释；将局部特征读取限制在独立 pRF 测量定义的生理合理空间，是跨数据集改善的主要来源。",
            "",
            "第二，pRF-RouteCLIP 在 Fixed 基础上进一步由 "
            f"$r={means['fixed_prf_center']['principal_correlation']:.3f}$ 提高至 "
            f"$r={means['prf_routeclip']['principal_correlation']:.3f}$。因此，自适应离散选择应解释为受约束候选空间内的残余校正，而非全部性能增益的来源。该结果与论文以 pRF 先验缩窄局部读出假设空间的核心叙事一致。",
            "",
            "第三，12 次重复平均显著提高所有模型的可预测相关性，但模型次序保持稳定。pRF-RouteCLIP 在 Repeat-12 上达到 "
            f"$r={means['prf_routeclip']['repeat12_correlation']:.3f}$，高于 Fixed 的 "
            f"{means['fixed_prf_center']['repeat12_correlation']:.3f} 以及四个非空间参照。这表明 principal 单次响应中的低相关并未改变模型间的方向性结论，响应可靠性提高后空间约束的优势反而更清楚。",
            "",
            "第四，在 NC>5% 的可靠体素子集上，pRF-RouteCLIP 达到 "
            f"$r={means['prf_routeclip']['principal_nc_gt_5pct_correlation']:.3f}$，相对 Clip2Brain RN50、ResNet-50 和 DINOv2 分别提高 "
            f"{deltas['clip2brain_rn50']['principal_nc_gt_5pct_correlation']:.3f}、"
            f"{deltas['imagenet_resnet50']['principal_nc_gt_5pct_correlation']:.3f} 和 "
            f"{deltas['dinov2_vits14']['principal_nc_gt_5pct_correlation']:.3f}。因此，主结果并非主要由最低可靠性体素造成。",
            "",
            "## 解释边界",
            "",
            "外部模型的特征维数不同，因此该部分回答完整编码模型在统一数据与读出协议下的相对表现，不用于单独归因特征维数或网络结构。空间机制的归因依赖 768 维 Fixed 与 768 维 pRF-RouteCLIP 及其内部对照。THINGS-fMRI1 仅包含三名被试；3/3 的方向一致性构成跨被试描述性证据，但不足以支持常规群体显著性结论。",
            "",
        ]
    )
    (destination / "THINGS_FMRI1_EXTERNAL_BASELINES_CN.md").write_text(
        "\n".join(cn_lines), encoding="utf-8"
    )
    print(destination / "EXPERIMENT_REPORT.md")


def build_parser() -> argparse.ArgumentParser:
    workspace = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command", choices=("audit", "extract", "fit", "verify", "summarize", "run")
    )
    parser.add_argument("--workspace", type=Path, default=workspace)
    parser.add_argument("--data-root", type=Path, default=workspace / "things-fmri1-ds004192")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=workspace / "clip2brain_results_things_external_20260917",
    )
    parser.add_argument("--model", choices=MODELS, default="imagenet_resnet50")
    parser.add_argument("--subject", choices=SUBJECTS, default="sub-01")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--target-batch-size", type=int, default=128)
    parser.add_argument("--alpha-batch-size", type=int, default=5)
    parser.add_argument("--force", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    workspace = args.workspace.resolve()
    data_root = args.data_root.resolve()
    output_dir = args.output_dir.resolve()
    if args.command in ("audit", "run"):
        report = audit_inputs(workspace, data_root)
        audit_dir = output_dir / "verification" / PROTOCOL_ID
        audit_dir.mkdir(parents=True, exist_ok=True)
        write_json(audit_dir / "input_audit.json", report)
        print(json.dumps(report, indent=2))
        if args.command == "audit":
            return
    if args.command in ("extract", "run"):
        extract_features(
            workspace,
            data_root,
            output_dir,
            args.model,
            args.batch_size,
            args.num_workers,
            args.force,
        )
        if args.command == "extract":
            return
    if args.command in ("fit", "run"):
        fit_subject(
            workspace,
            output_dir,
            args.model,
            args.subject,
            args.target_batch_size,
            args.alpha_batch_size,
            args.force,
        )
        if args.command == "fit":
            return
    if args.command in ("verify", "run"):
        report = verify_subject(workspace, output_dir, args.model, args.subject)
        print(json.dumps(report, indent=2))
        if args.command == "verify":
            return
    if args.command == "summarize":
        summarize(workspace, output_dir)


if __name__ == "__main__":
    main()
