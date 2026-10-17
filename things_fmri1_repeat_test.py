"""Independent 12-repeat test-set evaluation for THINGS-fMRI1 subjects.

The training side is frozen to the principal-image benchmark: the same 7,344
outer-training images, PCA transforms, pRF template bank, fixed assignments,
adaptive assignments, ridge implementation, and voxel set are reused.  Only
the evaluation target changes to the mean of 12 responses for 100 independent
repeated images.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
from pathlib import Path

import h5py
import joblib
import numpy as np
import pandas as pd
import torch
import clip
import torchextractor as tx
from tqdm import tqdm

import cneuromod_benchmark as shared
import things_fmri1_benchmark as principal
from benchmark_v2 import INNER_SEED, fit_source_equivalent_ridge, vertex_metrics
from reproduce_algonauts import atomic_save_npy, write_json
from reproduce_learned_spatial_assignment import pool_template_features
from reproduce_prf_patch import patch_tokens
from reproduce_benchmark_v2_prf import save_npz_atomic


PROTOCOL_ID = "things_fmri1_repeat100_v2"
SUBJECT = "sub-01"
REPEATS = 12
TEST_IMAGES = 100
PRIMARY_PROTOCOL_ID = principal.PROTOCOL_ID
METHODS = {
    "global_clip": "Global CLIP",
    "fixed_prf_center": "Fixed pRF-center",
    "prf_routeclip": "pRF-RouteCLIP",
}


def configure_subject(subject: str) -> None:
    global SUBJECT
    SUBJECT = subject
    principal.configure_shared(subject)


def prepared_root(output_dir: Path) -> Path:
    return output_dir / "prepared" / PROTOCOL_ID / SUBJECT


def feature_root(output_dir: Path) -> Path:
    return output_dir / "features" / PROTOCOL_ID / SUBJECT


def result_root(output_dir: Path, method: str) -> Path:
    return output_dir / "encoding" / PROTOCOL_ID / method / SUBJECT


def verification_root(output_dir: Path) -> Path:
    return output_dir / "verification" / PROTOCOL_ID / SUBJECT


def repeat_table(data_root: Path) -> pd.DataFrame:
    table = pd.read_csv(principal.source_paths(data_root)["stimulus_metadata"])
    repeated = table.loc[table["trial_type"] == "test"].copy()
    if len(repeated) != REPEATS * TEST_IMAGES:
        raise ValueError(f"Expected 1200 repeated trials, found {len(repeated)}")
    counts = repeated.groupby("stimulus").size()
    if len(counts) != TEST_IMAGES or not np.all(counts.to_numpy() == REPEATS):
        raise ValueError("Repeated stimuli are not 100 images x 12 trials")
    if repeated.groupby("stimulus")["concept"].nunique().max() != 1:
        raise ValueError("A repeated filename maps to multiple concepts")
    return repeated


def repeat_items_and_trials(
    data_root: Path,
) -> tuple[pd.DataFrame, np.ndarray, list[Path]]:
    repeated = repeat_table(data_root)
    items = (
        repeated[["stimulus", "concept"]]
        .drop_duplicates()
        .sort_values("stimulus", kind="stable")
        .reset_index(drop=True)
    )
    trial_indices = np.empty((REPEATS, TEST_IMAGES), dtype=np.int32)
    for column, stimulus in enumerate(items["stimulus"]):
        trials = repeated.loc[repeated["stimulus"] == stimulus].sort_values(
            "session", kind="stable"
        )
        sessions = trials["session"].to_numpy(dtype=np.int16)
        np.testing.assert_array_equal(sessions, np.arange(1, REPEATS + 1))
        trial_indices[:, column] = trials.index.to_numpy(dtype=np.int32)
    image_paths = [
        data_root
        / "stimuli"
        / "images_fmri_test"
        / str(row.concept)
        / str(row.stimulus)
        for row in items.itertuples(index=False)
    ]
    missing = [path for path in image_paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            f"Missing {len(missing)} repeated images; first missing: {missing[0]}"
        )
    return items, trial_indices, image_paths


def prepare_repeat_test(data_root: Path, output_dir: Path, force: bool) -> None:
    destination = prepared_root(output_dir)
    manifest_path = destination / "manifest.json"
    expected = [
        manifest_path,
        destination / "responses_by_session.npy",
        destination / "responses_mean12.npy",
        destination / "response_trial_indices.npy",
    ]
    if all(path.exists() for path in expected) and not force:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("status") == "complete":
            print(f"Valid repeated-test preparation found at {destination}; skipping")
            return

    principal.configure_shared()
    _, _, metadata, _ = shared.load_prepared(data_root, output_dir)
    items, trial_indices, image_paths = repeat_items_and_trials(data_root)
    voxel_positions = np.asarray(metadata["beta_positions"], dtype=np.int64)
    destination.mkdir(parents=True, exist_ok=True)

    with h5py.File(principal.source_paths(data_root)["responses"], "r") as archive:
        values = archive["ResponseData/block0_values"]
        selected = np.asarray(values[voxel_positions, :], dtype=np.float32)
    responses = np.transpose(selected[:, trial_indices], (1, 2, 0))
    if responses.shape != (REPEATS, TEST_IMAGES, voxel_positions.size):
        raise ValueError(f"Unexpected repeated-response shape: {responses.shape}")
    if not np.isfinite(responses).all():
        raise ValueError("Repeated responses contain non-finite values")
    mean12 = responses.mean(axis=0, dtype=np.float64).astype(np.float32)
    atomic_save_npy(destination / "responses_by_session.npy", responses)
    atomic_save_npy(destination / "responses_mean12.npy", mean12)
    atomic_save_npy(destination / "response_trial_indices.npy", trial_indices)

    image_names = items["stimulus"].astype(str).tolist()
    hashes = []
    for path in image_paths:
        hashes.append(hashlib.sha256(path.read_bytes()).hexdigest())
    write_json(
        manifest_path,
        {
            "status": "complete",
            "protocol_id": PROTOCOL_ID,
            "primary_protocol_id": PRIMARY_PROTOCOL_ID,
            "dataset": "THINGS-fMRI1 / OpenNeuro ds004192",
            "subject": SUBJECT,
            "test_images": TEST_IMAGES,
            "repeats_per_image": REPEATS,
            "response_target": "mean of 12 author ICA-denoised single-trial betas",
            "image_order": "ascending repeated-stimulus filename",
            "image_names": image_names,
            "image_relative_paths": [
                str(path.relative_to(data_root)).replace("\\", "/")
                for path in image_paths
            ],
            "image_sha256": hashes,
            "response_trial_indices_sha256": shared.arrays_sha256(trial_indices),
            "voxels": int(voxel_positions.size),
            "voxel_ids_sha256": shared.arrays_sha256(metadata["voxel_ids"]),
        },
    )
    print(f"Prepared {TEST_IMAGES} images x {REPEATS} repeats x {voxel_positions.size} voxels")


def extract_repeat_features(
    data_root: Path,
    output_dir: Path,
    batch_size: int,
    num_workers: int,
    force: bool,
) -> None:
    destination = feature_root(output_dir)
    manifest_path = destination / "manifest.json"
    expected = [
        destination / f"all_{name}_patch_pca.npy"
        for name in shared.LAYER_NAMES[:-1]
    ] + [destination / "all_final.npy"]
    if manifest_path.exists() and all(path.exists() for path in expected) and not force:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("status") == "complete":
            print(f"Valid repeated-test features found at {destination}; skipping")
            return

    principal.configure_shared()
    primary_features = shared.feature_root(output_dir)
    primary_manifest = json.loads(
        (primary_features / "manifest.json").read_text(encoding="utf-8")
    )
    if primary_manifest.get("status") != "complete":
        raise ValueError("Primary feature cache is not complete")
    _, _, image_paths = repeat_items_and_trials(data_root)
    pcas = {
        name: joblib.load(primary_features / "pca" / f"{name}.joblib")
        for name in shared.LAYER_NAMES[:-1]
    }

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, preprocess = clip.load(shared.MODEL_NAME, device=device)
    model.eval()
    extractor = tx.Extractor(model.visual, list(shared.MODULE_NAMES))
    patches = {
        name: np.empty(
            (TEST_IMAGES, shared.PATCH_COUNT, shared.PCA_COMPONENTS),
            dtype=np.float16,
        )
        for name in shared.LAYER_NAMES[:-1]
    }
    final_all = np.empty((TEST_IMAGES, 512), dtype=np.float32)
    cursor = 0
    with torch.inference_mode():
        for images in tqdm(
            shared.image_loader(image_paths, preprocess, batch_size, num_workers),
            desc="THINGS repeated-test CLIP",
            unit="batch",
        ):
            images = images.to(device, non_blocking=True).to(model.dtype)
            tokens, final = patch_tokens(extractor, images)
            stop = cursor + images.shape[0]
            for name, values in tokens.items():
                flat = values.cpu().numpy().reshape(-1, values.shape[-1])
                reduced = pcas[name].transform(flat).reshape(
                    images.shape[0], shared.PATCH_COUNT, shared.PCA_COMPONENTS
                )
                patches[name][cursor:stop] = reduced.astype(np.float16)
            final_all[cursor:stop] = final.cpu().numpy().astype(np.float32)
            cursor = stop
    if cursor != TEST_IMAGES:
        raise ValueError(f"Extracted {cursor} images instead of {TEST_IMAGES}")
    destination.mkdir(parents=True, exist_ok=True)
    for name, values in patches.items():
        atomic_save_npy(destination / f"all_{name}_patch_pca.npy", values)
    atomic_save_npy(destination / "all_final.npy", final_all)
    write_json(
        manifest_path,
        {
            "status": "complete",
            "protocol_id": PROTOCOL_ID,
            "primary_protocol_id": PRIMARY_PROTOCOL_ID,
            "model": shared.MODEL_NAME,
            "test_images": TEST_IMAGES,
            "layers": list(shared.LAYER_NAMES[:-1]),
            "patch_grid": shared.PATCH_GRID,
            "pca_components_per_layer": shared.PCA_COMPONENTS,
            "pca_source": str(primary_features),
            "pca_fit_rows": "same 7,344 primary outer-training rows",
            "final_embedding_dimensions": 512,
        },
    )


def load_repeat_features(output_dir: Path) -> tuple[dict[str, np.ndarray], np.ndarray]:
    source = feature_root(output_dir)
    patches = {
        name: np.load(source / f"all_{name}_patch_pca.npy", mmap_mode="r")
        for name in shared.LAYER_NAMES[:-1]
    }
    final = np.asarray(np.load(source / "all_final.npy", mmap_mode="r"), dtype=np.float32)
    return patches, final


def summarize_repeat_metrics(
    prediction: np.ndarray,
    mean12: np.ndarray,
    by_session: np.ndarray,
    voxel_indices: np.ndarray,
    metadata: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray, dict]:
    correlation, r2 = vertex_metrics(mean12[:, voxel_indices], prediction)
    session_correlations = []
    session_r2 = []
    for session in range(REPEATS):
        local_correlation, local_r2 = vertex_metrics(
            by_session[session][:, voxel_indices], prediction
        )
        session_correlations.append(local_correlation)
        session_r2.append(local_r2)
    summary = shared.summarize_metrics(correlation, r2, voxel_indices, metadata)
    summary["mean_session_single_trial_correlation"] = float(
        np.nanmean(np.stack(session_correlations))
    )
    summary["mean_session_single_trial_r2"] = float(
        np.nanmean(np.stack(session_r2))
    )
    return correlation, r2, summary


def fit_global_repeat(
    data_root: Path,
    output_dir: Path,
    target_batch_size: int,
    alpha_batch_size: int,
    force: bool,
) -> None:
    destination = result_root(output_dir, "global_clip")
    summary_path = destination / "summary.json"
    if summary_path.exists() and not force:
        print(f"Completed repeated-test Global result found at {summary_path}; skipping")
        return
    principal.configure_shared()
    _, responses, metadata, _ = shared.load_prepared(data_root, output_dir)
    _, train_final = shared.load_features(output_dir)
    _, test_final = load_repeat_features(output_dir)
    outer_train = np.load(principal.prepared_root(output_dir) / "outer_train_indices.npy")
    mean12 = np.load(prepared_root(output_dir) / "responses_mean12.npy", mmap_mode="r")
    by_session = np.load(
        prepared_root(output_dir) / "responses_by_session.npy", mmap_mode="r"
    )
    destination.mkdir(parents=True, exist_ok=True)
    summaries = {}
    for hemisphere, name in shared.HEMISPHERE_NAMES.items():
        voxel_indices = np.flatnonzero(metadata["hemisphere"] == hemisphere)
        result = fit_source_equivalent_ridge(
            train_final[outer_train],
            np.asarray(responses[np.ix_(outer_train, voxel_indices)]),
            test_final,
            np.asarray(mean12[:, voxel_indices]),
            inner_seed=INNER_SEED,
            target_batch_size=target_batch_size,
            alpha_batch_size=alpha_batch_size,
        )
        correlation, r2, summary = summarize_repeat_metrics(
            result.prediction, mean12, by_session, voxel_indices, metadata
        )
        hemisphere_dir = destination / name
        hemisphere_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            hemisphere_dir / "metrics.npz",
            voxel_indices=voxel_indices,
            prediction=result.prediction,
            correlation=correlation.astype(np.float32),
            r2=r2.astype(np.float32),
            best_alphas=result.best_alphas,
        )
        summaries[name] = summary
    write_method_summary(summary_path, "global_clip", summaries)


def assignments_for_method(
    output_dir: Path, method: str, hemisphere_name: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    primary_method = "fixed_prf_center" if method == "fixed_prf_center" else "prf_routeclip"
    with np.load(
        shared.result_root(output_dir, primary_method) / hemisphere_name / "metrics.npz"
    ) as metrics:
        voxel_indices = np.asarray(metrics["voxel_indices"])
        template_weights = np.asarray(metrics["template_weights"])
        key = "measured_assignments" if method == "fixed_prf_center" else "learned_assignments"
        assignments = np.asarray(metrics[key])
    return voxel_indices, assignments, template_weights


def fit_routed_repeat(
    data_root: Path,
    output_dir: Path,
    method: str,
    image_batch_size: int,
    target_batch_size: int,
    alpha_batch_size: int,
    force: bool,
) -> None:
    destination = result_root(output_dir, method)
    summary_path = destination / "summary.json"
    if summary_path.exists() and not force:
        print(f"Completed repeated-test {METHODS[method]} result found; skipping")
        return
    principal.configure_shared()
    _, responses, metadata, _ = shared.load_prepared(data_root, output_dir)
    train_patches, train_final = shared.load_features(output_dir)
    test_patches, test_final = load_repeat_features(output_dir)
    outer_train = np.load(principal.prepared_root(output_dir) / "outer_train_indices.npy")
    mean12 = np.load(prepared_root(output_dir) / "responses_mean12.npy", mmap_mode="r")
    by_session = np.load(
        prepared_root(output_dir) / "responses_by_session.npy", mmap_mode="r"
    )
    destination.mkdir(parents=True, exist_ok=True)
    summaries = {}
    for _, name in shared.HEMISPHERE_NAMES.items():
        voxel_indices, assignments, template_weights = assignments_for_method(
            output_dir, method, name
        )
        local_responses = np.asarray(responses[:, voxel_indices])
        prediction = np.full((TEST_IMAGES, voxel_indices.size), np.nan, dtype=np.float64)
        best_alphas = np.full(voxel_indices.size, np.nan, dtype=np.float64)
        completed = np.zeros(shared.TEMPLATE_COUNT, dtype=bool)
        hemisphere_dir = destination / name
        hemisphere_dir.mkdir(parents=True, exist_ok=True)
        progress_path = hemisphere_dir / "progress.npz"
        if progress_path.exists() and not force:
            with np.load(progress_path) as progress:
                prediction = np.asarray(progress["prediction"])
                best_alphas = np.asarray(progress["best_alphas"])
                completed = np.asarray(progress["completed"])
        for template in range(shared.TEMPLATE_COUNT):
            local = np.flatnonzero(assignments == template)
            if completed[template]:
                continue
            print(f"{method}/{name} repeat refit {template + 1}/16: {local.size}")
            if local.size:
                train_features = pool_template_features(
                    train_patches,
                    train_final,
                    template_weights[template],
                    image_batch_size,
                )
                test_features = pool_template_features(
                    test_patches,
                    test_final,
                    template_weights[template],
                    image_batch_size,
                )
                result = fit_source_equivalent_ridge(
                    train_features[outer_train],
                    local_responses[np.ix_(outer_train, local)],
                    test_features,
                    np.asarray(mean12[:, voxel_indices[local]]),
                    inner_seed=INNER_SEED,
                    target_batch_size=target_batch_size,
                    alpha_batch_size=alpha_batch_size,
                )
                prediction[:, local] = result.prediction
                best_alphas[local] = result.best_alphas
                del train_features, test_features, result
            completed[template] = True
            save_npz_atomic(
                progress_path,
                prediction=prediction,
                best_alphas=best_alphas,
                completed=completed,
            )
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        if not np.isfinite(prediction).all():
            raise ValueError(f"Non-finite {method}/{name} repeat-test prediction")
        correlation, r2, summary = summarize_repeat_metrics(
            prediction, mean12, by_session, voxel_indices, metadata
        )
        np.savez_compressed(
            hemisphere_dir / "metrics.npz",
            voxel_indices=voxel_indices,
            prediction=prediction,
            correlation=correlation.astype(np.float32),
            r2=r2.astype(np.float32),
            best_alphas=best_alphas,
            assignments=assignments,
            template_weights=template_weights,
        )
        summaries[name] = summary
    write_method_summary(summary_path, method, summaries)


def write_method_summary(path: Path, method: str, summaries: dict) -> None:
    bilateral = shared.bilateral_summary(summaries)
    total = sum(summary["voxels"] for summary in summaries.values())
    for metric in ("mean_session_single_trial_correlation", "mean_session_single_trial_r2"):
        bilateral[metric] = float(
            sum(summary["voxels"] * summary[metric] for summary in summaries.values())
            / total
        )
    write_json(
        path,
        {
            "status": "complete",
            "protocol_id": PROTOCOL_ID,
            "primary_protocol_id": PRIMARY_PROTOCOL_ID,
            "method": method,
            "method_label": METHODS[method],
            "training_images": 7344,
            "test_images": TEST_IMAGES,
            "test_repeats_averaged": REPEATS,
            "training_source": "same primary outer-training rows only",
            "pca_and_route_source": "frozen primary benchmark artifacts",
            "hemispheres": summaries,
            "bilateral_voxel_weighted": bilateral,
        },
    )


def verify_repeat_results(output_dir: Path, bootstrap_samples: int, seed: int) -> dict:
    mean12 = np.asarray(
        np.load(prepared_root(output_dir) / "responses_mean12.npy"), dtype=np.float64
    )
    predictions = {}
    checks = {}
    reference_indices = None
    for method in METHODS:
        parts = []
        index_parts = []
        checks[method] = {}
        for _, name in shared.HEMISPHERE_NAMES.items():
            with np.load(result_root(output_dir, method) / name / "metrics.npz") as metrics:
                indices = np.asarray(metrics["voxel_indices"])
                prediction = np.asarray(metrics["prediction"], dtype=np.float64)
                saved_correlation = np.asarray(metrics["correlation"])
                saved_r2 = np.asarray(metrics["r2"])
            correlation, r2 = vertex_metrics(mean12[:, indices], prediction)
            np.testing.assert_allclose(correlation, saved_correlation, atol=2e-6)
            np.testing.assert_allclose(r2, saved_r2, atol=2e-6)
            checks[method][name] = {
                "voxels": int(indices.size),
                "mean_correlation": float(np.nanmean(correlation)),
                "mean_r2": float(np.nanmean(r2)),
                "metrics_recomputed": True,
            }
            parts.append(prediction)
            index_parts.append(indices)
        indices = np.concatenate(index_parts)
        order = np.argsort(indices)
        indices = indices[order]
        if reference_indices is None:
            reference_indices = indices
        else:
            np.testing.assert_array_equal(indices, reference_indices)
        predictions[method] = np.concatenate(parts, axis=1)[:, order]

    point = {
        method: float(np.nanmean(vertex_metrics(mean12[:, reference_indices], pred)[0]))
        for method, pred in predictions.items()
    }
    comparisons = {
        "fixed_minus_global": ("fixed_prf_center", "global_clip"),
        "adaptive_minus_fixed": ("prf_routeclip", "fixed_prf_center"),
        "adaptive_minus_global": ("prf_routeclip", "global_clip"),
    }
    rng = np.random.RandomState(seed)
    bootstrap = {name: np.empty(bootstrap_samples, dtype=np.float32) for name in comparisons}
    y_true = mean12[:, reference_indices]
    for iteration in range(bootstrap_samples):
        sample = rng.randint(0, TEST_IMAGES, size=TEST_IMAGES)
        sampled = {
            method: float(
                np.nanmean(vertex_metrics(y_true[sample], prediction[sample])[0])
            )
            for method, prediction in predictions.items()
        }
        for name, (current, reference) in comparisons.items():
            bootstrap[name][iteration] = sampled[current] - sampled[reference]
    destination = verification_root(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(destination / "image_bootstrap_deltas.npz", **bootstrap)
    comparison_summary = {}
    for name, (current, reference) in comparisons.items():
        values = bootstrap[name]
        comparison_summary[name] = {
            "point_delta_correlation": float(point[current] - point[reference]),
            "image_bootstrap_95_ci": [
                float(np.percentile(values, 2.5)),
                float(np.percentile(values, 97.5)),
            ],
            "bootstrap_probability_positive": float(np.mean(values > 0)),
        }
    report = {
        "status": "verified",
        "protocol_id": PROTOCOL_ID,
        "test_images": TEST_IMAGES,
        "repeats_averaged": REPEATS,
        "voxels": int(reference_indices.size),
        "point_mean_correlation": point,
        "comparisons": comparison_summary,
        "bootstrap": {"samples": bootstrap_samples, "seed": seed, "unit": "test image"},
        "artifact_checks": checks,
    }
    write_json(destination / "verification.json", report)
    print(json.dumps(report["comparisons"], indent=2))
    return report


def build_parser() -> argparse.ArgumentParser:
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=("prepare", "extract", "global", "fixed", "adaptive", "verify", "run"),
    )
    parser.add_argument("--data-root", type=Path, default=root / "things-fmri1-ds004192")
    parser.add_argument("--output-dir", type=Path, default=root / "clip2brain_results")
    parser.add_argument(
        "--subject", choices=("sub-01", "sub-02", "sub-03"), default="sub-01"
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--image-batch-size", type=int, default=1000)
    parser.add_argument("--target-batch-size", type=int, default=16)
    parser.add_argument("--alpha-batch-size", type=int, default=1)
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    configure_subject(args.subject)
    data_root = args.data_root.resolve()
    output_dir = args.output_dir.resolve()
    if args.command in ("prepare", "run"):
        prepare_repeat_test(data_root, output_dir, args.force)
    if args.command in ("extract", "run"):
        extract_repeat_features(
            data_root, output_dir, args.batch_size, args.num_workers, args.force
        )
    if args.command in ("global", "run"):
        fit_global_repeat(
            data_root,
            output_dir,
            args.target_batch_size,
            args.alpha_batch_size,
            args.force,
        )
    routed_kwargs = {
        "data_root": data_root,
        "output_dir": output_dir,
        "image_batch_size": args.image_batch_size,
        "target_batch_size": args.target_batch_size,
        "alpha_batch_size": args.alpha_batch_size,
        "force": args.force,
    }
    if args.command in ("fixed", "run"):
        fit_routed_repeat(method="fixed_prf_center", **routed_kwargs)
    if args.command in ("adaptive", "run"):
        fit_routed_repeat(method="prf_routeclip", **routed_kwargs)
    if args.command in ("verify", "run"):
        verify_repeat_results(output_dir, args.bootstrap_samples, args.seed)


if __name__ == "__main__":
    main()
