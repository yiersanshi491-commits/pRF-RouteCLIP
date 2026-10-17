"""Run pRF structural models under the frozen benchmark-v2 protocol."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.cluster import KMeans
from sklearn.model_selection import ShuffleSplit

from benchmark_v2 import (
    INNER_SEED,
    OUTER_SEED,
    PROTOCOL_ID,
    fit_source_equivalent_ridge,
    source_order,
)
from reproduce_algonauts import atomic_save_npy, load_fmri, write_json
from reproduce_clip2brain_source import ROI_NAMES, reliable_visual_mask
from reproduce_learned_spatial_assignment import (
    generic_grid_template_weights,
    pool_template_features,
)
from reproduce_prf_patch import LAYER_NAMES, gaussian_patch_weights
from reproduce_roi_banded import feature_root


TEMPLATE_COUNT = 16
CLUSTER_SEED = 42
ADAPTIVE_SELECTION_SIZE = 0.15


def save_npz_atomic(path: Path, **arrays: np.ndarray) -> None:
    """Write a compressed NumPy archive without exposing a partial file."""
    temporary = path.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, **arrays)
    temporary.replace(path)


def build_center_template_bank(
    prf_path: Path,
    prf_r2_threshold: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    with np.load(prf_path) as archive:
        prf = {name: np.asarray(archive[name]) for name in archive.files}
    reliable, visual_roi = reliable_visual_mask(prf_path, prf_r2_threshold)
    fixed_size = float(np.median(prf["size"][reliable]))
    weights = gaussian_patch_weights(
        prf,
        pooling_mode="center_only",
        fixed_size=fixed_size,
    )
    kmeans = KMeans(
        n_clusters=TEMPLATE_COUNT,
        random_state=CLUSTER_SEED,
        n_init=20,
        algorithm="lloyd",
    )
    assignments = kmeans.fit_predict(weights[reliable]).astype(np.int16)
    template_weights = np.maximum(kmeans.cluster_centers_, 0).astype(np.float32)
    template_weights /= template_weights.sum(axis=1, keepdims=True)
    return reliable, visual_roi, assignments, template_weights, fixed_size


def load_ordered_features(
    output_dir: Path,
    subject: int,
) -> tuple[dict[str, np.ndarray], np.ndarray, dict]:
    patch_root = (
        output_dir
        / "features"
        / "vit_b32_patch_pca_benchmark_v2"
        / f"subj{subject:02d}"
    )
    patch_manifest = json.loads(
        (patch_root / "manifest.json").read_text(encoding="utf-8")
    )
    if patch_manifest["protocol_id"] != PROTOCOL_ID:
        raise ValueError("Patch features use the wrong benchmark protocol")
    patch_arrays = {
        name: np.load(patch_root / f"all_{name}_patch_pca.npy", mmap_mode="r")
        for name in LAYER_NAMES[:-1]
    }

    final_root = feature_root(output_dir, subject)
    final_manifest = json.loads(
        (final_root / "manifest.json").read_text(encoding="utf-8")
    )
    final_raw = np.concatenate(
        [
            np.load(final_root / "train_final.npy", mmap_mode="r"),
            np.load(final_root / "test_final.npy", mmap_mode="r"),
        ],
        axis=0,
    )
    final_ids = np.asarray(
        final_manifest["train_nsd_ids"] + final_manifest["test_nsd_ids"],
        dtype=np.int32,
    )
    order = source_order(final_ids)
    ordered_ids = final_ids[order]
    if ordered_ids.tolist() != patch_manifest["nsd_ids"]:
        raise ValueError("Patch/final ordered NSD IDs differ")
    final = np.asarray(final_raw[order], dtype=np.float32)
    return patch_arrays, final, patch_manifest


def load_ordered_responses(
    workspace: Path,
    output_dir: Path,
    subject: int,
    hemisphere: str,
    reliable: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    reliable_vertices = np.flatnonzero(reliable)
    train_fmri, test_fmri, noise_ceiling = load_fmri(
        workspace, subject, hemisphere
    )
    responses_raw = np.empty(
        (train_fmri.shape[0] + test_fmri.shape[0], reliable_vertices.size),
        dtype=np.float32,
    )
    responses_raw[: train_fmri.shape[0]] = train_fmri[:, reliable_vertices]
    responses_raw[train_fmri.shape[0] :] = test_fmri[:, reliable_vertices]
    source_indices = np.load(
        output_dir
        / "features"
        / "vit_b32_patch_pca_benchmark_v2"
        / f"subj{subject:02d}"
        / "source_order_indices.npy"
    )
    return responses_raw[source_indices], noise_ceiling, reliable_vertices


def adaptive_selection_split(outer_train: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Split only outer-training rows using the source validation convention."""
    local_fit, local_validation = next(
        ShuffleSplit(
            test_size=ADAPTIVE_SELECTION_SIZE,
            random_state=INNER_SEED,
        ).split(np.arange(outer_train.size))
    )
    return outer_train[local_fit], outer_train[local_validation]


def fit_fixed_subject(
    workspace: Path,
    output_dir: Path,
    subject: int,
    prf_r2_threshold: float,
    image_batch_size: int,
    target_batch_size: int,
    alpha_batch_size: int,
    force: bool,
) -> None:
    destination = (
        output_dir
        / "encoding"
        / "benchmark_v2_vit_b32_prf_center_fixed"
        / f"subj{subject:02d}"
    )
    summary_path = destination / "summary.json"
    if summary_path.exists() and not force:
        print(f"Completed result found at {summary_path}; use --force to rerun")
        return

    patch_arrays, final, manifest = load_ordered_features(output_dir, subject)
    outer_train = np.load(
        output_dir
        / "features"
        / "vit_b32_patch_pca_benchmark_v2"
        / f"subj{subject:02d}"
        / "outer_train_indices.npy"
    )
    heldout = np.load(
        output_dir
        / "features"
        / "vit_b32_patch_pca_benchmark_v2"
        / f"subj{subject:02d}"
        / "heldout_indices.npy"
    )
    ordered_ids = np.asarray(manifest["nsd_ids"], dtype=np.int32)
    destination.mkdir(parents=True, exist_ok=True)
    atomic_save_npy(destination / "outer_train_indices.npy", outer_train)
    atomic_save_npy(destination / "heldout_indices.npy", heldout)
    atomic_save_npy(destination / "heldout_nsd_ids.npy", ordered_ids[heldout])

    summaries = {}
    for hemisphere in ("lh", "rh"):
        prf_path = (
            workspace
            / "nsd_prf"
            / f"subj{subject:02d}"
            / "processed"
            / f"{hemisphere}_prf_challenge.npz"
        )
        reliable, visual_roi, assignments, template_weights, fixed_size = (
            build_center_template_bank(prf_path, prf_r2_threshold)
        )
        responses, noise_ceiling, reliable_vertices = load_ordered_responses(
            workspace, output_dir, subject, hemisphere, reliable
        )
        hemisphere_dir = destination / hemisphere
        hemisphere_dir.mkdir(parents=True, exist_ok=True)
        progress_path = hemisphere_dir / "refit_progress.npz"
        if progress_path.exists() and not force:
            with np.load(progress_path) as progress:
                correlation = np.asarray(progress["correlation"], dtype=np.float32)
                r2 = np.asarray(progress["r2"], dtype=np.float32)
                best_alphas = np.asarray(progress["best_alphas"], dtype=np.float64)
                vertex_templates = np.asarray(
                    progress["vertex_templates"], dtype=np.int16
                )
                completed = np.asarray(progress["completed"], dtype=bool)
            print(
                f"subj{subject:02d} {hemisphere}: resuming "
                f"{int(completed.sum())}/{TEMPLATE_COUNT} fixed refits"
            )
        else:
            correlation = np.full(reliable.size, np.nan, dtype=np.float32)
            r2 = np.full(reliable.size, np.nan, dtype=np.float32)
            best_alphas = np.full(reliable.size, np.nan, dtype=np.float64)
            vertex_templates = np.full(reliable.size, -1, dtype=np.int16)
            completed = np.zeros(TEMPLATE_COUNT, dtype=bool)
        vertex_templates[reliable_vertices] = assignments
        for template in range(TEMPLATE_COUNT):
            local_positions = np.flatnonzero(assignments == template)
            vertices = reliable_vertices[local_positions]
            if completed[template]:
                continue
            print(
                f"subj{subject:02d} {hemisphere} fixed template "
                f"{template + 1}/{TEMPLATE_COUNT}: {vertices.size} vertices"
            )
            x_all = pool_template_features(
                patch_arrays,
                final,
                template_weights[template],
                image_batch_size,
            )
            result = fit_source_equivalent_ridge(
                x_all[outer_train],
                responses[np.ix_(outer_train, local_positions)],
                x_all[heldout],
                responses[np.ix_(heldout, local_positions)],
                inner_seed=INNER_SEED,
                target_batch_size=target_batch_size,
                alpha_batch_size=alpha_batch_size,
            )
            correlation[vertices] = result.correlation.astype(np.float32)
            r2[vertices] = result.r2.astype(np.float32)
            best_alphas[vertices] = result.best_alphas
            completed[template] = True
            save_npz_atomic(
                progress_path,
                correlation=correlation,
                r2=r2,
                best_alphas=best_alphas,
                vertex_templates=vertex_templates,
                completed=completed,
            )
            del x_all, result
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        template_summary = {}
        for template in range(TEMPLATE_COUNT):
            vertices = reliable_vertices[assignments == template]
            template_summary[f"template_{template:02d}"] = {
                "vertices": int(vertices.size),
                "mean_correlation": float(np.mean(correlation[vertices])),
                "mean_r2": float(np.mean(r2[vertices])),
            }
        np.savez_compressed(
            hemisphere_dir / "metrics.npz",
            correlation=correlation,
            r2=r2,
            best_alphas=best_alphas,
            reliable_mask=reliable,
            visual_roi=visual_roi,
            noise_ceiling=np.asarray(noise_ceiling, dtype=np.float32),
            vertex_templates=vertex_templates,
            template_weights=template_weights,
        )
        roi_summary = {}
        for label, name in ROI_NAMES.items():
            mask = reliable & (visual_roi == label)
            roi_summary[name] = {
                "vertices": int(mask.sum()),
                "mean_correlation": float(np.mean(correlation[mask])),
                "mean_r2": float(np.mean(r2[mask])),
            }
        summaries[hemisphere] = {
            "reliable_visual_vertices": int(reliable.sum()),
            "mean_correlation_reliable_visual": float(
                np.mean(correlation[reliable])
            ),
            "mean_r2_reliable_visual": float(np.mean(r2[reliable])),
            "fixed_size_degrees": fixed_size,
            "roi_summary": roi_summary,
            "template_summary": template_summary,
        }
        del responses
        gc.collect()

    total_vertices = sum(
        values["reliable_visual_vertices"] for values in summaries.values()
    )
    bilateral = {}
    for metric in ("correlation", "r2"):
        bilateral[metric] = float(
            sum(
                values["reliable_visual_vertices"]
                * values[f"mean_{metric}_reliable_visual"]
                for values in summaries.values()
            )
            / total_vertices
        )
    summary = {
        "status": "complete",
        "subject": subject,
        "model": "ViT-B/32",
        "method": "fixed_pRF_center_local_global_CLIP",
        "protocol_id": PROTOCOL_ID,
        "sample_order": "ascending_nsd_id",
        "outer_seed": OUTER_SEED,
        "outer_train_samples": int(outer_train.size),
        "heldout_samples": int(heldout.size),
        "patch_layers": list(LAYER_NAMES[:-1]),
        "pca_components_per_layer": 64,
        "final_embedding_dimensions": int(final.shape[1]),
        "total_features_per_template": 4 * 64 + int(final.shape[1]),
        "templates_per_hemisphere": TEMPLATE_COUNT,
        "cluster_seed": CLUSTER_SEED,
        "prf_r2_threshold": prf_r2_threshold,
        "ridge": "source-equivalent Clip2Brain float64 ridge",
        "hemispheres": summaries,
        "bilateral_vertex_weighted": bilateral,
    }
    write_json(summary_path, summary)
    print(json.dumps(bilateral, indent=2))


def fit_adaptive_subject(
    workspace: Path,
    output_dir: Path,
    subject: int,
    prf_r2_threshold: float,
    image_batch_size: int,
    target_batch_size: int,
    alpha_batch_size: int,
    force: bool,
    candidate_bank: str = "prf",
) -> None:
    """Learn vertex routing within outer-training, then refit on all training rows."""
    method_root = {
        "prf": "benchmark_v2_vit_b32_prf_adaptive",
        "generic": "benchmark_v2_vit_b32_generic_grid_adaptive",
    }[candidate_bank]
    destination = output_dir / "encoding" / method_root / f"subj{subject:02d}"
    summary_path = destination / "summary.json"
    if summary_path.exists() and not force:
        print(f"Completed result found at {summary_path}; use --force to rerun")
        return

    patch_arrays, final, manifest = load_ordered_features(output_dir, subject)
    feature_dir = (
        output_dir
        / "features"
        / "vit_b32_patch_pca_benchmark_v2"
        / f"subj{subject:02d}"
    )
    outer_train = np.load(feature_dir / "outer_train_indices.npy")
    heldout = np.load(feature_dir / "heldout_indices.npy")
    inner_fit, inner_validation = adaptive_selection_split(outer_train)
    ordered_ids = np.asarray(manifest["nsd_ids"], dtype=np.int32)
    destination.mkdir(parents=True, exist_ok=True)
    for name, values in (
        ("outer_train_indices.npy", outer_train),
        ("heldout_indices.npy", heldout),
        ("heldout_nsd_ids.npy", ordered_ids[heldout]),
        ("inner_fit_indices.npy", inner_fit),
        ("inner_validation_indices.npy", inner_validation),
    ):
        atomic_save_npy(destination / name, values)

    fixed_root = (
        output_dir
        / "encoding"
        / "benchmark_v2_vit_b32_prf_center_fixed"
        / f"subj{subject:02d}"
    )
    fixed_summary_path = fixed_root / "summary.json"
    if not fixed_summary_path.exists():
        raise FileNotFoundError(
            "Run benchmark-v2 fixed pRF-center before adaptive routing: "
            f"{fixed_summary_path}"
        )

    summaries = {}
    for hemisphere in ("lh", "rh"):
        prf_path = (
            workspace
            / "nsd_prf"
            / f"subj{subject:02d}"
            / "processed"
            / f"{hemisphere}_prf_challenge.npz"
        )
        reliable, visual_roi, measured_assignments, template_weights, fixed_size = (
            build_center_template_bank(prf_path, prf_r2_threshold)
        )
        if candidate_bank == "generic":
            template_weights = generic_grid_template_weights(fixed_size)
        responses, noise_ceiling, reliable_vertices = load_ordered_responses(
            workspace, output_dir, subject, hemisphere, reliable
        )
        if candidate_bank == "prf":
            # Capacity matching requires the exact persisted Fixed bank.
            # Re-running KMeans can change a float32 center by one ULP.
            with np.load(fixed_root / hemisphere / "metrics.npz") as fixed:
                np.testing.assert_array_equal(fixed["reliable_mask"], reliable)
                template_weights = np.asarray(
                    fixed["template_weights"], dtype=np.float32
                ).copy()
                measured_assignments = np.asarray(
                    fixed["vertex_templates"][reliable_vertices], dtype=np.int16
                ).copy()

        hemisphere_dir = destination / hemisphere
        hemisphere_dir.mkdir(parents=True, exist_ok=True)
        selection_progress_path = hemisphere_dir / "selection_progress.npz"
        if selection_progress_path.exists() and not force:
            with np.load(selection_progress_path) as progress:
                candidate_mse = np.asarray(
                    progress["candidate_mse"], dtype=np.float32
                )
                candidate_correlation = np.asarray(
                    progress["candidate_correlation"], dtype=np.float32
                )
                candidate_best_alphas = np.asarray(
                    progress["candidate_best_alphas"], dtype=np.float64
                )
                selection_completed = np.asarray(
                    progress["completed"], dtype=bool
                )
            expected_shape = (TEMPLATE_COUNT, reliable_vertices.size)
            if candidate_mse.shape != expected_shape:
                raise ValueError(f"{hemisphere}: selection checkpoint shape differs")
            print(
                f"subj{subject:02d} {hemisphere}: resuming "
                f"{int(selection_completed.sum())}/{TEMPLATE_COUNT} selections"
            )
        else:
            candidate_mse = np.full(
                (TEMPLATE_COUNT, reliable_vertices.size), np.nan, dtype=np.float32
            )
            candidate_correlation = np.full_like(candidate_mse, np.nan)
            candidate_best_alphas = np.full(
                candidate_mse.shape, np.nan, dtype=np.float64
            )
            selection_completed = np.zeros(TEMPLATE_COUNT, dtype=bool)
        for template in range(TEMPLATE_COUNT):
            if selection_completed[template]:
                continue
            print(
                f"subj{subject:02d} {hemisphere} adaptive selection "
                f"{template + 1}/{TEMPLATE_COUNT}"
            )
            x_all = pool_template_features(
                patch_arrays,
                final,
                template_weights[template],
                image_batch_size,
            )
            selection = fit_source_equivalent_ridge(
                x_all[inner_fit],
                responses[inner_fit],
                x_all[inner_validation],
                responses[inner_validation],
                inner_seed=INNER_SEED,
                target_batch_size=target_batch_size,
                alpha_batch_size=alpha_batch_size,
            )
            residual = responses[inner_validation] - selection.prediction
            candidate_mse[template] = np.mean(
                residual**2, axis=0, dtype=np.float64
            ).astype(np.float32)
            candidate_correlation[template] = selection.correlation.astype(
                np.float32
            )
            candidate_best_alphas[template] = selection.best_alphas
            selection_completed[template] = True
            save_npz_atomic(
                selection_progress_path,
                candidate_mse=candidate_mse,
                candidate_correlation=candidate_correlation,
                candidate_best_alphas=candidate_best_alphas,
                completed=selection_completed,
            )
            del x_all, selection, residual
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        learned_assignments = np.argmin(candidate_mse, axis=0).astype(np.int16)
        selected_validation_mse = np.take_along_axis(
            candidate_mse, learned_assignments[None], axis=0
        )[0]
        selected_validation_correlation = np.take_along_axis(
            candidate_correlation, learned_assignments[None], axis=0
        )[0]

        refit_progress_path = hemisphere_dir / "refit_progress.npz"
        if refit_progress_path.exists() and not force:
            with np.load(refit_progress_path) as progress:
                correlation = np.asarray(progress["correlation"], dtype=np.float32)
                r2 = np.asarray(progress["r2"], dtype=np.float32)
                best_alphas = np.asarray(progress["best_alphas"], dtype=np.float64)
                vertex_templates = np.asarray(
                    progress["vertex_templates"], dtype=np.int16
                )
                refit_completed = np.asarray(progress["completed"], dtype=bool)
            print(
                f"subj{subject:02d} {hemisphere}: resuming "
                f"{int(refit_completed.sum())}/{TEMPLATE_COUNT} refits"
            )
        else:
            correlation = np.full(reliable.size, np.nan, dtype=np.float32)
            r2 = np.full(reliable.size, np.nan, dtype=np.float32)
            best_alphas = np.full(reliable.size, np.nan, dtype=np.float64)
            vertex_templates = np.full(reliable.size, -1, dtype=np.int16)
            refit_completed = np.zeros(TEMPLATE_COUNT, dtype=bool)
        for template in range(TEMPLATE_COUNT):
            local_positions = np.flatnonzero(learned_assignments == template)
            vertices = reliable_vertices[local_positions]
            vertex_templates[vertices] = template
            if refit_completed[template]:
                continue
            if vertices.size == 0:
                refit_completed[template] = True
                continue
            print(
                f"subj{subject:02d} {hemisphere} adaptive refit "
                f"{template + 1}/{TEMPLATE_COUNT}: {vertices.size} vertices"
            )
            x_all = pool_template_features(
                patch_arrays,
                final,
                template_weights[template],
                image_batch_size,
            )
            result = fit_source_equivalent_ridge(
                x_all[outer_train],
                responses[np.ix_(outer_train, local_positions)],
                x_all[heldout],
                responses[np.ix_(heldout, local_positions)],
                inner_seed=INNER_SEED,
                target_batch_size=target_batch_size,
                alpha_batch_size=alpha_batch_size,
            )
            correlation[vertices] = result.correlation.astype(np.float32)
            r2[vertices] = result.r2.astype(np.float32)
            best_alphas[vertices] = result.best_alphas
            refit_completed[template] = True
            save_npz_atomic(
                refit_progress_path,
                correlation=correlation,
                r2=r2,
                best_alphas=best_alphas,
                vertex_templates=vertex_templates,
                completed=refit_completed,
            )
            del x_all, result
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        fixed_metrics_path = fixed_root / hemisphere / "metrics.npz"
        with np.load(fixed_metrics_path) as fixed_metrics:
            fixed_correlation = np.asarray(
                fixed_metrics["correlation"], dtype=np.float32
            )
            fixed_r2 = np.asarray(fixed_metrics["r2"], dtype=np.float32)
            if not np.array_equal(fixed_metrics["reliable_mask"], reliable):
                raise ValueError(f"{hemisphere}: adaptive/fixed reliable masks differ")
            if candidate_bank == "prf":
                np.testing.assert_array_equal(
                    fixed_metrics["template_weights"], template_weights
                )

        template_summary = {}
        for template in range(TEMPLATE_COUNT):
            vertices = reliable_vertices[learned_assignments == template]
            template_summary[f"template_{template:02d}"] = {
                "vertices": int(vertices.size),
                **(
                    {
                        "mean_correlation": float(np.mean(correlation[vertices])),
                        "mean_r2": float(np.mean(r2[vertices])),
                    }
                    if vertices.size
                    else {}
                ),
            }
        measured_full = np.full(reliable.size, -1, dtype=np.int16)
        measured_full[reliable_vertices] = measured_assignments
        np.savez_compressed(
            hemisphere_dir / "metrics.npz",
            correlation=correlation,
            r2=r2,
            best_alphas=best_alphas,
            reliable_mask=reliable,
            visual_roi=visual_roi,
            noise_ceiling=np.asarray(noise_ceiling, dtype=np.float32),
            learned_vertex_templates=vertex_templates,
            measured_vertex_templates=measured_full,
            template_weights=template_weights,
            candidate_validation_mse=candidate_mse,
            candidate_validation_correlation=candidate_correlation,
            candidate_best_alphas=candidate_best_alphas,
            selected_validation_mse=selected_validation_mse,
            selected_validation_correlation=selected_validation_correlation,
        )

        roi_summary = {}
        for label, name in ROI_NAMES.items():
            mask = reliable & (visual_roi == label)
            roi_summary[name] = {
                "vertices": int(mask.sum()),
                "mean_correlation": float(np.mean(correlation[mask])),
                "mean_r2": float(np.mean(r2[mask])),
                "adaptive_minus_fixed_correlation": float(
                    np.mean(correlation[mask] - fixed_correlation[mask])
                ),
                "adaptive_minus_fixed_r2": float(
                    np.mean(r2[mask] - fixed_r2[mask])
                ),
            }
        summaries[hemisphere] = {
            "reliable_visual_vertices": int(reliable.sum()),
            "mean_correlation_reliable_visual": float(
                np.mean(correlation[reliable])
            ),
            "mean_r2_reliable_visual": float(np.mean(r2[reliable])),
            "fixed_mean_correlation_reliable_visual": float(
                np.mean(fixed_correlation[reliable])
            ),
            "fixed_mean_r2_reliable_visual": float(
                np.mean(fixed_r2[reliable])
            ),
            "adaptive_minus_fixed_correlation": float(
                np.mean(correlation[reliable] - fixed_correlation[reliable])
            ),
            "adaptive_minus_fixed_r2": float(
                np.mean(r2[reliable] - fixed_r2[reliable])
            ),
            "measured_assignment_exact_agreement": float(
                np.mean(learned_assignments == measured_assignments)
            ) if candidate_bank == "prf" else None,
            "mean_selected_inner_validation_correlation": float(
                np.mean(selected_validation_correlation)
            ),
            "mean_selected_inner_validation_mse": float(
                np.mean(selected_validation_mse)
            ),
            "fixed_size_degrees": fixed_size,
            "roi_summary": roi_summary,
            "template_summary": template_summary,
        }
        del responses, candidate_mse, candidate_correlation
        del candidate_best_alphas, fixed_correlation, fixed_r2
        gc.collect()

    total_vertices = sum(
        values["reliable_visual_vertices"] for values in summaries.values()
    )
    bilateral = {}
    for metric in ("correlation", "r2"):
        adaptive_value = sum(
            values["reliable_visual_vertices"]
            * values[f"mean_{metric}_reliable_visual"]
            for values in summaries.values()
        ) / total_vertices
        fixed_value = sum(
            values["reliable_visual_vertices"]
            * values[f"fixed_mean_{metric}_reliable_visual"]
            for values in summaries.values()
        ) / total_vertices
        bilateral[metric] = float(adaptive_value)
        bilateral[f"fixed_{metric}"] = float(fixed_value)
        bilateral[f"adaptive_minus_fixed_{metric}"] = float(
            adaptive_value - fixed_value
        )
    summary = {
        "status": "complete",
        "subject": subject,
        "model": "ViT-B/32",
        "method": {
            "prf": "pRF_informed_adaptive_local_global_CLIP",
            "generic": "generic_grid_adaptive_local_global_CLIP",
        }[candidate_bank],
        "protocol_id": PROTOCOL_ID,
        "sample_order": "ascending_nsd_id",
        "outer_seed": OUTER_SEED,
        "outer_train_samples": int(outer_train.size),
        "heldout_samples": int(heldout.size),
        "adaptive_selection": {
            "source": "outer-training fMRI only",
            "fit_samples": int(inner_fit.size),
            "validation_samples": int(inner_validation.size),
            "validation_fraction": ADAPTIVE_SELECTION_SIZE,
            "seed": INNER_SEED,
            "metric": "per-vertex mean squared error",
            "candidate_feature_fit": "source-equivalent Clip2Brain ridge",
        },
        "patch_layers": list(LAYER_NAMES[:-1]),
        "pca_components_per_layer": 64,
        "final_embedding_dimensions": int(final.shape[1]),
        "total_features_per_template": 4 * 64 + int(final.shape[1]),
        "templates_per_hemisphere": TEMPLATE_COUNT,
        "candidate_template_source": {
            "prf": "fixed pRF-center K=16 bank",
            "generic": "generic 4x4 uniformly spaced Gaussian-center bank",
        }[candidate_bank],
        "cluster_seed": CLUSTER_SEED,
        "prf_r2_threshold": prf_r2_threshold,
        "final_ridge": "source-equivalent Clip2Brain float64 ridge",
        "hemispheres": summaries,
        "bilateral_vertex_weighted": bilateral,
    }
    write_json(summary_path, summary)
    print(json.dumps(bilateral, indent=2))


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("fixed", "adaptive", "generic"))
    parser.add_argument("--workspace", type=Path, default=root)
    parser.add_argument(
        "--output-dir", type=Path, default=root / "clip2brain_results"
    )
    parser.add_argument("--subject", type=int, default=1)
    parser.add_argument("--prf-r2-threshold", type=float, default=10.0)
    parser.add_argument("--image-batch-size", type=int, default=1000)
    parser.add_argument("--target-batch-size", type=int, default=64)
    parser.add_argument("--alpha-batch-size", type=int, default=1)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    runner = fit_fixed_subject if args.command == "fixed" else fit_adaptive_subject
    runner_kwargs = dict(
        workspace=args.workspace.resolve(),
        output_dir=args.output_dir.resolve(),
        subject=args.subject,
        prf_r2_threshold=args.prf_r2_threshold,
        image_batch_size=args.image_batch_size,
        target_batch_size=args.target_batch_size,
        alpha_batch_size=args.alpha_batch_size,
        force=args.force,
    )
    if args.command != "fixed":
        runner_kwargs["candidate_bank"] = (
            "generic" if args.command == "generic" else "prf"
        )
    runner(**runner_kwargs)


if __name__ == "__main__":
    main()
