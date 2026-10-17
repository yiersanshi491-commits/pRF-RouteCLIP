"""Learn vertex-to-spatial-template assignments from training fMRI only.

The candidate-model selection follows the official fwRF algorithmic protocol:
build a spatial model space, fit feature weights for every candidate, and select
one candidate per vertex on an inner validation set. The original Python 2
Theano implementation is not copied because its repository declares no license.
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import numpy as np
import torch
from himalaya.backend import set_backend
from himalaya.ridge import RidgeCV
from sklearn.model_selection import KFold, train_test_split

from reproduce_algonauts import (
    atomic_save_npy,
    fit_hemisphere as fit_ridge_hemisphere,
    load_fmri,
    to_numpy,
    vertex_metrics,
    write_json,
)
from reproduce_prf_patch import (
    LAYER_NAMES,
    STIMULUS_DEGREES,
    evaluation_split,
    patch_centers,
    patch_feature_root,
)
from reproduce_roi_banded import feature_root


METHOD = "matched_template_bank_training_learned_vertex_assignment"
SOURCE_REPOSITORY = "https://github.com/styvesg/fwrf"
SOURCE_FILE = "https://github.com/styvesg/fwrf/blob/master/src/fwrf.py"
VISUAL_ROI_NAMES = {
    1: "V1v",
    2: "V1d",
    3: "V2v",
    4: "V2d",
    5: "V3v",
    6: "V3d",
    7: "hV4",
}


def generic_grid_template_weights(
    fixed_size_degrees: float,
    candidate_grid: int = 4,
    patch_grid: int = 7,
) -> np.ndarray:
    patch_xy = patch_centers(patch_grid)
    axis = np.linspace(
        float(patch_xy[:, 0].min()),
        float(patch_xy[:, 0].max()),
        candidate_grid,
        dtype=np.float32,
    )
    candidate_x, candidate_y = np.meshgrid(axis, axis[::-1])
    candidate_xy = np.column_stack(
        [candidate_x.reshape(-1), candidate_y.reshape(-1)]
    ).astype(np.float32)
    patch_width = STIMULUS_DEGREES / patch_grid
    effective_sigma = np.sqrt(fixed_size_degrees**2 + patch_width**2 / 12)
    squared_distance = np.sum(
        (candidate_xy[:, None, :] - patch_xy[None, :, :]) ** 2, axis=2
    )
    logits = -squared_distance / (2 * effective_sigma**2)
    logits -= logits.max(axis=1, keepdims=True)
    weights = np.exp(logits)
    weights /= weights.sum(axis=1, keepdims=True)
    return weights.astype(np.float32)


def pool_template_features(
    patch_arrays: dict[str, np.ndarray],
    final_all: np.ndarray,
    template_weights: np.ndarray,
    image_batch_size: int,
) -> np.ndarray:
    pooled_groups = []
    for name in LAYER_NAMES[:-1]:
        patch_array = patch_arrays[name]
        pooled = np.empty(
            (patch_array.shape[0], patch_array.shape[2]), dtype=np.float32
        )
        for start in range(0, patch_array.shape[0], image_batch_size):
            stop = min(start + image_batch_size, patch_array.shape[0])
            values = np.asarray(patch_array[start:stop], dtype=np.float32)
            pooled[start:stop] = np.einsum(
                "npd,p->nd", values, template_weights, optimize=True
            )
            del values
        pooled_groups.append(pooled)
    return np.concatenate(pooled_groups + [final_all], axis=1).astype(
        np.float32, copy=False
    )


def fit_candidate_selection(
    x_fit: np.ndarray,
    x_validation: np.ndarray,
    y_fit: np.ndarray,
    y_validation: np.ndarray,
    alphas: np.ndarray,
    folds: int,
    target_batch_size: int,
    alpha_batch_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    backend_name = "torch_cuda" if torch.cuda.is_available() else "numpy"
    set_backend(backend_name)
    model = RidgeCV(
        alphas=alphas,
        fit_intercept=True,
        cv=KFold(n_splits=folds, shuffle=False),
        Y_in_cpu=False,
        solver_params={
            "n_targets_batch": target_batch_size,
            "n_targets_batch_refit": target_batch_size,
            "n_alphas_batch": alpha_batch_size,
        },
    )
    model.fit(x_fit, y_fit)
    prediction = to_numpy(model.predict(x_validation)).astype(np.float32, copy=False)
    validation_mse = np.mean(
        (y_validation - prediction) ** 2, axis=0, dtype=np.float64
    ).astype(np.float32)
    validation_correlation, _ = vertex_metrics(y_validation, prediction)
    best_alphas = to_numpy(model.best_alphas_).astype(np.float32, copy=False)
    del model, prediction
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return validation_mse, validation_correlation, best_alphas


def reference_metrics(
    output_dir: Path,
    subject: int,
    hemisphere: str,
    reliable: np.ndarray,
) -> dict[str, dict[str, np.ndarray | float]]:
    subject_name = f"subj{subject:02d}"
    roots = {
        "raw_final": "vit_b32_raw_final_prf_eval",
        "unstructured": "vit_b32_multilayer_unstructured_prf_eval",
        "uniform": "vit_b32_patch_uniform",
        "shuffled": "vit_b32_prf_patch_shuffled",
        "prf_center": "vit_b32_prf_patch_center_only",
    }
    references = {}
    for name, root in roots.items():
        metrics = np.load(
            output_dir / "encoding" / root / subject_name / hemisphere / "metrics.npz"
        )
        correlation = np.asarray(metrics["correlation"], dtype=np.float32)
        r2 = np.asarray(metrics["r2"], dtype=np.float32)
        references[name] = {
            "correlation": correlation,
            "r2": r2,
            "mean_correlation": float(np.nanmean(correlation[reliable])),
            "mean_r2": float(np.nanmean(r2[reliable])),
        }
    return references


def fit_subject(
    workspace: Path,
    output_dir: Path,
    subject: int,
    seed: int,
    test_size: float,
    inner_seed: int,
    inner_validation_size: float,
    selection_folds: int,
    selection_n_alphas: int,
    final_folds: int,
    final_n_alphas: int,
    target_batch_size: int,
    alpha_batch_size: int,
    image_batch_size: int,
    force: bool,
    refit_only: bool,
    candidate_bank: str,
) -> None:
    subject_name = f"subj{subject:02d}"
    method_slug = {
        "prf_matched": "vit_b32_learned_spatial_assignment",
        "generic_grid": "vit_b32_generic_grid_learned_spatial_assignment",
    }[candidate_bank]
    destination = output_dir / "encoding" / method_slug / subject_name
    summary_path = destination / "summary.json"
    if summary_path.exists() and not force and not refit_only:
        existing = json.loads(summary_path.read_text(encoding="utf-8"))
        if existing.get("status") == "complete":
            print(f"Valid completed result found at {summary_path}; use --force to rerun")
            return

    patch_source = patch_feature_root(output_dir, subject, seed)
    patch_manifest = json.loads(
        (patch_source / "manifest.json").read_text(encoding="utf-8")
    )
    patch_arrays = {
        name: np.load(patch_source / f"all_{name}_patch_pca.npy", mmap_mode="r")
        for name in LAYER_NAMES[:-1]
    }
    final_source = feature_root(output_dir, subject)
    final_manifest = json.loads(
        (final_source / "manifest.json").read_text(encoding="utf-8")
    )
    final_all = np.concatenate(
        [
            np.load(final_source / "train_final.npy"),
            np.load(final_source / "test_final.npy"),
        ],
        axis=0,
    ).astype(np.float32)
    image_ids = np.asarray(
        final_manifest["train_nsd_ids"] + final_manifest["test_nsd_ids"],
        dtype=np.int32,
    )
    if patch_manifest["nsd_ids"] != image_ids.tolist():
        raise ValueError("Patch-token and final-feature image order differs")

    outer_train, heldout = evaluation_split(final_all.shape[0], test_size, seed)
    inner_fit, inner_validation = train_test_split(
        outer_train,
        test_size=inner_validation_size,
        random_state=inner_seed,
    )
    destination.mkdir(parents=True, exist_ok=True)
    atomic_save_npy(destination / "outer_train_indices.npy", outer_train)
    atomic_save_npy(destination / "heldout_indices.npy", heldout)
    atomic_save_npy(destination / "heldout_nsd_ids.npy", image_ids[heldout])
    atomic_save_npy(destination / "inner_fit_indices.npy", inner_fit)
    atomic_save_npy(destination / "inner_validation_indices.npy", inner_validation)

    selection_alphas = np.logspace(
        -8, 10, selection_n_alphas, dtype=np.float32
    )
    final_alphas = np.logspace(-8, 10, final_n_alphas, dtype=np.float32)
    center_summary = json.loads(
        (
            output_dir
            / "encoding"
            / "vit_b32_prf_patch_center_only"
            / subject_name
            / "summary.json"
        ).read_text(encoding="utf-8")
    )
    summaries = {}
    for hemisphere in ("lh", "rh"):
        print(f"\nSelecting learned spatial assignments for {hemisphere}")
        measured_path = (
            output_dir
            / "encoding"
            / "vit_b32_prf_patch_center_only"
            / subject_name
            / hemisphere
            / "metrics.npz"
        )
        measured = np.load(measured_path)
        reliable = np.asarray(measured["reliable_mask"], dtype=bool)
        reliable_vertices = np.flatnonzero(reliable)
        measured_assignments = np.asarray(
            measured["vertex_templates"][reliable], dtype=np.int16
        )
        if candidate_bank == "prf_matched":
            template_weights = np.asarray(
                measured["template_weights"], dtype=np.float32
            )
            candidate_template_source = "the exact pRF-center K=16 template bank"
            fixed_size_degrees = center_summary["hemispheres"][hemisphere][
                "routing_parameters"
            ]["fixed_size_degrees"]
        else:
            fixed_size_degrees = center_summary["hemispheres"][hemisphere][
                "routing_parameters"
            ]["fixed_size_degrees"]
            template_weights = generic_grid_template_weights(fixed_size_degrees)
            candidate_template_source = (
                "generic 4x4 uniformly spaced Gaussian centers with matched fixed size"
            )
        template_count = int(template_weights.shape[0])
        train_fmri, test_fmri, noise_ceiling = load_fmri(
            workspace, subject, hemisphere
        )
        train_count = int(final_manifest["train_count"])
        test_count = int(final_manifest["test_count"])
        y_all = np.empty(
            (train_count + test_count, reliable_vertices.size), dtype=np.float32
        )
        y_all[:train_count] = train_fmri[:train_count, reliable_vertices]
        y_all[train_count:] = test_fmri[:test_count, reliable_vertices]

        existing_metrics_path = destination / hemisphere / "metrics.npz"
        if refit_only:
            if not existing_metrics_path.exists():
                raise FileNotFoundError(
                    f"Cannot refit without saved candidate selection: {existing_metrics_path}"
                )
            with np.load(existing_metrics_path) as existing:
                candidate_mse = np.asarray(
                    existing["candidate_validation_mse"], dtype=np.float32
                )
                candidate_correlation = np.asarray(
                    existing["candidate_validation_correlation"], dtype=np.float32
                )
                candidate_best_alphas = np.asarray(
                    existing["candidate_best_alphas"], dtype=np.float32
                )
            learned_assignments = np.argmin(candidate_mse, axis=0).astype(np.int16)
            print(f"{hemisphere}: reusing verified inner candidate scores")
        else:
            candidate_mse = np.empty(
                (template_count, reliable_vertices.size), dtype=np.float32
            )
            candidate_correlation = np.empty_like(candidate_mse)
            candidate_best_alphas = np.empty_like(candidate_mse)
            for template in range(template_count):
                print(
                    f"{hemisphere}: inner selection candidate "
                    f"{template + 1}/{template_count}"
                )
                x_all = pool_template_features(
                    patch_arrays,
                    final_all,
                    template_weights[template],
                    image_batch_size,
                )
                mse, correlation, best_alphas = fit_candidate_selection(
                    x_fit=x_all[inner_fit],
                    x_validation=x_all[inner_validation],
                    y_fit=y_all[inner_fit],
                    y_validation=y_all[inner_validation],
                    alphas=selection_alphas,
                    folds=selection_folds,
                    target_batch_size=target_batch_size,
                    alpha_batch_size=alpha_batch_size,
                )
                candidate_mse[template] = mse
                candidate_correlation[template] = correlation
                candidate_best_alphas[template] = best_alphas
                del x_all, mse, correlation, best_alphas
                gc.collect()
            learned_assignments = np.argmin(candidate_mse, axis=0).astype(np.int16)
        selected_validation_mse = np.take_along_axis(
            candidate_mse, learned_assignments[None], axis=0
        )[0]
        selected_validation_correlation = np.take_along_axis(
            candidate_correlation, learned_assignments[None], axis=0
        )[0]

        correlations = np.full(reliable.shape, np.nan, dtype=np.float32)
        r2_scores = np.full(reliable.shape, np.nan, dtype=np.float32)
        vertex_templates = np.full(reliable.shape, -1, dtype=np.int16)
        template_summaries = {}
        for template in range(template_count):
            local_positions = np.flatnonzero(learned_assignments == template)
            vertices = reliable_vertices[local_positions]
            vertex_templates[vertices] = template
            if vertices.size == 0:
                template_summaries[f"template_{template:02d}"] = {"vertices": 0}
                continue
            print(
                f"{hemisphere}: final refit template {template:02d}, "
                f"{vertices.size} selected vertices"
            )
            x_all = pool_template_features(
                patch_arrays,
                final_all,
                template_weights[template],
                image_batch_size,
            )
            template_destination = (
                destination / hemisphere / f"template_{template:02d}"
            )
            fit_ridge_hemisphere(
                x_train=x_all[outer_train],
                x_test=x_all[heldout],
                y_train=y_all[np.ix_(outer_train, local_positions)],
                y_test=y_all[np.ix_(heldout, local_positions)],
                noise_ceiling=noise_ceiling[vertices],
                alphas=final_alphas,
                folds=final_folds,
                target_batch_size=target_batch_size,
                alpha_batch_size=alpha_batch_size,
                output_path=template_destination,
                save_weights=True,
                save_predictions=False,
            )
            metrics = np.load(template_destination / "metrics.npz")
            correlations[vertices] = metrics["correlation"]
            r2_scores[vertices] = metrics["r2"]
            template_summaries[f"template_{template:02d}"] = {
                "vertices": int(vertices.size),
                "mean_correlation": float(np.nanmean(metrics["correlation"])),
                "mean_r2": float(np.nanmean(metrics["r2"])),
            }
            del x_all, metrics
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        hemisphere_destination = destination / hemisphere
        hemisphere_destination.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            hemisphere_destination / "metrics.npz",
            correlation=correlations,
            r2=r2_scores,
            noise_ceiling=np.asarray(noise_ceiling, dtype=np.float32),
            reliable_mask=reliable,
            learned_vertex_templates=vertex_templates,
            vertex_templates=vertex_templates,
            measured_vertex_templates=np.asarray(
                measured["vertex_templates"], dtype=np.int16
            ),
            template_weights=template_weights,
            candidate_validation_mse=candidate_mse,
            candidate_validation_correlation=candidate_correlation,
            candidate_best_alphas=candidate_best_alphas,
            selected_validation_mse=selected_validation_mse,
            selected_validation_correlation=selected_validation_correlation,
        )
        references = reference_metrics(output_dir, subject, hemisphere, reliable)
        roi_summary = {}
        visual_roi = np.asarray(measured["visual_roi"])
        for label, roi_name in VISUAL_ROI_NAMES.items():
            roi_mask = reliable & (visual_roi == label)
            roi_summary[roi_name] = {
                "vertices": int(roi_mask.sum()),
                "mean_correlation": float(np.nanmean(correlations[roi_mask])),
                "mean_r2": float(np.nanmean(r2_scores[roi_mask])),
                "learned_minus_prf_center_correlation": float(
                    np.nanmean(
                        correlations[roi_mask]
                        - references["prf_center"]["correlation"][roi_mask]
                    )
                ),
            }
        learned_mean_correlation = float(np.nanmean(correlations[reliable]))
        learned_mean_r2 = float(np.nanmean(r2_scores[reliable]))
        assignment_agreement = None
        if candidate_bank == "prf_matched":
            assignment_agreement = float(
                np.mean(learned_assignments == measured_assignments)
            )
        summaries[hemisphere] = {
            "reliable_visual_vertices": int(reliable.sum()),
            "learned_mean_correlation": learned_mean_correlation,
            "learned_mean_r2": learned_mean_r2,
            "measured_assignment_exact_agreement": assignment_agreement,
            "candidate_template_source": candidate_template_source,
            "fixed_size_degrees": float(fixed_size_degrees),
            "mean_selected_inner_validation_correlation": float(
                np.nanmean(selected_validation_correlation)
            ),
            "references": {
                name: {
                    "mean_correlation": float(values["mean_correlation"]),
                    "mean_r2": float(values["mean_r2"]),
                    "learned_minus_reference_correlation": float(
                        learned_mean_correlation - values["mean_correlation"]
                    ),
                    "learned_minus_reference_r2": float(
                        learned_mean_r2 - values["mean_r2"]
                    ),
                }
                for name, values in references.items()
            },
            "template_summary": template_summaries,
            "roi_summary": roi_summary,
        }
        del y_all, candidate_mse, candidate_correlation, candidate_best_alphas
        gc.collect()

    bilateral = {}
    for metric in ("correlation", "r2"):
        bilateral[f"learned_{metric}"] = float(
            np.mean([summaries[h][f"learned_mean_{metric}"] for h in ("lh", "rh")])
        )
        for reference in (
            "raw_final",
            "unstructured",
            "uniform",
            "shuffled",
            "prf_center",
        ):
            reference_mean = float(
                np.mean(
                    [
                        summaries[h]["references"][reference][f"mean_{metric}"]
                        for h in ("lh", "rh")
                    ]
                )
            )
            bilateral[f"{reference}_{metric}"] = reference_mean
            bilateral[f"learned_minus_{reference}_{metric}"] = (
                bilateral[f"learned_{metric}"] - reference_mean
            )

    summary = {
        "status": "complete",
        "subject": subject,
        "model": "ViT-B/32",
        "method": METHOD,
        "candidate_bank": candidate_bank,
        "candidate_templates_per_hemisphere": 16,
        "candidate_template_source": (
            "the exact pRF-center K=16 template bank"
            if candidate_bank == "prf_matched"
            else "generic 4x4 uniformly spaced Gaussian centers with matched fixed size"
        ),
        "vertex_assignment_source": "outer-training fMRI only",
        "features": {
            "patch_layers": list(LAYER_NAMES[:-1]),
            "pca_components_per_layer": 64,
            "final_embedding_dimensions": 512,
            "total_dimensions": 768,
        },
        "outer_split": {"seed": seed, "test_size": test_size},
        "inner_selection": {
            "seed": inner_seed,
            "validation_size_within_outer_train": inner_validation_size,
            "selection_metric": "mean_squared_error_per_vertex",
            "folds_for_candidate_feature_weights": selection_folds,
            "n_alphas": selection_n_alphas,
            "fit_samples": int(inner_fit.size),
            "validation_samples": int(inner_validation.size),
        },
        "final_refit": {
            "folds": final_folds,
            "n_alphas": final_n_alphas,
            "training_samples": int(outer_train.size),
            "heldout_samples": int(heldout.size),
        },
        "source_provenance": {
            "algorithm": "fwRF candidate model-space selection",
            "official_repository": SOURCE_REPOSITORY,
            "official_source_file": SOURCE_FILE,
            "official_repository_license": "none declared as of 2026-08-02",
            "reuse_policy": (
                "algorithmic protocol reimplemented with current licensed dependencies; "
                "no unlicensed source code copied"
            ),
            "official_runtime": "Python 2 with Theano/Lasagne",
            "current_runtime": "Python 3 with himalaya.ridge.RidgeCV",
        },
        "hemispheres": summaries,
        "bilateral_hemisphere_mean": bilateral,
    }
    write_json(summary_path, summary)
    print(json.dumps(bilateral, indent=2))


def main() -> None:
    workspace = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=workspace)
    parser.add_argument(
        "--output-dir", type=Path, default=workspace / "clip2brain_results"
    )
    parser.add_argument("--subject", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--inner-seed", type=int, default=20260803)
    parser.add_argument("--inner-validation-size", type=float, default=0.2)
    parser.add_argument("--selection-folds", type=int, default=5)
    parser.add_argument("--selection-n-alphas", type=int, default=30)
    parser.add_argument("--final-folds", type=int, default=7)
    parser.add_argument("--final-n-alphas", type=int, default=100)
    parser.add_argument("--target-batch-size", type=int, default=512)
    parser.add_argument("--alpha-batch-size", type=int, default=10)
    parser.add_argument("--image-batch-size", type=int, default=1000)
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--refit-only",
        action="store_true",
        help="Reuse saved inner candidate scores and only recreate final fits/weights",
    )
    parser.add_argument(
        "--candidate-bank",
        choices=("prf_matched", "generic_grid"),
        default="prf_matched",
    )
    args = parser.parse_args()
    fit_subject(**vars(args))


if __name__ == "__main__":
    main()
