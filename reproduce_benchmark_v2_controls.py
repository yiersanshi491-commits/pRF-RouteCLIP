"""Run controlled Clip2Brain/pRF baselines under benchmark-v2."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.decomposition import PCA

from benchmark_v2 import INNER_SEED, OUTER_SEED, PROTOCOL_ID, fit_source_equivalent_ridge, source_order
from reproduce_algonauts import atomic_save_npy, write_json
from reproduce_benchmark_v2_prf import (
    CLUSTER_SEED,
    TEMPLATE_COUNT,
    build_center_template_bank,
    load_ordered_features,
    load_ordered_responses,
    save_npz_atomic,
)
from reproduce_clip2brain_source import ROI_NAMES
from reproduce_learned_spatial_assignment import pool_template_features
from reproduce_prf_patch import LAYER_NAMES
from reproduce_roi_banded import feature_root


METHOD_ROOTS = {
    "unstructured": "benchmark_v2_vit_b32_multilayer_unstructured",
    "uniform": "benchmark_v2_vit_b32_patch_uniform",
    "shuffled": "benchmark_v2_vit_b32_prf_center_shuffled",
}


def load_split(output_dir: Path, subject: int) -> tuple[np.ndarray, np.ndarray]:
    root = (
        output_dir
        / "features"
        / "vit_b32_patch_pca_benchmark_v2"
        / f"subj{subject:02d}"
    )
    return (
        np.load(root / "outer_train_indices.npy"),
        np.load(root / "heldout_indices.npy"),
    )


def prepare_unstructured_features(
    output_dir: Path,
    destination: Path,
    subject: int,
    outer_train: np.ndarray,
    force: bool,
) -> tuple[np.ndarray, list[float]]:
    cache_path = destination / "all_features.npy"
    variance_path = destination / "pca_explained_variance.json"
    if cache_path.exists() and variance_path.exists() and not force:
        return np.load(cache_path, mmap_mode="r"), json.loads(
            variance_path.read_text("utf-8")
        )["per_layer"]

    source = feature_root(output_dir, subject)
    manifest = json.loads((source / "manifest.json").read_text("utf-8"))
    ids = np.asarray(
        manifest["train_nsd_ids"] + manifest["test_nsd_ids"], dtype=np.int32
    )
    order = source_order(ids)
    pca_dir = destination / "pca"
    pca_dir.mkdir(parents=True, exist_ok=True)
    groups = []
    explained = []
    for name in LAYER_NAMES[:-1]:
        raw = np.concatenate(
            [
                np.load(source / f"train_{name}.npy", mmap_mode="r"),
                np.load(source / f"test_{name}.npy", mmap_mode="r"),
            ],
            axis=0,
        )
        values = np.asarray(raw[order], dtype=np.float32)
        pca = PCA(
            n_components=64,
            whiten=True,
            svd_solver="randomized",
            random_state=OUTER_SEED,
        )
        pca.fit(values[outer_train])
        reduced = pca.transform(values).astype(np.float32)
        groups.append(reduced)
        explained.append(float(pca.explained_variance_ratio_.sum()))
        joblib.dump(pca, pca_dir / f"{name}.joblib")
        print(f"{name}: CLS PCA variance={explained[-1]:.4f}")
        del raw, values, reduced, pca
        gc.collect()

    final_raw = np.concatenate(
        [
            np.load(source / "train_final.npy", mmap_mode="r"),
            np.load(source / "test_final.npy", mmap_mode="r"),
        ],
        axis=0,
    )
    final = np.asarray(final_raw[order], dtype=np.float32)
    features = np.concatenate(groups + [final], axis=1).astype(np.float32)
    destination.mkdir(parents=True, exist_ok=True)
    np.save(cache_path, features)
    write_json(
        variance_path,
        {
            "protocol_id": PROTOCOL_ID,
            "fit_rows": "outer_train_indices.npy",
            "components_per_layer": 64,
            "whiten": True,
            "seed": OUTER_SEED,
            "per_layer": explained,
        },
    )
    return features, explained


def routing_for_control(
    method: str,
    measured_assignments: np.ndarray,
    template_weights: np.ndarray,
    hemisphere: str,
) -> tuple[np.ndarray, np.ndarray]:
    if method == "uniform":
        return (
            np.zeros(measured_assignments.size, dtype=np.int16),
            np.full((1, template_weights.shape[1]), 1.0 / template_weights.shape[1], dtype=np.float32),
        )
    if method == "shuffled":
        rng = np.random.RandomState(
            CLUSTER_SEED + (0 if hemisphere == "lh" else 1)
        )
        return rng.permutation(measured_assignments).astype(np.int16), template_weights
    raise ValueError(f"Unsupported routed control: {method}")


def fit_subject(
    workspace: Path,
    output_dir: Path,
    subject: int,
    method: str,
    prf_r2_threshold: float,
    image_batch_size: int,
    target_batch_size: int,
    alpha_batch_size: int,
    force: bool,
) -> None:
    destination = (
        output_dir / "encoding" / METHOD_ROOTS[method] / f"subj{subject:02d}"
    )
    summary_path = destination / "summary.json"
    if summary_path.exists() and not force:
        print(f"Completed result found at {summary_path}; use --force to rerun")
        return
    destination.mkdir(parents=True, exist_ok=True)
    outer_train, heldout = load_split(output_dir, subject)
    patch_arrays, final, patch_manifest = load_ordered_features(output_dir, subject)
    ordered_ids = np.asarray(patch_manifest["nsd_ids"], dtype=np.int32)
    atomic_save_npy(destination / "outer_train_indices.npy", outer_train)
    atomic_save_npy(destination / "heldout_indices.npy", heldout)
    atomic_save_npy(destination / "heldout_nsd_ids.npy", ordered_ids[heldout])

    unstructured_features = None
    pca_variance = None
    if method == "unstructured":
        unstructured_features, pca_variance = prepare_unstructured_features(
            output_dir, destination, subject, outer_train, force
        )
        if unstructured_features.shape != (ordered_ids.size, 768):
            raise ValueError("Unexpected unstructured feature shape")

    fixed_root = (
        output_dir
        / "encoding"
        / "benchmark_v2_vit_b32_prf_center_fixed"
        / f"subj{subject:02d}"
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
        reliable, visual_roi, measured, pRF_templates, fixed_size = (
            build_center_template_bank(prf_path, prf_r2_threshold)
        )
        responses, noise_ceiling, reliable_vertices = load_ordered_responses(
            workspace, output_dir, subject, hemisphere, reliable
        )
        if method == "shuffled":
            # A shuffled control must reuse the exact fitted bank from Fixed;
            # rebuilding KMeans can differ by a float32 ULP across runs.
            with np.load(fixed_root / hemisphere / "metrics.npz") as fixed:
                np.testing.assert_array_equal(fixed["reliable_mask"], reliable)
                pRF_templates = np.asarray(
                    fixed["template_weights"], dtype=np.float32
                ).copy()
                measured = np.asarray(
                    fixed["vertex_templates"][reliable_vertices], dtype=np.int16
                ).copy()
        if method == "unstructured":
            assignments = np.zeros(reliable_vertices.size, dtype=np.int16)
            template_weights = np.empty((1, 0), dtype=np.float32)
        else:
            assignments, template_weights = routing_for_control(
                method, measured, pRF_templates, hemisphere
            )

        correlation = np.full(reliable.size, np.nan, dtype=np.float32)
        r2 = np.full(reliable.size, np.nan, dtype=np.float32)
        best_alphas = np.full(reliable.size, np.nan, dtype=np.float64)
        vertex_templates = np.full(reliable.size, -1, dtype=np.int16)
        progress_path = destination / hemisphere / "refit_progress.npz"
        progress_path.parent.mkdir(parents=True, exist_ok=True)
        template_count = int(template_weights.shape[0]) if method != "unstructured" else 1
        completed = np.zeros(template_count, dtype=bool)
        if progress_path.exists() and not force:
            with np.load(progress_path) as progress:
                correlation = np.asarray(progress["correlation"], dtype=np.float32)
                r2 = np.asarray(progress["r2"], dtype=np.float32)
                best_alphas = np.asarray(progress["best_alphas"], dtype=np.float64)
                vertex_templates = np.asarray(progress["vertex_templates"], dtype=np.int16)
                completed = np.asarray(progress["completed"], dtype=bool)

        for template in range(template_count):
            local_positions = np.flatnonzero(assignments == template)
            vertices = reliable_vertices[local_positions]
            vertex_templates[vertices] = template
            if completed[template]:
                continue
            print(
                f"subj{subject:02d} {method} {hemisphere} "
                f"{template + 1}/{template_count}: {vertices.size} vertices"
            )
            if method == "unstructured":
                x_all = unstructured_features
            else:
                x_all = pool_template_features(
                    patch_arrays, final, template_weights[template], image_batch_size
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
            del result
            if method != "unstructured":
                del x_all
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        with np.load(fixed_root / hemisphere / "metrics.npz") as fixed:
            fixed_corr = np.asarray(fixed["correlation"], dtype=np.float32)
            fixed_r2 = np.asarray(fixed["r2"], dtype=np.float32)
            np.testing.assert_array_equal(fixed["reliable_mask"], reliable)
            if method == "shuffled":
                np.testing.assert_array_equal(
                    fixed["template_weights"], template_weights
                )
        measured_full = np.full(reliable.size, -1, dtype=np.int16)
        measured_full[reliable_vertices] = measured
        np.savez_compressed(
            destination / hemisphere / "metrics.npz",
            correlation=correlation,
            r2=r2,
            best_alphas=best_alphas,
            reliable_mask=reliable,
            visual_roi=visual_roi,
            noise_ceiling=np.asarray(noise_ceiling, dtype=np.float32),
            vertex_templates=vertex_templates,
            measured_vertex_templates=measured_full,
            template_weights=template_weights,
        )
        roi_summary = {}
        for label, name in ROI_NAMES.items():
            mask = reliable & (visual_roi == label)
            roi_summary[name] = {
                "vertices": int(mask.sum()),
                "mean_correlation": float(np.mean(correlation[mask])),
                "mean_r2": float(np.mean(r2[mask])),
                "fixed_minus_control_correlation": float(
                    np.mean(fixed_corr[mask] - correlation[mask])
                ),
                "fixed_minus_control_r2": float(
                    np.mean(fixed_r2[mask] - r2[mask])
                ),
            }
        summaries[hemisphere] = {
            "reliable_visual_vertices": int(reliable.sum()),
            "mean_correlation_reliable_visual": float(np.mean(correlation[reliable])),
            "mean_r2_reliable_visual": float(np.mean(r2[reliable])),
            "fixed_minus_control_correlation": float(
                np.mean(fixed_corr[reliable] - correlation[reliable])
            ),
            "fixed_minus_control_r2": float(
                np.mean(fixed_r2[reliable] - r2[reliable])
            ),
            "fixed_size_degrees": fixed_size,
            "roi_summary": roi_summary,
        }
        del responses, fixed_corr, fixed_r2
        gc.collect()

    total_vertices = sum(x["reliable_visual_vertices"] for x in summaries.values())
    bilateral = {}
    for metric in ("correlation", "r2"):
        value = sum(
            x["reliable_visual_vertices"] * x[f"mean_{metric}_reliable_visual"]
            for x in summaries.values()
        ) / total_vertices
        fixed_delta = sum(
            x["reliable_visual_vertices"] * x[f"fixed_minus_control_{metric}"]
            for x in summaries.values()
        ) / total_vertices
        bilateral[metric] = float(value)
        bilateral[f"fixed_minus_control_{metric}"] = float(fixed_delta)
    summary = {
        "status": "complete",
        "subject": subject,
        "model": "ViT-B/32",
        "method": method,
        "protocol_id": PROTOCOL_ID,
        "sample_order": "ascending_nsd_id",
        "outer_seed": OUTER_SEED,
        "outer_train_samples": int(outer_train.size),
        "heldout_samples": int(heldout.size),
        "features": {
            "dimensions": 768,
            "description": {
                "unstructured": "four 64-D PCA CLS layers plus complete 512-D final embedding",
                "uniform": "four uniformly pooled 64-D patch layers plus complete 512-D final embedding",
                "shuffled": "four pRF-template-pooled 64-D patch layers plus complete 512-D final embedding",
            }[method],
            "pca_explained_variance": pca_variance,
        },
        "routing": {
            "unstructured": "none",
            "uniform": "one uniform 7x7 patch template",
            "shuffled": "fixed pRF-center K=16 bank with vertex assignments permuted within hemisphere",
        }[method],
        "shuffle_seed": CLUSTER_SEED if method == "shuffled" else None,
        "ridge": "source-equivalent Clip2Brain float64 ridge",
        "hemispheres": summaries,
        "bilateral_vertex_weighted": bilateral,
    }
    write_json(summary_path, summary)
    print(json.dumps(bilateral, indent=2))


def main() -> None:
    workspace = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=tuple(METHOD_ROOTS))
    parser.add_argument("--workspace", type=Path, default=workspace)
    parser.add_argument("--output-dir", type=Path, default=workspace / "clip2brain_results")
    parser.add_argument("--subject", type=int, default=1)
    parser.add_argument("--prf-r2-threshold", type=float, default=10.0)
    parser.add_argument("--image-batch-size", type=int, default=1000)
    parser.add_argument("--target-batch-size", type=int, default=256)
    parser.add_argument("--alpha-batch-size", type=int, default=5)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    fit_subject(
        workspace=args.workspace.resolve(),
        output_dir=args.output_dir.resolve(),
        subject=args.subject,
        method=args.command,
        prf_r2_threshold=args.prf_r2_threshold,
        image_batch_size=args.image_batch_size,
        target_batch_size=args.target_batch_size,
        alpha_batch_size=args.alpha_batch_size,
        force=args.force,
    )


if __name__ == "__main__":
    main()
