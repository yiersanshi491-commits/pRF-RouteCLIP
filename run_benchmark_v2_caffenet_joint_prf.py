"""Run CaffeNet fwRF with a compact joint-pRF multiscale candidate bank.

The default experiment clusters measured pRF Gaussian maps into 64 prototypes
per hemisphere and expands every prototype at 0.5x, 1x, and 2x pRF size.  It
therefore searches 192 subject-specific candidates instead of the canonical
2,250 generic position/scale candidates while retaining the canonical CaffeNet
features, model-selection split, SGD solver, and held-out evaluation.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.cluster import KMeans

from benchmark_v2 import OUTER_SEED, outer_split, vertex_metrics
from fwrf_canonical import EPOCHS, FEATURE_COUNT, LEARNING_RATE, SAMPLE_BATCH_SIZE
from reproduce_algonauts import atomic_save_npy, write_json
from reproduce_clip2brain_source import ROI_NAMES
from reproduce_prf_patch import gaussian_patch_weights
from run_benchmark_v2_fwrf_full import (
    INNER_SEED,
    INNER_VALIDATION_FRACTION,
    load_ordered_paths,
    load_responses,
    open_training_state,
    predict_heldout,
    prepare_activation_cache,
    source_inner_split,
    train_candidates,
)
from runtime_metrics import RuntimeRecorder, write_resource_report


TEMPLATE_COUNT = 64
SCALE_MULTIPLIERS = (0.5, 1.0, 2.0)
SPATIAL_SIZES = (55, 27, 13)
CLUSTER_GRID = 13
CLUSTER_SEED = 42
CANONICAL_CANDIDATE_COUNT = 2250
PROTOCOL_ID = "benchmark_v2_caffenet_joint_prf_k64_s3_fwrf_solver_ordered_15pct"
MODEL_NAME = "caffenet_joint_prf_k64_s3_fwrf_solver"


def _cluster_means(
    values: np.ndarray,
    assignments: np.ndarray,
    template_count: int,
) -> np.ndarray:
    counts = np.bincount(assignments, minlength=template_count)
    if np.any(counts == 0):
        raise ValueError("Every pRF cluster must contain at least one vertex")
    sums = np.zeros((template_count, values.shape[1]), dtype=np.float64)
    np.add.at(sums, assignments, values)
    means = sums / counts[:, None]
    means = np.maximum(means, 0)
    means /= means.sum(axis=1, keepdims=True)
    return means.astype(np.float32)


def build_joint_prf_multiscale_banks(
    prf: dict[str, np.ndarray],
    reliable: np.ndarray,
    *,
    template_count: int = TEMPLATE_COUNT,
    scale_multipliers: tuple[float, ...] = SCALE_MULTIPLIERS,
    spatial_sizes: tuple[int, ...] = SPATIAL_SIZES,
    cluster_grid: int = CLUSTER_GRID,
    cluster_seed: int = CLUSTER_SEED,
) -> tuple[
    dict[int, np.ndarray],
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Cluster joint pRF maps and generate cluster-major multiscale banks."""
    reliable = np.asarray(reliable, dtype=bool)
    if reliable.ndim != 1 or not np.any(reliable):
        raise ValueError("reliable must be a non-empty one-dimensional mask")
    if template_count <= 0 or template_count > int(reliable.sum()):
        raise ValueError("template_count must not exceed reliable vertices")
    multipliers = np.asarray(scale_multipliers, dtype=np.float32)
    if multipliers.ndim != 1 or multipliers.size == 0:
        raise ValueError("scale_multipliers must be non-empty")
    if not np.all(np.isfinite(multipliers)) or np.any(multipliers <= 0):
        raise ValueError("scale_multipliers must be positive and finite")
    required = ("x_degrees", "y_degrees", "size")
    for name in required:
        values = np.asarray(prf[name])
        if values.shape != reliable.shape:
            raise ValueError(f"pRF field {name} has the wrong shape")
        selected = values[reliable]
        if not np.all(np.isfinite(selected)):
            raise ValueError(f"pRF field {name} contains non-finite values")
    if np.any(np.asarray(prf["size"])[reliable] <= 0):
        raise ValueError("Reliable pRF sizes must be positive")

    filtered = {name: np.asarray(values)[reliable] for name, values in prf.items()}
    reference_maps = gaussian_patch_weights(
        filtered,
        pooling_mode="prf",
        patch_grid=cluster_grid,
    )
    kmeans = KMeans(
        n_clusters=template_count,
        random_state=cluster_seed,
        n_init=20,
        algorithm="lloyd",
    )
    assignments = kmeans.fit_predict(reference_maps).astype(np.int16)
    reference_templates = np.maximum(kmeans.cluster_centers_, 0).astype(np.float32)
    reference_templates /= reference_templates.sum(axis=1, keepdims=True)

    candidate_clusters = np.repeat(
        np.arange(template_count, dtype=np.int16), multipliers.size
    )
    candidate_scales = np.tile(multipliers, template_count)
    banks: dict[int, np.ndarray] = {}
    for grid_size in sorted(set(spatial_sizes)):
        per_scale = []
        for multiplier in multipliers:
            scaled = dict(filtered)
            scaled["size"] = np.asarray(filtered["size"], dtype=np.float32) * multiplier
            vertex_maps = gaussian_patch_weights(
                scaled,
                pooling_mode="prf",
                patch_grid=grid_size,
            )
            per_scale.append(_cluster_means(vertex_maps, assignments, template_count))
        # K x S x P makes candidate id = cluster * S + scale index.
        combined = np.stack(per_scale, axis=1)
        banks[grid_size] = combined.reshape(
            template_count * multipliers.size, grid_size, grid_size
        )

    parameters = np.empty((template_count, 3), dtype=np.float32)
    source_parameters = np.column_stack(
        [filtered["x_degrees"], filtered["y_degrees"], filtered["size"]]
    )
    for cluster in range(template_count):
        parameters[cluster] = np.median(
            source_parameters[assignments == cluster], axis=0
        )
    return (
        banks,
        assignments,
        reference_templates,
        candidate_clusters,
        candidate_scales,
        parameters,
    )


def load_joint_prf_banks(
    workspace: Path,
    subject: int,
    hemisphere: str,
    reliable: np.ndarray,
    *,
    template_count: int,
    scale_multipliers: tuple[float, ...],
) -> tuple[dict[int, np.ndarray], np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    path = (
        workspace
        / "nsd_prf"
        / f"subj{subject:02d}"
        / "processed"
        / f"{hemisphere}_prf_challenge.npz"
    )
    with np.load(path) as archive:
        prf = {name: np.asarray(archive[name]) for name in archive.files}
    return build_joint_prf_multiscale_banks(
        prf,
        reliable,
        template_count=template_count,
        scale_multipliers=scale_multipliers,
    )


def save_candidate_bank(
    path: Path,
    banks: dict[int, np.ndarray],
    assignments: np.ndarray,
    reference_templates: np.ndarray,
    candidate_clusters: np.ndarray,
    candidate_scales: np.ndarray,
    cluster_parameters: np.ndarray,
) -> None:
    np.savez_compressed(
        path,
        bank_13=banks[13],
        bank_27=banks[27],
        bank_55=banks[55],
        measured_cluster_assignments=assignments,
        reference_templates_13=reference_templates,
        candidate_cluster_ids=candidate_clusters,
        candidate_scale_multipliers=candidate_scales,
        cluster_parameter_medians=cluster_parameters,
        cluster_parameter_names=np.asarray(["x_degrees", "y_degrees", "size"]),
        template_count=np.asarray(reference_templates.shape[0], dtype=np.int32),
        scale_multipliers=np.unique(candidate_scales),
        cluster_grid=np.asarray(CLUSTER_GRID, dtype=np.int32),
        cluster_seed=np.asarray(CLUSTER_SEED, dtype=np.int32),
    )


def load_saved_candidate_bank(
    path: Path,
    *,
    reliable_count: int,
    template_count: int,
    scale_multipliers: tuple[float, ...],
) -> tuple[dict[int, np.ndarray], np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    with np.load(path) as archive:
        banks = {size: np.asarray(archive[f"bank_{size}"]) for size in (13, 27, 55)}
        assignments = np.asarray(archive["measured_cluster_assignments"])
        reference_templates = np.asarray(archive["reference_templates_13"])
        candidate_clusters = np.asarray(archive["candidate_cluster_ids"])
        candidate_scales = np.asarray(archive["candidate_scale_multipliers"])
        cluster_parameters = np.asarray(archive["cluster_parameter_medians"])
    expected_candidates = template_count * len(scale_multipliers)
    if assignments.shape != (reliable_count,):
        raise ValueError("Saved pRF assignments do not match reliable vertices")
    if reference_templates.shape != (template_count, CLUSTER_GRID**2):
        raise ValueError("Saved pRF reference templates have the wrong shape")
    if candidate_clusters.shape != (expected_candidates,):
        raise ValueError("Saved pRF candidate clusters have the wrong shape")
    if candidate_scales.shape != (expected_candidates,):
        raise ValueError("Saved pRF candidate scales have the wrong shape")
    expected_scales = np.tile(np.asarray(scale_multipliers), template_count)
    np.testing.assert_allclose(candidate_scales, expected_scales)
    for size, values in banks.items():
        if values.shape != (expected_candidates, size, size):
            raise ValueError(f"Saved pRF bank {size} has shape {values.shape}")
        if not np.all(np.isfinite(values)):
            raise ValueError(f"Saved pRF bank {size} contains non-finite values")
        np.testing.assert_allclose(values.sum(axis=(1, 2)), 1.0, atol=2e-6)
    return (
        banks,
        assignments,
        reference_templates,
        candidate_clusters,
        candidate_scales,
        cluster_parameters,
    )


def save_final_results(
    destination: Path,
    subject: int,
    responses: np.ndarray,
    predictions: dict[str, np.ndarray],
    heldout: np.ndarray,
    ordered_nsd_ids: np.ndarray,
    source_order_indices: np.ndarray,
    outer_training: np.ndarray,
    fit_rows: np.ndarray,
    validation_rows: np.ndarray,
    hemisphere_data: dict[str, dict[str, np.ndarray]],
    measured_clusters: dict[str, np.ndarray],
    candidate_clusters: np.ndarray,
    candidate_scales: np.ndarray,
    *,
    template_count: int,
    scale_multipliers: tuple[float, ...],
    candidate_count: int,
    max_vertices: int | None,
) -> None:
    summaries: dict[str, object] = {}
    correlations: list[np.ndarray] = []
    r2_values: list[np.ndarray] = []
    offset = 0
    for hemisphere in ("lh", "rh"):
        data = hemisphere_data[hemisphere]
        vertices = np.asarray(data["vertices"])
        count = int(vertices.size)
        response = responses[:, offset : offset + count]
        prediction = predictions[hemisphere]
        correlation, r2 = vertex_metrics(response[heldout], prediction)
        correlations.append(correlation)
        r2_values.append(r2)
        state = open_training_state(destination / hemisphere / "state", count)
        selected = np.asarray(state["best_candidate"], dtype=np.int32)
        selected_clusters = candidate_clusters[selected]
        selected_scales = candidate_scales[selected]

        full_correlation = np.full(data["reliable"].size, np.nan, dtype=np.float32)
        full_r2 = np.full(data["reliable"].size, np.nan, dtype=np.float32)
        full_candidate = np.full(data["reliable"].size, -1, dtype=np.int16)
        full_cluster = np.full(data["reliable"].size, -1, dtype=np.int16)
        full_scale = np.full(data["reliable"].size, np.nan, dtype=np.float32)
        full_measured = np.full(data["reliable"].size, -1, dtype=np.int16)
        full_epoch = np.full(data["reliable"].size, -1, dtype=np.int16)
        full_mse = np.full(data["reliable"].size, np.nan, dtype=np.float32)
        full_correlation[vertices] = correlation
        full_r2[vertices] = r2
        full_candidate[vertices] = selected
        full_cluster[vertices] = selected_clusters
        full_scale[vertices] = selected_scales
        full_epoch[vertices] = state["best_epoch"]
        full_mse[vertices] = state["best_mse"]
        reliable_vertices = np.flatnonzero(data["reliable"])
        measured_lookup = np.full(data["reliable"].size, -1, dtype=np.int16)
        measured_lookup[reliable_vertices] = measured_clusters[hemisphere]
        full_measured[vertices] = measured_lookup[vertices]
        np.savez_compressed(
            destination / hemisphere / "metrics.npz",
            correlation=full_correlation,
            r2=full_r2,
            reliable_mask=data["reliable"],
            visual_roi=data["visual_roi"],
            noise_ceiling=data["noise_ceiling"],
            best_candidate=full_candidate,
            best_cluster=full_cluster,
            best_scale_multiplier=full_scale,
            measured_cluster=full_measured,
            best_epoch=full_epoch,
            best_validation_mse=full_mse,
        )

        roi_summary = {}
        for label, name in ROI_NAMES.items():
            mask = data["visual_roi"][vertices] == label
            roi_vertices = int(mask.sum())
            roi_summary[name] = {
                "vertices": roi_vertices,
                "mean_correlation": float(np.mean(correlation[mask])) if roi_vertices else None,
                "mean_r2": float(np.mean(r2[mask])) if roi_vertices else None,
            }
        scale_distribution = {
            f"{float(multiplier):g}": float(np.mean(selected_scales == multiplier))
            for multiplier in scale_multipliers
        }
        summaries[hemisphere] = {
            "reliable_visual_vertices": count,
            "mean_correlation_reliable_visual": float(np.mean(correlation)),
            "mean_r2_reliable_visual": float(np.mean(r2)),
            "selected_cluster_equals_measured_fraction": float(
                np.mean(selected_clusters == full_measured[vertices])
            ),
            "selected_scale_distribution": scale_distribution,
            "roi_summary": roi_summary,
        }
        offset += count

    correlation = np.concatenate(correlations)
    r2 = np.concatenate(r2_values)
    expected_count = template_count * len(scale_multipliers)
    formal = (
        template_count == TEMPLATE_COUNT
        and tuple(scale_multipliers) == SCALE_MULTIPLIERS
        and candidate_count == expected_count
        and max_vertices is None
    )
    summary = {
        "status": "complete" if formal else "diagnostic_reduced_not_for_main_table",
        "protocol_id": PROTOCOL_ID,
        "subject": subject,
        "model": MODEL_NAME,
        "controlled_change": (
            "canonical Deepnet-fwRF with 2250 generic candidates replaced by "
            "64 subject/hemisphere-specific joint-pRF prototypes at 3 size scales"
        ),
        "feature_backbone": "BVLC reference CaffeNet",
        "feature_count": FEATURE_COUNT,
        "joint_prf_clustering": "KMeans on normalized 13x13 Gaussian maps encoding x/y/size",
        "templates_per_hemisphere": template_count,
        "scale_multipliers": list(scale_multipliers),
        "candidate_count_per_hemisphere": candidate_count,
        "canonical_candidate_count": CANONICAL_CANDIDATE_COUNT,
        "candidate_reduction_factor": CANONICAL_CANDIDATE_COUNT / candidate_count,
        "epochs": EPOCHS,
        "sample_batch_size": SAMPLE_BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "inner_validation_fraction": INNER_VALIDATION_FRACTION,
        "outer_seed": OUTER_SEED,
        "inner_seed": INNER_SEED,
        "heldout_samples": int(heldout.size),
        "overall_mean_correlation": float(np.mean(correlation)),
        "overall_mean_r2": float(np.mean(r2)),
        "hemispheres": summaries,
    }
    atomic_save_npy(destination / "source_order_indices.npy", source_order_indices)
    atomic_save_npy(destination / "outer_training_indices.npy", outer_training)
    atomic_save_npy(destination / "inner_fit_indices.npy", fit_rows)
    atomic_save_npy(destination / "inner_validation_indices.npy", validation_rows)
    atomic_save_npy(destination / "heldout_indices.npy", heldout)
    atomic_save_npy(destination / "heldout_nsd_ids.npy", ordered_nsd_ids[heldout])
    write_json(destination / "summary.json", summary)
    write_json(destination / "run_manifest.json", {"formal_full_scale": formal, **summary})
    print(json.dumps(summary, indent=2))


def run(args: argparse.Namespace) -> None:
    workspace = args.workspace.resolve()
    subject_name = f"subj{args.subject:02d}"
    results_root = workspace / "clip2brain_results"
    cache_dir = (
        args.activation_cache_dir
        or results_root / "features" / "canonical_deepnet_fwrf" / subject_name
    ).resolve()
    destination = (
        args.output_dir
        or results_root
        / "encoding"
        / "benchmark_v2_caffenet_joint_prf_k64_s3_fwrf_solver"
        / subject_name
    ).resolve()
    scale_multipliers = tuple(float(value) for value in args.scale_multipliers)
    total_candidates = args.templates * len(scale_multipliers)
    candidate_count = args.max_candidates or total_candidates
    if candidate_count <= 0 or candidate_count > total_candidates:
        raise ValueError(f"max_candidates must be between 1 and {total_candidates}")

    ordered_paths, ordered_nsd_ids, source_order_indices = load_ordered_paths(
        workspace, args.subject
    )
    outer_training, heldout = outer_split(len(ordered_paths), seed=OUTER_SEED)
    fit_rows, validation_rows, _ = source_inner_split(outer_training)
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

    responses, _, hemisphere_data = load_responses(
        workspace, args.subject, source_order_indices, args.max_vertices
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("The CaffeNet joint-pRF experiment requires CUDA")
    destination.mkdir(parents=True, exist_ok=True)
    runtime_identity = {
        "subject": args.subject,
        "model": MODEL_NAME,
    }
    runtime_path = destination / "runtime_metrics.json"
    runtime = RuntimeRecorder(
        runtime_path,
        protocol_id=PROTOCOL_ID,
        **runtime_identity,
    )

    predictions: dict[str, np.ndarray] = {}
    measured_clusters: dict[str, np.ndarray] = {}
    candidate_clusters: np.ndarray | None = None
    candidate_scales: np.ndarray | None = None
    offset = 0
    for hemisphere in ("lh", "rh"):
        data = hemisphere_data[hemisphere]
        count = int(data["vertices"].size)
        response = responses[:, offset : offset + count]
        hemisphere_dir = destination / hemisphere
        hemisphere_dir.mkdir(parents=True, exist_ok=True)
        bank_path = hemisphere_dir / "joint_prf_candidate_banks.npz"
        if bank_path.exists():
            (
                banks,
                assignments,
                reference_templates,
                current_candidate_clusters,
                current_candidate_scales,
                cluster_parameters,
            ) = load_saved_candidate_bank(
                bank_path,
                reliable_count=int(np.asarray(data["reliable"]).sum()),
                template_count=args.templates,
                scale_multipliers=scale_multipliers,
            )
        else:
            with runtime.stage("candidate_build"):
                (
                    banks,
                    assignments,
                    reference_templates,
                    current_candidate_clusters,
                    current_candidate_scales,
                    cluster_parameters,
                ) = load_joint_prf_banks(
                    workspace,
                    args.subject,
                    hemisphere,
                    np.asarray(data["reliable"]),
                    template_count=args.templates,
                    scale_multipliers=scale_multipliers,
                )
                save_candidate_bank(
                    bank_path,
                    banks,
                    assignments,
                    reference_templates,
                    current_candidate_clusters,
                    current_candidate_scales,
                    cluster_parameters,
                )
        if candidate_clusters is None:
            candidate_clusters = current_candidate_clusters
            candidate_scales = current_candidate_scales
        else:
            np.testing.assert_array_equal(candidate_clusters, current_candidate_clusters)
            np.testing.assert_allclose(candidate_scales, current_candidate_scales)
        measured_clusters[hemisphere] = assignments
        if args.phase in ("all", "fit"):
            train_candidates(
                workspace,
                cache_dir,
                hemisphere_dir,
                response,
                outer_training,
                fit_rows,
                validation_rows,
                max_candidates=candidate_count,
                pool_candidate_batch=min(args.pool_candidate_batch, candidate_count),
                fit_candidate_batch=args.fit_candidate_batch,
                pool_sample_batch=args.pool_sample_batch,
                statistics_sample_batch=args.statistics_sample_batch,
                device=device,
                spatial_banks=banks,
                protocol_id=PROTOCOL_ID,
                runtime_path=runtime_path,
                runtime_identity=runtime_identity,
            )
        if args.phase != "fit":
            predictions[hemisphere] = predict_heldout(
                workspace,
                cache_dir,
                hemisphere_dir,
                heldout,
                max_candidates=candidate_count,
                pool_candidate_batch=min(args.pool_candidate_batch, candidate_count),
                pool_sample_batch=args.pool_sample_batch,
                device=device,
                spatial_banks=banks,
                protocol_id=PROTOCOL_ID,
                runtime_path=runtime_path,
                runtime_identity=runtime_identity,
            )
        offset += count

    if args.phase == "fit":
        return
    assert candidate_clusters is not None and candidate_scales is not None
    with runtime.stage("evaluation"):
        save_final_results(
            destination,
            args.subject,
            responses,
            predictions,
            heldout,
            ordered_nsd_ids,
            source_order_indices,
            outer_training,
            fit_rows,
            validation_rows,
            hemisphere_data,
            measured_clusters,
            candidate_clusters,
            candidate_scales,
            template_count=args.templates,
            scale_multipliers=scale_multipliers,
            candidate_count=candidate_count,
            max_vertices=args.max_vertices,
        )
    runtime.mark_status("complete")
    write_resource_report(
        destination,
        cache_dir,
        subject=args.subject,
        model=MODEL_NAME,
    )


def build_parser() -> argparse.ArgumentParser:
    workspace = Path(__file__).resolve().parent.parent
    results_root = workspace / "clip2brain_results"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=workspace)
    parser.add_argument("--subject", type=int, default=1)
    parser.add_argument("--templates", type=int, default=TEMPLATE_COUNT)
    parser.add_argument(
        "--scale-multipliers", type=float, nargs="+", default=list(SCALE_MULTIPLIERS)
    )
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
    parser.add_argument("--pool-candidate-batch", type=int, default=16)
    parser.add_argument("--fit-candidate-batch", type=int, default=1)
    parser.add_argument("--pool-sample-batch", type=int, default=48)
    parser.add_argument("--statistics-sample-batch", type=int, default=64)
    parser.add_argument("--max-candidates", type=int, default=None)
    parser.add_argument("--max-vertices", type=int, default=None)
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())
