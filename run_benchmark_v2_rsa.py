"""Recover benchmark-v2 held-out predictions and evaluate fMRI RSA.

This analysis reuses the frozen benchmark-v2 split and the already completed
encoding routes. It does not retrain a new route or use held-out responses for
model selection. Predictions are cached separately from the original metrics.
"""

from __future__ import annotations

import argparse
import csv
import gc
import itertools
import json
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.distance import pdist
from scipy.stats import rankdata

from benchmark_v2 import INNER_SEED, PROTOCOL_ID, fit_source_equivalent_ridge
from reproduce_algonauts import load_fmri
from reproduce_clip2brain_source import ROI_NAMES, reliable_visual_mask
from reproduce_learned_spatial_assignment import pool_template_features
from reproduce_benchmark_v2_prf import (
    LAYER_NAMES,
    build_center_template_bank,
    load_ordered_features,
    load_ordered_responses,
)


METHOD_ROOTS = {
    "adaptive": "benchmark_v2_vit_b32_prf_adaptive",
    "fixed": "benchmark_v2_vit_b32_prf_center_fixed",
    "shuffled": "benchmark_v2_vit_b32_prf_center_shuffled",
    "clip2brain_vit_b32": "clip2brain_source_vit_b32_equivalent",
    "clip2brain_rn50": "clip2brain_source_rn50_equivalent",
    "imagenet_resnet50": "benchmark_v2_external_imagenet_resnet50",
    "dinov2_vits14": "benchmark_v2_external_dinov2_vits14",
}
GLOBAL_METHOD_FEATURES = {
    "clip2brain_vit_b32": "vit_b32",
    "clip2brain_rn50": "rn50",
    "imagenet_resnet50": "imagenet_resnet50",
    "dinov2_vits14": "dinov2_vits14",
}
ROI_ORDER = tuple(ROI_NAMES.values())


def atomic_save(path: Path, value: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        np.save(handle, value)
    temporary.replace(path)


def load_route(
    output_dir: Path, subject: int, hemisphere: str, method: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    root = output_dir / "encoding" / METHOD_ROOTS[method] / f"subj{subject:02d}" / hemisphere
    with np.load(root / "metrics.npz") as archive:
        if method == "adaptive":
            route = np.asarray(archive["learned_vertex_templates"], dtype=np.int16)
        else:
            route = np.asarray(archive["vertex_templates"], dtype=np.int16)
        templates = np.asarray(archive["template_weights"], dtype=np.float32)
        best_alphas = np.asarray(archive["best_alphas"], dtype=np.float64)
    return route, templates, best_alphas


def load_global_features(
    output_dir: Path, subject: int, method: str
) -> tuple[np.ndarray, dict]:
    feature_dir = (
        output_dir
        / "features"
        / GLOBAL_METHOD_FEATURES[method]
        / f"subj{subject:02d}"
    )
    manifest = json.loads((feature_dir / "manifest.json").read_text(encoding="utf-8"))
    raw = np.concatenate(
        [
            np.load(feature_dir / "train_features.npy", mmap_mode="r"),
            np.load(feature_dir / "test_features.npy", mmap_mode="r"),
        ],
        axis=0,
    )
    raw_ids = np.asarray(
        manifest["train_nsd_ids"] + manifest["test_nsd_ids"], dtype=np.int32
    )
    order = np.argsort(raw_ids, kind="stable")
    return np.asarray(raw[order], dtype=np.float32), {
        "nsd_ids": raw_ids[order].tolist(),
        "model": manifest["model"],
    }


def fixed_alpha_ridge_predict(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    alphas: np.ndarray,
) -> np.ndarray:
    """Fit per-target ridge with persisted alphas using one eigendecomposition."""
    x_train = np.asarray(x_train, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64)
    x_test = np.asarray(x_test, dtype=np.float64)
    alphas = np.asarray(alphas, dtype=np.float64)
    x_mean = x_train.mean(axis=0)
    y_mean = y_train.mean(axis=0)
    x_centered = x_train - x_mean
    y_centered = y_train - y_mean

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x_tensor = torch.as_tensor(x_centered, dtype=torch.float64, device=device)
    y_tensor = torch.as_tensor(y_centered, dtype=torch.float64, device=device)
    gram = x_tensor.T @ x_tensor
    eigenvalues, eigenvectors = torch.linalg.eigh(gram)
    eigenvalues = torch.clamp(eigenvalues, min=0.0)
    projected_targets = eigenvectors.T @ (x_tensor.T @ y_tensor)
    alpha_tensor = torch.as_tensor(alphas, dtype=torch.float64, device=device)
    scaled = projected_targets / (eigenvalues[:, None] + alpha_tensor[None, :])
    test_projected = (
        torch.as_tensor(x_test - x_mean, dtype=torch.float64, device=device)
        @ eigenvectors
    )
    prediction = test_projected @ scaled
    prediction += torch.as_tensor(y_mean, dtype=torch.float64, device=device)
    result = prediction.cpu().numpy()
    del x_tensor, y_tensor, gram, eigenvalues, eigenvectors
    del projected_targets, alpha_tensor, scaled, test_projected, prediction
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result


def recover_predictions(
    workspace: Path,
    output_dir: Path,
    subject: int,
    method: str,
    image_batch_size: int,
    target_batch_size: int,
    alpha_batch_size: int,
) -> None:
    destination = (
        output_dir / "encoding" / "benchmark_v2_rsa_predictions"
        / f"subj{subject:02d}" / method
    )
    manifest_path = destination / "manifest.json"
    feature_dir = output_dir / "features" / "vit_b32_patch_pca_benchmark_v2" / f"subj{subject:02d}"
    manifest = json.loads((feature_dir / "manifest.json").read_text(encoding="utf-8"))
    outer_train = np.load(feature_dir / "outer_train_indices.npy")
    heldout = np.load(feature_dir / "heldout_indices.npy")
    destination.mkdir(parents=True, exist_ok=True)

    cached = manifest_path.exists()
    for hemisphere in ("lh", "rh"):
        prediction_path = destination / f"{hemisphere}_prediction.npy"
        metrics_path = (
            output_dir / "encoding" / METHOD_ROOTS[method]
            / f"subj{subject:02d}" / hemisphere / "metrics.npz"
        )
        if not prediction_path.exists():
            cached = False
            continue
        with np.load(metrics_path) as metrics:
            reliable_count = int(np.sum(metrics["reliable_mask"]))
        if np.load(prediction_path, mmap_mode="r").shape != (
            heldout.size,
            reliable_count,
        ):
            cached = False
    if cached:
        print(f"subj{subject:02d} {method}: cached predictions found")
        return

    if method in GLOBAL_METHOD_FEATURES:
        x_all, global_manifest = load_global_features(output_dir, subject, method)
        if global_manifest["nsd_ids"] != manifest["nsd_ids"]:
            raise ValueError(
                f"subj{subject:02d} {method}: global/patch NSD IDs differ"
            )
        source_root = (
            output_dir
            / "encoding"
            / METHOD_ROOTS[method]
            / f"subj{subject:02d}"
        )
        np.testing.assert_array_equal(
            np.load(source_root / "train_indices.npy"), outer_train
        )
        np.testing.assert_array_equal(
            np.load(source_root / "heldout_indices.npy"), heldout
        )
        hemisphere_data = {}
        for hemisphere in ("lh", "rh"):
            prf_path = workspace / "nsd_prf" / f"subj{subject:02d}" / "processed" / f"{hemisphere}_prf_challenge.npz"
            reliable, _ = reliable_visual_mask(prf_path, 10.0)
            responses, _, reliable_vertices = load_ordered_responses(
                workspace, output_dir, subject, hemisphere, reliable
            )
            metrics_path = source_root / hemisphere / "metrics.npz"
            with np.load(metrics_path) as metrics:
                np.testing.assert_array_equal(
                    np.flatnonzero(metrics["reliable_mask"]), reliable_vertices
                )
                best_alphas = np.asarray(
                    metrics["best_alphas"][reliable_vertices], dtype=np.float64
                )
            print(
                f"subj{subject:02d} {method} {hemisphere}: "
                f"loaded {reliable_vertices.size} vertices"
            )
            hemisphere_data[hemisphere] = (
                responses,
                reliable_vertices,
                best_alphas,
            )

        target_counts = [
            hemisphere_data[hemisphere][0].shape[1]
            for hemisphere in ("lh", "rh")
        ]
        print(
            f"subj{subject:02d} {method}: recovering "
            f"{sum(target_counts)} bilateral vertices"
        )
        combined_prediction = fixed_alpha_ridge_predict(
            x_all[outer_train],
            np.concatenate(
                [
                    hemisphere_data[hemisphere][0][outer_train]
                    for hemisphere in ("lh", "rh")
                ],
                axis=1,
            ),
            x_all[heldout],
            np.concatenate(
                [
                    hemisphere_data[hemisphere][2]
                    for hemisphere in ("lh", "rh")
                ]
            ),
        )
        offset = 0
        for hemisphere, count in zip(("lh", "rh"), target_counts):
            atomic_save(
                destination / f"{hemisphere}_prediction.npy",
                combined_prediction[:, offset : offset + count].astype(np.float32),
            )
            offset += count
        del combined_prediction, hemisphere_data
        gc.collect()
        atomic_save(
            destination / "heldout_nsd_ids.npy",
            np.asarray(global_manifest["nsd_ids"], dtype=np.int32)[heldout],
        )
        atomic_save(destination / "heldout_indices.npy", heldout)
        (destination / "manifest.json").write_text(
            json.dumps({
                "status": "complete",
                "subject": subject,
                "method": method,
                "model": global_manifest["model"],
                "protocol_id": PROTOCOL_ID,
                "heldout_samples": int(heldout.size),
                "prediction_space": "reliable-vertex order used by load_ordered_responses",
            }, indent=2),
            encoding="utf-8",
        )
        return

    patch_arrays, final, _ = load_ordered_features(output_dir, subject)

    for hemisphere in ("lh", "rh"):
        prf_path = workspace / "nsd_prf" / f"subj{subject:02d}" / "processed" / f"{hemisphere}_prf_challenge.npz"
        reliable, _, _, _, _ = build_center_template_bank(prf_path, 10.0)
        responses, _, reliable_vertices = load_ordered_responses(
            workspace, output_dir, subject, hemisphere, reliable
        )
        route, templates, best_alphas = load_route(
            output_dir, subject, hemisphere, method
        )
        prediction = np.full(
            (heldout.size, reliable_vertices.size), np.nan, dtype=np.float32
        )
        for template_index in range(templates.shape[0]):
            local_positions = np.flatnonzero(route[reliable_vertices] == template_index)
            if local_positions.size == 0:
                continue
            print(
                f"subj{subject:02d} {method} {hemisphere} "
                f"template {template_index + 1}/{templates.shape[0]} "
                f"({local_positions.size} vertices)"
            )
            x_all = pool_template_features(
                patch_arrays, final, templates[template_index], image_batch_size
            )
            local_alphas = best_alphas[reliable_vertices[local_positions]]
            result = fixed_alpha_ridge_predict(
                x_all[outer_train],
                responses[np.ix_(outer_train, local_positions)],
                x_all[heldout],
                local_alphas,
            )
            prediction[:, local_positions] = result.astype(np.float32)
            del x_all, result
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        atomic_save(destination / f"{hemisphere}_prediction.npy", prediction)
        del responses, prediction
        gc.collect()

    atomic_save(destination / "heldout_nsd_ids.npy", np.asarray(manifest["nsd_ids"], dtype=np.int32)[heldout])
    atomic_save(destination / "heldout_indices.npy", heldout)
    (destination / "manifest.json").write_text(
        json.dumps({
            "status": "complete",
            "subject": subject,
            "method": method,
            "protocol_id": PROTOCOL_ID,
            "heldout_samples": int(heldout.size),
            "prediction_space": "reliable-vertex order used by load_ordered_responses",
        }, indent=2),
        encoding="utf-8",
    )


def upper_triangle_rdm(data: np.ndarray) -> np.ndarray:
    """Correlation-distance RDM upper triangle for image-by-feature data."""
    data = np.asarray(data, dtype=np.float64)
    if torch.cuda.is_available():
        tensor = torch.as_tensor(data, dtype=torch.float32, device="cuda")
        tensor = tensor - tensor.mean(dim=1, keepdim=True)
        tensor = torch.nn.functional.normalize(tensor, p=2.0, dim=1)
        similarity = torch.clamp(tensor @ tensor.T, -1.0, 1.0)
        indices = torch.triu_indices(
            data.shape[0], data.shape[0], offset=1, device="cuda"
        )
        result = (1.0 - similarity[indices[0], indices[1]]).cpu().numpy()
        del tensor, similarity, indices
        return np.asarray(result, dtype=np.float64)
    # CPU fallback computes the same upper-triangle distances without
    # materializing a symmetric similarity matrix.
    return np.asarray(pdist(data, metric="correlation"), dtype=np.float64)


def rsa_score(real: np.ndarray, predicted: np.ndarray) -> float:
    real_rank = rank_rdm(real)
    pred_rank = rank_rdm(predicted)
    return rank_correlation(real_rank, pred_rank)


def rank_rdm(data: np.ndarray) -> np.ndarray:
    return rankdata(upper_triangle_rdm(data), method="average")


def rank_correlation(first: np.ndarray, second: np.ndarray) -> float:
    real_rank = np.asarray(first, dtype=np.float64)
    pred_rank = np.asarray(second, dtype=np.float64)
    real_rank -= real_rank.mean()
    pred_rank -= pred_rank.mean()
    denominator = np.sqrt(np.sum(real_rank ** 2) * np.sum(pred_rank ** 2))
    return float(np.sum(real_rank * pred_rank) / denominator) if denominator > 0 else float("nan")


def load_heldout_real(workspace: Path, output_dir: Path, subject: int, hemisphere: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    feature_dir = output_dir / "features" / "vit_b32_patch_pca_benchmark_v2" / f"subj{subject:02d}"
    heldout = np.load(feature_dir / "heldout_indices.npy")
    prf_path = workspace / "nsd_prf" / f"subj{subject:02d}" / "processed" / f"{hemisphere}_prf_challenge.npz"
    reliable, visual_roi = reliable_visual_mask(prf_path, 10.0)
    responses, _, reliable_vertices = load_ordered_responses(
        workspace, output_dir, subject, hemisphere, reliable
    )
    return responses[heldout], visual_roi[reliable_vertices], np.asarray(reliable_vertices)


def run_rsa(workspace: Path, output_dir: Path, subjects: list[int], methods: list[str]) -> dict:
    rows = []
    for subject in subjects:
        for hemisphere in ("lh", "rh"):
            real, roi_labels, reliable_vertices = load_heldout_real(workspace, output_dir, subject, hemisphere)
            roi_masks = {}
            real_ranks = {}
            for label, roi_name in ROI_NAMES.items():
                mask = roi_labels == label
                if int(mask.sum()) >= 3:
                    roi_masks[roi_name] = mask
                    real_ranks[roi_name] = rank_rdm(real[:, mask])
            for method in methods:
                prediction_path = output_dir / "encoding" / "benchmark_v2_rsa_predictions" / f"subj{subject:02d}" / method / f"{hemisphere}_prediction.npy"
                predicted = np.load(prediction_path, mmap_mode="r")
                if predicted.shape != real.shape:
                    raise ValueError(f"Shape mismatch for subj{subject:02d} {hemisphere} {method}: {predicted.shape} vs {real.shape}")
                for roi_name, mask in roi_masks.items():
                    rows.append({
                        "subject": subject,
                        "hemisphere": hemisphere,
                        "roi": roi_name,
                        "method": method,
                        "vertices": int(mask.sum()),
                        "rsa_spearman": rank_correlation(
                            real_ranks[roi_name], rank_rdm(predicted[:, mask])
                        ),
                    })

    for subject in subjects:
        for roi_name in ROI_ORDER:
            for method in methods:
                hemisphere_rows = [
                    row for row in rows
                    if row["subject"] == subject
                    and row["roi"] == roi_name
                    and row["method"] == method
                    and row["hemisphere"] in ("lh", "rh")
                ]
                if len(hemisphere_rows) != 2:
                    continue
                weights = np.asarray(
                    [row["vertices"] for row in hemisphere_rows], dtype=np.float64
                )
                rows.append({
                    "subject": subject,
                    "hemisphere": "bilateral",
                    "roi": roi_name,
                    "method": method,
                    "vertices": int(weights.sum()),
                    "rsa_spearman": float(np.average(
                        [row["rsa_spearman"] for row in hemisphere_rows],
                        weights=weights,
                    )),
                })

    contrast_pairs = {
        "adaptive_minus_fixed": ("adaptive", "fixed"),
        "fixed_minus_shuffled": ("fixed", "shuffled"),
        "adaptive_minus_clip2brain_vit_b32": (
            "adaptive", "clip2brain_vit_b32"
        ),
        "adaptive_minus_clip2brain_rn50": (
            "adaptive", "clip2brain_rn50"
        ),
        "adaptive_minus_imagenet_resnet50": (
            "adaptive", "imagenet_resnet50"
        ),
        "adaptive_minus_dinov2_vits14": (
            "adaptive", "dinov2_vits14"
        ),
    }
    by_contrast = []
    for subject in subjects:
        for hemisphere in ("lh", "rh", "bilateral"):
            for roi_name in ROI_ORDER:
                values = {
                    row["method"]: row["rsa_spearman"]
                    for row in rows
                    if row["subject"] == subject and row["hemisphere"] == hemisphere and row["roi"] == roi_name
                }
                for contrast, (left, right) in contrast_pairs.items():
                    if left in values and right in values:
                        by_contrast.append({
                            "subject": subject,
                            "hemisphere": hemisphere,
                            "roi": roi_name,
                            "contrast": contrast,
                            "delta": values[left] - values[right],
                        })

    def exact_sign_flip(values: np.ndarray) -> float:
        observed = abs(float(np.mean(values)))
        signs = np.asarray(list(itertools.product((-1.0, 1.0), repeat=values.size)))
        permuted = np.abs((signs * values).mean(axis=1))
        return float(np.mean(permuted >= observed - 1e-15))

    summary = {
        "status": "complete",
        "protocol_id": PROTOCOL_ID,
        "subjects": subjects,
        "methods": methods,
        "metric": "Spearman correlation of correlation-distance RDM upper triangles",
        "bilateral_aggregation": "reliable-vertex-count-weighted hemisphere RSA",
        "rows": rows,
        "contrast_statistics": [],
    }
    rng = np.random.default_rng(42)
    for hemisphere in ("lh", "rh", "bilateral"):
        for contrast in contrast_pairs:
            family = []
            for roi_name in ROI_ORDER:
                values = np.asarray([
                    row["delta"] for row in by_contrast
                    if row["hemisphere"] == hemisphere
                    and row["roi"] == roi_name
                    and row["contrast"] == contrast
                ], dtype=np.float64)
                if values.size != len(subjects):
                    continue
                bootstrap_indices = rng.integers(
                    0, values.size, size=(100_000, values.size)
                )
                standard_deviation = float(values.std(ddof=1))
                family.append({
                    "hemisphere": hemisphere,
                    "roi": roi_name,
                    "contrast": contrast,
                    "mean_delta": float(values.mean()),
                    "subject_sd": standard_deviation,
                    "bootstrap_95_ci": [float(x) for x in np.quantile(
                        values[bootstrap_indices].mean(axis=1), [0.025, 0.975]
                    )],
                    "exact_two_sided_sign_flip_p": exact_sign_flip(values),
                    "paired_dz": (
                        float(values.mean() / standard_deviation)
                        if standard_deviation > 0 else None
                    ),
                    "positive_subjects": int(np.sum(values > 0)),
                })
            if family:
                order = np.argsort([
                    row["exact_two_sided_sign_flip_p"] for row in family
                ])
                running = 0.0
                adjusted = np.empty(len(family), dtype=np.float64)
                for rank, index in enumerate(order):
                    running = max(
                        running,
                        (len(family) - rank)
                        * family[index]["exact_two_sided_sign_flip_p"],
                    )
                    adjusted[index] = min(running, 1.0)
                for row, holm_p in zip(family, adjusted):
                    row["holm_p_across_7_rois"] = float(holm_p)
                summary["contrast_statistics"].extend(family)
    return summary


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=root)
    parser.add_argument("--output-dir", type=Path, default=root / "clip2brain_results")
    parser.add_argument("--subjects", default="1,2,3,4,5,6,7,8")
    parser.add_argument(
        "--methods",
        default=(
            "adaptive,fixed,shuffled,clip2brain_vit_b32,clip2brain_rn50,"
            "imagenet_resnet50,dinov2_vits14"
        ),
    )
    parser.add_argument(
        "--analysis-dir-name",
        default="benchmark_v2_rsa_analysis_7models",
        help="Directory name under encoding/ for RSA tables and statistics.",
    )
    parser.add_argument("--image-batch-size", type=int, default=1000)
    parser.add_argument("--target-batch-size", type=int, default=64)
    parser.add_argument("--alpha-batch-size", type=int, default=1)
    parser.add_argument("--recover-only", action="store_true")
    args = parser.parse_args()
    workspace = args.workspace.resolve()
    output_dir = args.output_dir.resolve()
    subjects = [int(x) for x in args.subjects.split(",")]
    methods = [x.strip() for x in args.methods.split(",")]
    for method in methods:
        if method not in METHOD_ROOTS:
            raise ValueError(f"Unsupported method: {method}")
    for subject in subjects:
        for method in methods:
            recover_predictions(
                workspace, output_dir, subject, method,
                args.image_batch_size, args.target_batch_size, args.alpha_batch_size,
            )
    if not args.recover_only:
        summary = run_rsa(workspace, output_dir, subjects, methods)
        destination = output_dir / "encoding" / args.analysis_dir_name
        destination.mkdir(parents=True, exist_ok=True)
        (destination / "rsa_statistics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        with (destination / "rsa_per_subject.csv").open("w", encoding="utf-8", newline="") as handle:
            fieldnames = ["subject", "hemisphere", "roi", "method", "vertices", "rsa_spearman"]
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(summary["rows"])
        with (destination / "rsa_contrasts.csv").open(
            "w", encoding="utf-8", newline=""
        ) as handle:
            fieldnames = list(summary["contrast_statistics"][0])
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(summary["contrast_statistics"])
        print(json.dumps([
            row for row in summary["contrast_statistics"]
            if row["hemisphere"] == "bilateral"
        ], indent=2))


if __name__ == "__main__":
    main()
