"""pRF-guided CLIP patch-token encoding for Algonauts visual cortex."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import clip
import joblib
import numpy as np
import torch
import torchextractor as tx
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
from tqdm import tqdm

from reproduce_algonauts import (
    atomic_save_npy,
    fit_hemisphere as fit_ridge_hemisphere,
    image_key,
    load_fmri,
    subject_paths,
    write_json,
)
from reproduce_roi_banded import (
    ImagePathDataset,
    LAYER_NAMES,
    MODEL_NAME as DEFAULT_MODEL_NAME,
    MODULE_NAMES,
    feature_root,
)


MODEL_NAME = DEFAULT_MODEL_NAME
MODEL_CONFIGS = {
    "ViT-B/32": {"slug": "vit_b32", "patch_grid": 7},
    "ViT-B/16": {"slug": "vit_b16", "patch_grid": 14},
}
PATCH_GRID = 7
PATCH_COUNT = PATCH_GRID * PATCH_GRID
STIMULUS_DEGREES = 8.4
VISUAL_ROI_NAMES = {
    0: "unknown",
    1: "V1v",
    2: "V1d",
    3: "V2v",
    4: "V2d",
    5: "V3v",
    6: "V3d",
    7: "hV4",
}


def model_config(model_name: str) -> dict[str, object]:
    try:
        return MODEL_CONFIGS[model_name]
    except KeyError as error:
        supported = ", ".join(MODEL_CONFIGS)
        raise ValueError(f"Unsupported patch model {model_name!r}; choose {supported}") from error


def patch_feature_root(
    output_dir: Path,
    subject: int,
    split_seed: int = 42,
    model_name: str = MODEL_NAME,
) -> Path:
    slug = str(model_config(model_name)["slug"])
    if split_seed == 42:
        return output_dir / "features" / f"{slug}_patch_pca" / f"subj{subject:02d}"
    return (
        output_dir
        / "features"
        / f"{slug}_patch_pca_splits"
        / f"subj{subject:02d}"
        / f"seed_{split_seed:04d}"
    )


def result_root(
    output_dir: Path,
    subject: int,
    pooling_mode: str,
    templates: int,
    split_seed: int = 42,
    model_name: str = MODEL_NAME,
) -> Path:
    slug = str(model_config(model_name)["slug"])
    methods = {
        "prf": f"{slug}_prf_patch",
        "uniform": f"{slug}_patch_uniform",
        "shuffled": f"{slug}_prf_patch_shuffled",
        "mirror_x": f"{slug}_prf_patch_mirror_x",
        "mirror_y": f"{slug}_prf_patch_mirror_y",
        "rotate_180": f"{slug}_prf_patch_rotate_180",
        "center_only": f"{slug}_prf_patch_center_only",
        "size_only": f"{slug}_prf_patch_size_only",
    }
    method = methods[pooling_mode]
    if pooling_mode != "uniform" and templates != 16:
        method = f"{method}_k{templates:02d}"
    if split_seed != 42:
        method = f"{method}_split_seed{split_seed:04d}"
    return output_dir / "encoding" / method / f"subj{subject:02d}"


def evaluation_split(n_samples: int, test_size: float, seed: int):
    indices = np.arange(n_samples)
    return train_test_split(indices, test_size=test_size, random_state=seed)


def patch_tokens(
    extractor: tx.Extractor,
    images: torch.Tensor,
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    final, activations = extractor(images)
    outputs = {}
    for layer_name, module_name in zip(LAYER_NAMES[:-1], MODULE_NAMES):
        activation = activations[module_name]
        # OpenAI CLIP ViT blocks return [tokens, batch, channels].
        outputs[layer_name] = activation[1:].permute(1, 0, 2).float()
    return outputs, final.float()


def image_loader(image_paths: list[Path], preprocess, batch_size: int, num_workers: int):
    return DataLoader(
        ImagePathDataset(image_paths, preprocess),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )


def extract_patch_features(
    workspace: Path,
    output_dir: Path,
    subject: int,
    batch_size: int,
    num_workers: int,
    pca_components: int,
    pca_sample_tokens: int,
    seed: int,
    test_size: float,
    force: bool,
    model_name: str = MODEL_NAME,
) -> None:
    config = model_config(model_name)
    patch_grid = int(config["patch_grid"])
    patch_count = patch_grid * patch_grid
    paths = subject_paths(workspace, subject)
    image_paths = list(paths["train_images"]) + list(paths["test_images"])
    image_ids = [image_key(path)[1] for path in image_paths]
    train_count = len(paths["train_images"])
    test_count = len(paths["test_images"])
    if model_name == MODEL_NAME:
        multilayer_manifest = json.loads(
            (feature_root(output_dir, subject) / "manifest.json").read_text(
                encoding="utf-8"
            )
        )
        expected_ids = (
            multilayer_manifest["train_nsd_ids"]
            + multilayer_manifest["test_nsd_ids"]
        )
        if image_ids != expected_ids:
            raise ValueError("Patch extraction image order differs from multi-layer cache")

    destination = patch_feature_root(output_dir, subject, seed, model_name)
    manifest_path = destination / "manifest.json"
    expected = {
        "subject": subject,
        "model": model_name,
        "layers": list(LAYER_NAMES[:-1]),
        "representation": f"{patch_grid}x{patch_grid}_patch_tokens_training_only_pca",
        "samples": len(image_paths),
        "patch_grid": patch_grid,
        "pca_components": pca_components,
        "pca_sample_tokens": pca_sample_tokens,
        "seed": seed,
        "test_size": test_size,
        "nsd_ids": image_ids,
    }
    save_local_final = model_name != MODEL_NAME
    if save_local_final:
        expected["train_count"] = train_count
        expected["test_count"] = test_count
        expected["final_representation"] = "visual_projection"
    patch_files = [
        destination / f"all_{name}_patch_pca.npy" for name in LAYER_NAMES[:-1]
    ]
    final_file = destination / "all_final.npy"
    expected_files = patch_files + ([final_file] if save_local_final else [])
    pca_files = [destination / "pca" / f"{name}.joblib" for name in LAYER_NAMES[:-1]]
    if not force and manifest_path.exists() and all(path.exists() for path in expected_files):
        if json.loads(manifest_path.read_text(encoding="utf-8")) == expected:
            print(f"subj{subject:02d}: valid patch-token cache found, skipping")
            return
    if not force and all(path.exists() for path in expected_files) and all(
        path.exists() for path in pca_files
    ):
        expected_shape = (len(image_paths), patch_count, pca_components)
        arrays = [np.load(path, mmap_mode="r") for path in patch_files]
        cache_valid = all(
            array.shape == expected_shape
            and array.dtype == np.float16
            and np.isfinite(array[::257]).all()
            for array in arrays
        )
        del arrays
        if save_local_final:
            final_array = np.load(final_file, mmap_mode="r")
            cache_valid = (
                cache_valid
                and final_array.shape[0] == len(image_paths)
                and final_array.dtype == np.float32
                and np.isfinite(final_array[::257]).all()
            )
            del final_array
        if cache_valid:
            write_json(manifest_path, expected)
            print(f"subj{subject:02d}: recovered complete patch-token cache")
            return

    destination.mkdir(parents=True, exist_ok=True)
    pca_dir = destination / "pca"
    pca_dir.mkdir(parents=True, exist_ok=True)
    train_indices, _ = evaluation_split(len(image_paths), test_size, seed)
    rng = np.random.RandomState(seed)
    sample_images = rng.choice(train_indices, size=pca_sample_tokens, replace=True)
    sample_patches = rng.randint(0, patch_count, size=pca_sample_tokens)
    order = np.argsort(sample_images, kind="stable")
    sample_images = sample_images[order]
    sample_patches = sample_patches[order]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, preprocess = clip.load(model_name, device=device)
    model.eval()
    extractor = tx.Extractor(model.visual, list(MODULE_NAMES))
    loader = image_loader(image_paths, preprocess, batch_size, num_workers)
    samples = {name: [] for name in LAYER_NAMES[:-1]}
    cursor = 0
    with torch.inference_mode():
        for images in tqdm(loader, desc="Patch PCA sample", unit="batch"):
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
    for name in LAYER_NAMES[:-1]:
        values = np.concatenate(samples[name], axis=0).astype(np.float32)
        if values.shape[0] != pca_sample_tokens:
            raise ValueError(f"{name}: expected {pca_sample_tokens} PCA samples")
        pca = PCA(
            n_components=pca_components,
            whiten=True,
            svd_solver="randomized",
            random_state=seed,
        )
        pca.fit(values)
        pcas[name] = pca
        joblib.dump(pca, pca_dir / f"{name}.joblib")
        print(
            f"{name}: patch PCA {values.shape[1]} -> {pca_components}, "
            f"variance={pca.explained_variance_ratio_.sum():.4f}"
        )
    del samples

    maps = {}
    temporary_paths = {}
    for name in LAYER_NAMES[:-1]:
        final_path = destination / f"all_{name}_patch_pca.npy"
        temporary = final_path.with_suffix(final_path.suffix + ".tmp")
        temporary_paths[name] = (temporary, final_path)
        maps[name] = np.lib.format.open_memmap(
            temporary,
            mode="w+",
            dtype=np.float16,
            shape=(len(image_paths), patch_count, pca_components),
        )

    final_map = None
    final_temporary = None
    if save_local_final:
        final_temporary = final_file.with_suffix(final_file.suffix + ".tmp")
        final_map = np.lib.format.open_memmap(
            final_temporary,
            mode="w+",
            dtype=np.float32,
            shape=(len(image_paths), int(model.visual.output_dim)),
        )

    loader = image_loader(image_paths, preprocess, batch_size, num_workers)
    cursor = 0
    with torch.inference_mode():
        for images in tqdm(loader, desc="Patch PCA transform", unit="batch"):
            images = images.to(device, non_blocking=True).to(model.dtype)
            tokens, final = patch_tokens(extractor, images)
            stop = cursor + images.shape[0]
            for name, values in tokens.items():
                flat = values.cpu().numpy().reshape(-1, values.shape[-1])
                reduced = pcas[name].transform(flat).reshape(
                    images.shape[0], patch_count, pca_components
                )
                maps[name][cursor:stop] = reduced.astype(np.float16)
            if final_map is not None:
                final_map[cursor:stop] = final.cpu().numpy().astype(np.float32)
            cursor = stop
    for values in maps.values():
        values.flush()
    del values
    maps.clear()
    if final_map is not None:
        final_map.flush()
        del final_map
    gc.collect()
    for name in LAYER_NAMES[:-1]:
        temporary, final_path = temporary_paths[name]
        temporary.replace(final_path)
    if final_temporary is not None:
        final_temporary.replace(final_file)
    write_json(manifest_path, expected)


def patch_centers(patch_grid: int = PATCH_GRID) -> np.ndarray:
    patch_width = STIMULUS_DEGREES / patch_grid
    horizontal = np.linspace(
        -STIMULUS_DEGREES / 2 + patch_width / 2,
        STIMULUS_DEGREES / 2 - patch_width / 2,
        patch_grid,
    )
    # Image rows run top-to-bottom; visual-field y is positive upward.
    vertical = horizontal[::-1]
    x, y = np.meshgrid(horizontal, vertical)
    return np.column_stack([x.reshape(-1), y.reshape(-1)]).astype(np.float32)


def gaussian_patch_weights(
    prf: np.lib.npyio.NpzFile,
    pooling_mode: str = "prf",
    fixed_size: float | None = None,
    patch_grid: int = PATCH_GRID,
) -> np.ndarray:
    centers = patch_centers(patch_grid)
    x = prf["x_degrees"].astype(np.float32)[:, None]
    y = prf["y_degrees"].astype(np.float32)[:, None]
    if pooling_mode in ("mirror_x", "rotate_180"):
        x = -x
    if pooling_mode in ("mirror_y", "rotate_180"):
        y = -y
    if pooling_mode == "size_only":
        x = np.zeros_like(x)
        y = np.zeros_like(y)
    size = prf["size"].astype(np.float32)[:, None]
    if pooling_mode == "center_only":
        if fixed_size is None or not np.isfinite(fixed_size) or fixed_size <= 0:
            raise ValueError("center_only requires a positive finite fixed_size")
        size = np.full_like(size, fixed_size)
    patch_width = STIMULUS_DEGREES / patch_grid
    effective_sigma = np.sqrt(np.maximum(size, 1e-3) ** 2 + patch_width**2 / 12)
    squared_distance = (x - centers[None, :, 0]) ** 2 + (y - centers[None, :, 1]) ** 2
    logits = -squared_distance / (2 * effective_sigma**2)
    logits -= np.max(logits, axis=1, keepdims=True)
    weights = np.exp(logits)
    weights /= weights.sum(axis=1, keepdims=True)
    return weights.astype(np.float32)


def metric_delta(current: np.ndarray, reference: np.ndarray, mask: np.ndarray):
    delta = current[mask] - reference[mask]
    return {
        "mean_delta": float(np.nanmean(delta)),
        "fraction_improved": float(np.nanmean(delta > 0)),
    }


def fit_subject(
    workspace: Path,
    output_dir: Path,
    prf_dir: Path,
    subject: int,
    seed: int,
    cluster_seed: int,
    test_size: float,
    templates: int,
    pooling_mode: str,
    prf_r2_threshold: float,
    folds: int,
    n_alphas: int,
    target_batch_size: int,
    alpha_batch_size: int,
    save_weights: bool,
    model_name: str = MODEL_NAME,
) -> None:
    config = model_config(model_name)
    patch_grid = int(config["patch_grid"])
    patch_count = patch_grid * patch_grid
    patch_source = patch_feature_root(output_dir, subject, seed, model_name)
    patch_manifest = json.loads(
        (patch_source / "manifest.json").read_text(encoding="utf-8")
    )
    patch_arrays = {
        name: np.load(patch_source / f"all_{name}_patch_pca.npy", mmap_mode="r")
        for name in LAYER_NAMES[:-1]
    }
    local_final_path = patch_source / "all_final.npy"
    if local_final_path.exists():
        final_all = np.asarray(np.load(local_final_path, mmap_mode="r"), dtype=np.float32)
        train_count = int(patch_manifest["train_count"])
        test_count = int(patch_manifest["test_count"])
        image_ids = np.asarray(patch_manifest["nsd_ids"], dtype=np.int32)
    else:
        multilayer_source = feature_root(output_dir, subject)
        multilayer_manifest = json.loads(
            (multilayer_source / "manifest.json").read_text(encoding="utf-8")
        )
        final_all = np.concatenate(
            [
                np.load(multilayer_source / "train_final.npy"),
                np.load(multilayer_source / "test_final.npy"),
            ],
            axis=0,
        ).astype(np.float32)
        train_count = int(multilayer_manifest["train_count"])
        test_count = int(multilayer_manifest["test_count"])
        image_ids = np.asarray(
            multilayer_manifest["train_nsd_ids"]
            + multilayer_manifest["test_nsd_ids"],
            dtype=np.int32,
        )
    if patch_manifest["nsd_ids"] != image_ids.tolist():
        raise ValueError("Patch-token and final-feature image order differs")
    train_indices, heldout_indices = evaluation_split(final_all.shape[0], test_size, seed)
    alphas = np.logspace(-8, 10, n_alphas, dtype=np.float32)
    destination = result_root(
        output_dir,
        subject,
        pooling_mode,
        templates,
        split_seed=seed,
        model_name=model_name,
    )
    destination.mkdir(parents=True, exist_ok=True)
    atomic_save_npy(destination / "heldout_indices.npy", heldout_indices)
    atomic_save_npy(destination / "heldout_nsd_ids.npy", image_ids[heldout_indices])

    summaries = {}
    for hemisphere in ("lh", "rh"):
        prf = np.load(prf_dir / f"{hemisphere}_prf_challenge.npz")
        measured_weights = gaussian_patch_weights(prf, patch_grid=patch_grid)
        reliable = (
            np.isfinite(measured_weights).all(axis=1)
            & (prf["visual_roi"] > 0)
            & (prf["r2"] >= prf_r2_threshold)
            & (prf["size"] > 0)
        )
        routing_parameters: dict[str, object] = {"mode": pooling_mode}
        fixed_size = None
        if pooling_mode == "center_only":
            fixed_size = float(np.median(prf["size"][reliable]))
            routing_parameters["fixed_size_degrees"] = fixed_size
        elif pooling_mode == "size_only":
            routing_parameters["fixed_center_degrees"] = [0.0, 0.0]
        weights = gaussian_patch_weights(
            prf,
            pooling_mode=pooling_mode,
            fixed_size=fixed_size,
            patch_grid=patch_grid,
        )
        reliable_vertices = np.flatnonzero(reliable)
        if pooling_mode == "uniform":
            effective_templates = 1
            assignments = np.zeros(reliable_vertices.size, dtype=np.int32)
            template_weights = np.full(
                (1, patch_count), 1.0 / patch_count, dtype=np.float32
            )
            kmeans = None
        else:
            effective_templates = templates
            kmeans = KMeans(
                n_clusters=effective_templates,
                random_state=cluster_seed,
                n_init=20,
                algorithm="lloyd",
            )
            assignments = kmeans.fit_predict(weights[reliable_vertices])
            template_weights = kmeans.cluster_centers_.astype(np.float32)
            template_weights = np.maximum(template_weights, 0)
            template_weights /= template_weights.sum(axis=1, keepdims=True)
            if pooling_mode == "shuffled":
                shuffle_rng = np.random.RandomState(
                    cluster_seed + (0 if hemisphere == "lh" else 1)
                )
                assignments = shuffle_rng.permutation(assignments)

        train_fmri, test_fmri, noise_ceiling = load_fmri(
            workspace, subject, hemisphere
        )
        vertex_count = int(train_fmri.shape[1])
        if test_fmri.shape[1] != vertex_count or weights.shape[0] != vertex_count:
            raise ValueError(
                f"fMRI/pRF vertex mismatch for subj{subject:02d} {hemisphere}: "
                f"train={train_fmri.shape[1]}, test={test_fmri.shape[1]}, "
                f"pRF={weights.shape[0]}"
            )
        # Regression only uses reliable V1-hV4 vertices. Keeping this response
        # matrix compact avoids duplicating the full cortical response array.
        y_all = np.empty(
            (train_count + test_count, reliable_vertices.size), dtype=np.float32
        )
        y_all[:train_count] = train_fmri[:train_count, reliable_vertices]
        y_all[train_count:] = test_fmri[:test_count, reliable_vertices]
        if y_all.shape[0] != final_all.shape[0]:
            raise ValueError(
                f"Feature/fMRI row mismatch for subj{subject:02d} {hemisphere}: "
                f"{final_all.shape[0]} features versus {y_all.shape[0]} responses"
            )
        correlations = np.full(vertex_count, np.nan, dtype=np.float32)
        r2_scores = np.full(vertex_count, np.nan, dtype=np.float32)
        vertex_templates = np.full(vertex_count, -1, dtype=np.int16)
        template_summaries = {}

        for template in range(effective_templates):
            local_vertices = np.flatnonzero(assignments == template)
            vertices = reliable_vertices[local_vertices]
            vertex_templates[vertices] = template
            pooled_groups = []
            for name in LAYER_NAMES[:-1]:
                patch_array = patch_arrays[name]
                pooled = np.empty(
                    (patch_array.shape[0], patch_array.shape[2]), dtype=np.float32
                )
                for image_start in range(0, patch_array.shape[0], 1000):
                    image_stop = min(image_start + 1000, patch_array.shape[0])
                    patch_values = np.asarray(
                        patch_array[image_start:image_stop], dtype=np.float32
                    )
                    pooled[image_start:image_stop] = np.einsum(
                        "npd,p->nd",
                        patch_values,
                        template_weights[template],
                        optimize=True,
                    )
                    del patch_values
                pooled_groups.append(pooled)
            x_all = np.concatenate(pooled_groups + [final_all], axis=1).astype(
                np.float32, copy=False
            )
            cluster_destination = destination / hemisphere / f"template_{template:02d}"
            print(
                f"{hemisphere}/template_{template:02d}: {vertices.size} vertices, "
                f"{x_all.shape[1]} features"
            )
            fit_ridge_hemisphere(
                x_train=x_all[train_indices],
                x_test=x_all[heldout_indices],
                y_train=y_all[np.ix_(train_indices, local_vertices)],
                y_test=y_all[np.ix_(heldout_indices, local_vertices)],
                noise_ceiling=noise_ceiling[vertices],
                alphas=alphas,
                folds=folds,
                target_batch_size=target_batch_size,
                alpha_batch_size=alpha_batch_size,
                output_path=cluster_destination,
                save_weights=save_weights,
                save_predictions=False,
            )
            cluster_metrics = np.load(cluster_destination / "metrics.npz")
            correlations[vertices] = cluster_metrics["correlation"]
            r2_scores[vertices] = cluster_metrics["r2"]
            template_summaries[f"template_{template:02d}"] = {
                "vertices": int(vertices.size),
                "mean_correlation": float(np.nanmean(cluster_metrics["correlation"])),
                "mean_r2": float(np.nanmean(cluster_metrics["r2"])),
                "patch_weights": template_weights[template].astype(float).tolist(),
            }
            del x_all, pooled_groups
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        hemisphere_destination = destination / hemisphere
        np.savez_compressed(
            hemisphere_destination / "metrics.npz",
            correlation=correlations,
            r2=r2_scores,
            noise_ceiling=np.asarray(noise_ceiling, dtype=np.float32),
            reliable_mask=reliable,
            visual_roi=prf["visual_roi"],
            prf_r2=prf["r2"],
            vertex_templates=vertex_templates,
            template_weights=template_weights,
            patch_centers_degrees=patch_centers(patch_grid),
        )
        if kmeans is not None:
            joblib.dump(kmeans, hemisphere_destination / "prf_weight_kmeans.joblib")

        reference_roots = {}
        if seed == 42 and model_name == MODEL_NAME:
            reference_roots = {
                "raw_final": output_dir
                / "encoding"
                / "vit_b32"
                / f"subj{subject:02d}",
                "unstructured": output_dir
                / "encoding"
                / "vit_b32_multilayer_unstructured"
                / f"subj{subject:02d}",
                "roi_banded": output_dir
                / "encoding"
                / "vit_b32_roi_banded_residual"
                / f"subj{subject:02d}",
            }
        if pooling_mode != "prf":
            reference_roots["prf_patch"] = result_root(
                output_dir,
                subject,
                "prf",
                templates,
                split_seed=seed,
                model_name=model_name,
            )
        comparisons = {}
        for name, root in reference_roots.items():
            reference_path = root / hemisphere / "metrics.npz"
            if not reference_path.exists():
                print(f"{hemisphere}: optional reference {name} not found, skipping")
                continue
            reference = np.load(reference_path)
            comparisons[name] = {
                "correlation": metric_delta(
                    correlations, reference["correlation"], reliable
                ),
                "r2": metric_delta(r2_scores, reference["r2"], reliable),
            }

        roi_summary = {}
        for label, name in VISUAL_ROI_NAMES.items():
            roi_mask = reliable & (prf["visual_roi"] == label)
            if not np.any(roi_mask):
                continue
            roi_summary[name] = {
                "label": label,
                "vertices": int(roi_mask.sum()),
                "mean_correlation": float(np.nanmean(correlations[roi_mask])),
                "mean_r2": float(np.nanmean(r2_scores[roi_mask])),
            }
        summaries[hemisphere] = {
            "vertices": vertex_count,
            "reliable_visual_vertices": int(reliable.sum()),
            "routing_parameters": routing_parameters,
            "mean_correlation_reliable_visual": float(
                np.nanmean(correlations[reliable])
            ),
            "mean_r2_reliable_visual": float(np.nanmean(r2_scores[reliable])),
            "comparisons": comparisons,
            "roi_summary": roi_summary,
            "template_summary": template_summaries,
        }

    summary = {
        "subject": subject,
        "model": model_name,
        "method": {
            "prf": "prf_gaussian_patch_pooling_with_raw_final_residual",
            "uniform": "uniform_patch_pooling_with_raw_final_residual_control",
            "shuffled": "shuffled_prf_template_assignment_control",
            "mirror_x": "left_right_mirrored_prf_control",
            "mirror_y": "upper_lower_mirrored_prf_control",
            "rotate_180": "rotated_180_degree_prf_control",
            "center_only": "measured_prf_center_with_fixed_size_control",
            "size_only": "measured_prf_size_with_fixed_center_control",
        }[pooling_mode],
        "pooling_mode": pooling_mode,
        "official_solvers": ["sklearn.cluster.KMeans", "himalaya.ridge.RidgeCV"],
        "patch_layers": list(LAYER_NAMES[:-1]),
        "patch_grid": [patch_grid, patch_grid],
        "stimulus_degrees": STIMULUS_DEGREES,
        "pca_components_per_patch_layer": patch_manifest["pca_components"],
        "final_embedding_dimensions": int(final_all.shape[1]),
        "total_features_per_template": int(
            len(LAYER_NAMES[:-1]) * patch_manifest["pca_components"]
            + final_all.shape[1]
        ),
        "templates_per_hemisphere": 1 if pooling_mode == "uniform" else templates,
        "prf_r2_threshold": prf_r2_threshold,
        "seed": seed,
        "cluster_seed": cluster_seed,
        "samples": int(final_all.shape[0]),
        "response_samples": {
            "algonauts_training_split": train_count,
            "algonauts_test_split": test_count,
        },
        "train_samples": int(train_indices.size),
        "heldout_samples": int(heldout_indices.size),
        "folds": folds,
        "n_alphas": n_alphas,
        "hemispheres": summaries,
    }
    write_json(destination / "summary.json", summary)
    print(json.dumps(summary, indent=2))


def build_parser() -> argparse.ArgumentParser:
    workspace = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("extract", "fit", "run"))
    parser.add_argument("--workspace", type=Path, default=workspace)
    parser.add_argument(
        "--output-dir", type=Path, default=workspace / "clip2brain_results"
    )
    parser.add_argument(
        "--prf-dir",
        type=Path,
        default=None,
        help="Defaults to <workspace>/nsd_prf/subjXX/processed",
    )
    parser.add_argument("--subject", type=int, default=1)
    parser.add_argument(
        "--model",
        choices=tuple(MODEL_CONFIGS),
        default=MODEL_NAME,
        help="Official OpenAI CLIP visual backbone",
    )
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--pca-components", type=int, default=64)
    parser.add_argument("--pca-sample-tokens", type=int, default=16000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--cluster-seed",
        type=int,
        default=None,
        help="KMeans/shuffle seed; defaults to --seed",
    )
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--templates", type=int, default=16)
    parser.add_argument(
        "--pooling-mode",
        choices=(
            "prf",
            "uniform",
            "shuffled",
            "mirror_x",
            "mirror_y",
            "rotate_180",
            "center_only",
            "size_only",
        ),
        default="prf",
    )
    parser.add_argument("--prf-r2-threshold", type=float, default=10.0)
    parser.add_argument("--folds", type=int, default=7)
    parser.add_argument("--n-alphas", type=int, default=100)
    parser.add_argument("--target-batch-size", type=int, default=512)
    parser.add_argument("--alpha-batch-size", type=int, default=10)
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--save-weights", action=argparse.BooleanOptionalAction, default=True
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    workspace = args.workspace.resolve()
    output_dir = args.output_dir.resolve()
    prf_dir = (
        args.prf_dir
        or workspace / "nsd_prf" / f"subj{args.subject:02d}" / "processed"
    ).resolve()
    if args.command in ("extract", "run"):
        extract_patch_features(
            workspace=workspace,
            output_dir=output_dir,
            subject=args.subject,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            pca_components=args.pca_components,
            pca_sample_tokens=args.pca_sample_tokens,
            seed=args.seed,
            test_size=args.test_size,
            force=args.force,
            model_name=args.model,
        )
    if args.command in ("fit", "run"):
        fit_subject(
            workspace=workspace,
            output_dir=output_dir,
            prf_dir=prf_dir,
            subject=args.subject,
            seed=args.seed,
            cluster_seed=args.seed if args.cluster_seed is None else args.cluster_seed,
            test_size=args.test_size,
            templates=args.templates,
            pooling_mode=args.pooling_mode,
            prf_r2_threshold=args.prf_r2_threshold,
            folds=args.folds,
            n_alphas=args.n_alphas,
            target_batch_size=args.target_batch_size,
            alpha_batch_size=args.alpha_batch_size,
            save_weights=args.save_weights,
            model_name=args.model,
        )


if __name__ == "__main__":
    main()
