"""ROI-guided multi-layer CLIP encoding with Himalaya GroupRidgeCV.

The feature extraction follows the layer-hook approach used by Clip2Brain,
using torchextractor on OpenAI CLIP. The banded-ridge solver is provided by
Gallant Lab's Himalaya package; this file only handles data alignment, PCA,
ROI-level sharing, and evaluation.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import clip
import joblib
import numpy as np
import torch
import torchextractor as tx
from himalaya.backend import set_backend
from himalaya.kernel_ridge._random_search import generate_dirichlet_samples
from himalaya.ridge import GroupRidgeCV
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.model_selection import KFold, train_test_split
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from reproduce_algonauts import (
    atomic_save_npy,
    image_key,
    load_fmri,
    subject_paths,
    to_numpy,
    vertex_metrics,
    write_json,
)


MODEL_NAME = "ViT-B/32"
LAYER_INDICES = (2, 5, 8, 11)
LAYER_NAMES = tuple(f"layer_{index:02d}" for index in LAYER_INDICES) + ("final",)
MODULE_NAMES = tuple(f"transformer.resblocks.{index}" for index in LAYER_INDICES)
STREAM_NAMES = {
    0: "unknown",
    1: "early",
    2: "midventral",
    3: "midlateral",
    4: "midparietal",
    5: "ventral",
    6: "lateral",
    7: "parietal",
}


class ImagePathDataset(Dataset):
    def __init__(self, paths: list[Path], preprocess):
        self.paths = paths
        self.preprocess = preprocess

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> torch.Tensor:
        with Image.open(self.paths[index]) as image:
            return self.preprocess(image.convert("RGB"))


def feature_root(output_dir: Path, subject: int) -> Path:
    return output_dir / "features" / "vit_b32_multilayer" / f"subj{subject:02d}"


def result_root(output_dir: Path, subject: int, preserve_final: bool) -> Path:
    method = "vit_b32_roi_banded_residual" if preserve_final else "vit_b32_roi_banded"
    return output_dir / "encoding" / method / f"subj{subject:02d}"


def encode_layers(
    image_paths: list[Path],
    batch_size: int,
    num_workers: int,
) -> dict[str, np.ndarray]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, preprocess = clip.load(MODEL_NAME, device=device)
    model.eval()
    extractor = tx.Extractor(model.visual, list(MODULE_NAMES))
    loader = DataLoader(
        ImagePathDataset(image_paths, preprocess),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )
    outputs: dict[str, list[np.ndarray]] = {name: [] for name in LAYER_NAMES}
    with torch.inference_mode():
        for images in tqdm(loader, desc="Multi-layer CLIP", unit="batch"):
            images = images.to(device, non_blocking=True).to(model.dtype)
            final, activations = extractor(images)
            for layer_name, module_name in zip(LAYER_NAMES[:-1], MODULE_NAMES):
                # OpenAI CLIP ViT blocks return [tokens, batch, channels].
                cls_token = activations[module_name][0]
                outputs[layer_name].append(cls_token.float().cpu().numpy())
            outputs["final"].append(final.float().cpu().numpy())
    return {name: np.concatenate(parts, axis=0) for name, parts in outputs.items()}


def extract_features(
    workspace: Path,
    output_dir: Path,
    subject: int,
    batch_size: int,
    num_workers: int,
    limit: int | None,
    force: bool,
) -> None:
    paths = subject_paths(workspace, subject)
    train_images = list(paths["train_images"])
    test_images = list(paths["test_images"])
    if limit is not None:
        train_images = train_images[:limit]
        test_images = test_images[:limit]
    destination = feature_root(output_dir, subject)
    manifest_path = destination / "manifest.json"
    expected = {
        "subject": subject,
        "model": MODEL_NAME,
        "layers": list(LAYER_INDICES),
        "representation": "cls_token",
        "train_count": len(train_images),
        "test_count": len(test_images),
        "train_nsd_ids": [image_key(path)[1] for path in train_images],
        "test_nsd_ids": [image_key(path)[1] for path in test_images],
    }
    expected_files = [
        destination / f"{split}_{name}.npy"
        for split in ("train", "test")
        for name in LAYER_NAMES
    ]
    if not force and manifest_path.exists() and all(path.exists() for path in expected_files):
        current = json.loads(manifest_path.read_text(encoding="utf-8"))
        if current == expected:
            print(f"subj{subject:02d}: valid multi-layer cache found, skipping")
            return

    destination.mkdir(parents=True, exist_ok=True)
    for split, images in (("train", train_images), ("test", test_images)):
        print(f"subj{subject:02d}: extracting {split} layers for {len(images)} images")
        features = encode_layers(images, batch_size, num_workers)
        for name, values in features.items():
            atomic_save_npy(destination / f"{split}_{name}.npy", values.astype(np.float32))
            print(f"  {split}/{name}: {values.shape}")
    write_json(manifest_path, expected)


def make_candidates(n_groups: int, n_random: int, seed: int) -> np.ndarray:
    set_backend("numpy")
    random_candidates = to_numpy(
        generate_dirichlet_samples(
            n_samples=n_random,
            n_kernels=n_groups,
            concentration=[0.1, 1.0, np.inf],
            random_state=seed,
        )
    )
    candidates = np.vstack(
        [np.full((1, n_groups), 1.0 / n_groups), np.eye(n_groups), random_candidates]
    )
    # Exact zero-scaled groups create repeated zero singular values and can
    # make CUDA SVD fail. This preserves near winner-take-all candidates while
    # keeping every official GroupRidgeCV design matrix full rank.
    candidates = np.maximum(candidates, 1e-4)
    candidates = np.unique(np.round(candidates, decimals=8), axis=0)
    candidates /= candidates.sum(axis=1, keepdims=True)
    return candidates.astype(np.float32)


def load_layer_features(source: Path) -> tuple[list[np.ndarray], list[np.ndarray], dict]:
    manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    train = [np.load(source / f"train_{name}.npy") for name in LAYER_NAMES]
    test = [np.load(source / f"test_{name}.npy") for name in LAYER_NAMES]
    return train, test, manifest


def fit_pca_groups(
    all_groups: list[np.ndarray],
    train_indices: np.ndarray,
    n_components: int,
    seed: int,
    destination: Path,
    preserve_final: bool,
) -> list[np.ndarray]:
    transformed = []
    pca_dir = destination / "pca"
    pca_dir.mkdir(parents=True, exist_ok=True)
    for name, values in zip(LAYER_NAMES, all_groups):
        if preserve_final and name == "final":
            transformed.append(values.astype(np.float32, copy=False))
            print(f"{name}: preserving raw {values.shape[1]}-D embedding")
            continue
        components = min(n_components, values.shape[1], train_indices.size - 1)
        pca = PCA(
            n_components=components,
            whiten=True,
            svd_solver="randomized",
            random_state=seed,
        )
        pca.fit(values[train_indices])
        reduced = pca.transform(values).astype(np.float32)
        transformed.append(reduced)
        joblib.dump(pca, pca_dir / f"{name}.joblib")
        print(
            f"{name}: {values.shape[1]} -> {components}, "
            f"variance={pca.explained_variance_ratio_.sum():.4f}"
        )
    return transformed


def load_stream_mask(workspace: Path, subject: int, hemisphere: str) -> np.ndarray:
    root = Path(subject_paths(workspace, subject)["root"])
    return np.load(root / "roi_masks" / f"{hemisphere}.streams_challenge_space.npy")


def choose_roi_candidates(
    x_train: list[np.ndarray],
    y_train: np.ndarray,
    stream_mask: np.ndarray,
    candidates: np.ndarray,
    alphas: np.ndarray,
    folds: int,
    sample_targets: int,
    target_batch_size: int,
    alpha_batch_size: int,
    seed: int,
) -> tuple[dict[int, int], dict[int, list[float]]]:
    rng = np.random.RandomState(seed)
    selected_columns = []
    roi_slices: dict[int, slice] = {}
    cursor = 0
    for label in sorted(STREAM_NAMES):
        vertices = np.flatnonzero(stream_mask == label)
        count = min(sample_targets, vertices.size)
        chosen = np.sort(rng.choice(vertices, size=count, replace=False))
        selected_columns.append(chosen)
        roi_slices[label] = slice(cursor, cursor + count)
        cursor += count
    selection_targets = np.concatenate(selected_columns)
    model = GroupRidgeCV(
        groups="input",
        fit_intercept=True,
        cv=KFold(n_splits=folds, shuffle=False),
        random_state=seed,
        Y_in_cpu=False,
        solver_params={
            "n_iter": candidates,
            "alphas": alphas,
            "n_targets_batch": target_batch_size,
            "n_targets_batch_refit": target_batch_size,
            "n_alphas_batch": alpha_batch_size,
            "progress_bar": True,
        },
    )
    model.fit(x_train, y_train[:, selection_targets])
    cv_scores = to_numpy(model.cv_scores_)
    choices = {}
    score_summary = {}
    for label, target_slice in roi_slices.items():
        mean_scores = np.nanmean(cv_scores[:, target_slice], axis=1)
        choices[label] = int(np.nanargmax(mean_scores))
        score_summary[label] = mean_scores.astype(float).tolist()
    return choices, score_summary


def fit_hemisphere(
    x_train: list[np.ndarray],
    x_test: list[np.ndarray],
    y_train: np.ndarray,
    y_test: np.ndarray,
    noise_ceiling: np.ndarray,
    stream_mask: np.ndarray,
    candidates: np.ndarray,
    alphas: np.ndarray,
    folds: int,
    sample_targets: int,
    target_batch_size: int,
    alpha_batch_size: int,
    seed: int,
    destination: Path,
) -> dict[str, object]:
    backend_name = "torch_cuda" if torch.cuda.is_available() else "numpy"
    set_backend(backend_name)
    choices, selection_scores = choose_roi_candidates(
        x_train=x_train,
        y_train=y_train,
        stream_mask=stream_mask,
        candidates=candidates,
        alphas=alphas,
        folds=folds,
        sample_targets=sample_targets,
        target_batch_size=target_batch_size,
        alpha_batch_size=alpha_batch_size,
        seed=seed,
    )
    n_targets = y_train.shape[1]
    correlations = np.full(n_targets, np.nan, dtype=np.float32)
    r2_scores = np.full(n_targets, np.nan, dtype=np.float32)
    best_alphas = np.full(n_targets, np.nan, dtype=np.float32)
    layer_gammas = np.full((len(LAYER_NAMES), n_targets), np.nan, dtype=np.float32)
    coefficients = np.zeros((sum(group.shape[1] for group in x_train), n_targets), dtype=np.float32)
    intercepts = np.zeros(n_targets, dtype=np.float32)
    roi_summary: dict[str, object] = {}

    for label, stream_name in STREAM_NAMES.items():
        vertices = np.flatnonzero(stream_mask == label)
        gamma = candidates[choices[label]]
        print(
            f"{destination.name}/{stream_name}: {vertices.size} vertices, "
            f"gamma={np.round(gamma, 3).tolist()}"
        )
        model = GroupRidgeCV(
            groups="input",
            fit_intercept=True,
            cv=KFold(n_splits=folds, shuffle=False),
            random_state=seed,
            Y_in_cpu=False,
            solver_params={
                "n_iter": gamma[None, :],
                "alphas": alphas,
                "n_targets_batch": target_batch_size,
                "n_targets_batch_refit": target_batch_size,
                "n_alphas_batch": alpha_batch_size,
                "progress_bar": False,
            },
        )
        model.fit(x_train, y_train[:, vertices])
        prediction = to_numpy(model.predict(x_test)).astype(np.float32)
        correlation, r2 = vertex_metrics(y_test[:, vertices], prediction)
        correlations[vertices] = correlation
        r2_scores[vertices] = r2
        best_alphas[vertices] = to_numpy(model.best_alphas_).astype(np.float32)
        layer_gammas[:, vertices] = gamma[:, None]
        coefficients[:, vertices] = to_numpy(model.coef_).astype(np.float32)
        intercepts[vertices] = to_numpy(model.intercept_).astype(np.float32)
        roi_summary[stream_name] = {
            "label": label,
            "vertices": int(vertices.size),
            "candidate_index": choices[label],
            "gamma": gamma.astype(float).tolist(),
            "mean_correlation": float(np.nanmean(correlation)),
            "mean_r2": float(np.nanmean(r2)),
        }

    destination.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        destination / "metrics.npz",
        correlation=correlations,
        r2=r2_scores,
        noise_ceiling=np.asarray(noise_ceiling, dtype=np.float32),
        best_alphas=best_alphas,
        layer_gammas=layer_gammas,
        stream_mask=stream_mask,
        candidates=candidates,
    )
    atomic_save_npy(destination / "weights_pca_space.npy", coefficients)
    atomic_save_npy(destination / "intercept.npy", intercepts)
    write_json(
        destination / "selection.json",
        {
            "layer_names": list(LAYER_NAMES),
            "choices": {STREAM_NAMES[key]: value for key, value in choices.items()},
            "candidate_scores": {
                STREAM_NAMES[key]: value for key, value in selection_scores.items()
            },
            "roi_summary": roi_summary,
        },
    )
    return {
        "vertices": n_targets,
        "mean_correlation": float(np.nanmean(correlations)),
        "median_correlation": float(np.nanmedian(correlations)),
        "mean_r2": float(np.nanmean(r2_scores)),
        "median_r2": float(np.nanmedian(r2_scores)),
        "roi_summary": roi_summary,
    }


def fit_subject(
    workspace: Path,
    output_dir: Path,
    subject: int,
    seed: int,
    test_size: float,
    pca_components: int,
    folds: int,
    n_random_candidates: int,
    n_alphas: int,
    sample_targets: int,
    target_batch_size: int,
    alpha_batch_size: int,
    preserve_final: bool,
) -> None:
    source = feature_root(output_dir, subject)
    train_groups, test_groups, manifest = load_layer_features(source)
    all_groups = [
        np.concatenate([train, test], axis=0).astype(np.float32)
        for train, test in zip(train_groups, test_groups)
    ]
    indices = np.arange(all_groups[0].shape[0])
    train_indices, heldout_indices = train_test_split(
        indices, test_size=test_size, random_state=seed
    )
    destination = result_root(output_dir, subject, preserve_final)
    reduced_groups = fit_pca_groups(
        all_groups,
        train_indices,
        pca_components,
        seed,
        destination,
        preserve_final,
    )
    x_train = [group[train_indices] for group in reduced_groups]
    x_test = [group[heldout_indices] for group in reduced_groups]
    candidates = make_candidates(len(LAYER_NAMES), n_random_candidates, seed)
    alphas = np.logspace(-8, 10, n_alphas, dtype=np.float32)
    atomic_save_npy(destination / "heldout_indices.npy", heldout_indices)
    image_ids = np.asarray(
        manifest["train_nsd_ids"] + manifest["test_nsd_ids"], dtype=np.int32
    )
    atomic_save_npy(destination / "heldout_nsd_ids.npy", image_ids[heldout_indices])

    train_count = int(manifest["train_count"])
    test_count = int(manifest["test_count"])
    summaries = {}
    baseline_comparisons = {}
    equal_pca_comparisons = {}
    baseline_root = output_dir / "encoding" / "vit_b32" / f"subj{subject:02d}"
    equal_pca_root = (
        output_dir / "encoding" / "vit_b32_roi_banded" / f"subj{subject:02d}"
    )
    for hemisphere in ("lh", "rh"):
        train_fmri, test_fmri, noise_ceiling = load_fmri(
            workspace, subject, hemisphere
        )
        y_all = np.concatenate(
            [np.asarray(train_fmri[:train_count]), np.asarray(test_fmri[:test_count])],
            axis=0,
        ).astype(np.float32)
        stream_mask = load_stream_mask(workspace, subject, hemisphere)
        hemi_destination = destination / hemisphere
        summaries[hemisphere] = fit_hemisphere(
            x_train=x_train,
            x_test=x_test,
            y_train=y_all[train_indices],
            y_test=y_all[heldout_indices],
            noise_ceiling=noise_ceiling,
            stream_mask=stream_mask,
            candidates=candidates,
            alphas=alphas,
            folds=folds,
            sample_targets=sample_targets,
            target_batch_size=target_batch_size,
            alpha_batch_size=alpha_batch_size,
            seed=seed,
            destination=hemi_destination,
        )
        baseline_path = baseline_root / hemisphere / "metrics.npz"
        if baseline_path.exists():
            baseline = np.load(baseline_path)
            current = np.load(hemi_destination / "metrics.npz")
            delta_r = current["correlation"] - baseline["correlation"]
            delta_r2 = current["r2"] - baseline["r2"]
            baseline_comparisons[hemisphere] = {
                "mean_delta_correlation": float(np.nanmean(delta_r)),
                "mean_delta_r2": float(np.nanmean(delta_r2)),
                "fraction_correlation_improved": float(np.nanmean(delta_r > 0)),
                "fraction_r2_improved": float(np.nanmean(delta_r2 > 0)),
            }
        equal_pca_path = equal_pca_root / hemisphere / "metrics.npz"
        if preserve_final and equal_pca_path.exists():
            equal_pca = np.load(equal_pca_path)
            current = np.load(hemi_destination / "metrics.npz")
            delta_r = current["correlation"] - equal_pca["correlation"]
            delta_r2 = current["r2"] - equal_pca["r2"]
            equal_pca_comparisons[hemisphere] = {
                "mean_delta_correlation": float(np.nanmean(delta_r)),
                "mean_delta_r2": float(np.nanmean(delta_r2)),
                "fraction_correlation_improved": float(np.nanmean(delta_r > 0)),
                "fraction_r2_improved": float(np.nanmean(delta_r2 > 0)),
            }

    summary = {
        "subject": subject,
        "model": MODEL_NAME,
        "method": (
            "streams_roi_shared_group_ridge_residual_final"
            if preserve_final
            else "streams_roi_shared_group_ridge"
        ),
        "official_solver": "himalaya.ridge.GroupRidgeCV",
        "feature_extractor": "torchextractor.Extractor",
        "layers": list(LAYER_NAMES),
        "pca_components_intermediate_layers": pca_components,
        "final_embedding_dimensions": int(reduced_groups[-1].shape[1]),
        "final_embedding_pca_compressed": not preserve_final,
        "group_dimensions": [int(group.shape[1]) for group in reduced_groups],
        "seed": seed,
        "samples": int(indices.size),
        "train_samples": int(train_indices.size),
        "heldout_samples": int(heldout_indices.size),
        "folds": folds,
        "candidate_count": int(candidates.shape[0]),
        "n_alphas": n_alphas,
        "hemispheres": summaries,
        "raw_final_baseline_comparison": baseline_comparisons,
        "equal_pca_banded_comparison": equal_pca_comparisons,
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
    parser.add_argument("--subject", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--pca-components", type=int, default=64)
    parser.add_argument(
        "--preserve-final",
        action="store_true",
        help="Keep the raw 512-D final CLIP embedding and PCA only intermediate layers.",
    )
    parser.add_argument("--folds", type=int, default=7)
    parser.add_argument("--n-random-candidates", type=int, default=24)
    parser.add_argument("--n-alphas", type=int, default=30)
    parser.add_argument("--sample-targets", type=int, default=256)
    parser.add_argument("--target-batch-size", type=int, default=512)
    parser.add_argument("--alpha-batch-size", type=int, default=10)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    workspace = args.workspace.resolve()
    output_dir = args.output_dir.resolve()
    if args.command in ("extract", "run"):
        extract_features(
            workspace=workspace,
            output_dir=output_dir,
            subject=args.subject,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            limit=args.limit,
            force=args.force,
        )
    if args.command in ("fit", "run"):
        fit_subject(
            workspace=workspace,
            output_dir=output_dir,
            subject=args.subject,
            seed=args.seed,
            test_size=args.test_size,
            pca_components=args.pca_components,
            folds=args.folds,
            n_random_candidates=args.n_random_candidates,
            n_alphas=args.n_alphas,
            sample_targets=args.sample_targets,
            target_batch_size=args.target_batch_size,
            alpha_batch_size=args.alpha_batch_size,
            preserve_final=args.preserve_final,
        )


if __name__ == "__main__":
    main()
