"""Cache raw CLIP patch tokens and build split-specific training-only PCA."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
from pathlib import Path

import clip
import joblib
import numpy as np
import torch
import torchextractor as tx
from sklearn.decomposition import PCA
from tqdm import tqdm

from reproduce_algonauts import image_key, subject_paths, write_json
from reproduce_prf_patch import (
    PATCH_COUNT,
    evaluation_split,
    image_loader,
    patch_feature_root,
    patch_tokens,
)
from reproduce_roi_banded import LAYER_NAMES, MODEL_NAME, MODULE_NAMES, feature_root


def raw_feature_root(output_dir: Path, subject: int) -> Path:
    return output_dir / "features" / "vit_b32_patch_raw" / f"subj{subject:02d}"


def validate_array(path: Path, shape: tuple[int, ...], dtype) -> bool:
    if not path.exists():
        return False
    values = np.load(path, mmap_mode="r")
    valid = (
        values.shape == shape
        and values.dtype == dtype
        and np.isfinite(values[::257]).all()
    )
    del values
    return bool(valid)


def arrays_sha256(*arrays: np.ndarray) -> str:
    digest = hashlib.sha256()
    for values in arrays:
        digest.update(np.ascontiguousarray(values).tobytes())
    return digest.hexdigest()


def extract_raw_tokens(
    workspace: Path,
    output_dir: Path,
    subject: int,
    batch_size: int,
    num_workers: int,
    force: bool,
) -> Path:
    paths = subject_paths(workspace, subject)
    image_paths = list(paths["train_images"]) + list(paths["test_images"])
    image_ids = [image_key(path)[1] for path in image_paths]
    multilayer_manifest = json.loads(
        (feature_root(output_dir, subject) / "manifest.json").read_text(
            encoding="utf-8"
        )
    )
    expected_ids = (
        multilayer_manifest["train_nsd_ids"] + multilayer_manifest["test_nsd_ids"]
    )
    if image_ids != expected_ids:
        raise ValueError("Raw-patch image order differs from multi-layer cache")

    destination = raw_feature_root(output_dir, subject)
    manifest_path = destination / "manifest.json"
    expected = {
        "subject": subject,
        "model": MODEL_NAME,
        "layers": list(LAYER_NAMES[:-1]),
        "representation": "raw_7x7_patch_tokens_float16",
        "samples": len(image_paths),
        "patches": PATCH_COUNT,
        "channels": 768,
        "nsd_ids": image_ids,
    }
    shape = (len(image_paths), PATCH_COUNT, 768)
    final_paths = {
        name: destination / f"all_{name}_patch_raw.npy"
        for name in LAYER_NAMES[:-1]
    }
    if not force and all(
        validate_array(path, shape, np.float16) for path in final_paths.values()
    ):
        write_json(manifest_path, expected)
        print(f"subj{subject:02d}: valid raw patch-token cache found")
        return destination

    destination.mkdir(parents=True, exist_ok=True)
    temporary_paths = {
        name: (path.with_suffix(path.suffix + ".tmp"), path)
        for name, path in final_paths.items()
    }
    maps = {
        name: np.lib.format.open_memmap(
            temporary,
            mode="w+",
            dtype=np.float16,
            shape=shape,
        )
        for name, (temporary, _) in temporary_paths.items()
    }
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, preprocess = clip.load(MODEL_NAME, device=device)
    model.eval()
    extractor = tx.Extractor(model.visual, list(MODULE_NAMES))
    loader = image_loader(image_paths, preprocess, batch_size, num_workers)
    cursor = 0
    with torch.inference_mode():
        for images in tqdm(loader, desc="Raw CLIP patch tokens", unit="batch"):
            images = images.to(device, non_blocking=True).to(model.dtype)
            values = patch_tokens(extractor, images)
            stop = cursor + images.shape[0]
            for name, tokens in values.items():
                maps[name][cursor:stop] = tokens.cpu().numpy().astype(np.float16)
            cursor = stop
    if cursor != len(image_paths):
        raise AssertionError("Raw patch extraction stopped early")
    for values in maps.values():
        values.flush()
    del values
    maps.clear()
    gc.collect()
    for temporary, final_path in temporary_paths.values():
        temporary.replace(final_path)
    write_json(manifest_path, expected)
    return destination


def build_split_pca(
    raw_root: Path,
    output_dir: Path,
    subject: int,
    seed: int,
    test_size: float,
    pca_components: int,
    pca_sample_tokens: int,
    transform_batch_size: int,
    force: bool,
) -> None:
    raw_manifest = json.loads(
        (raw_root / "manifest.json").read_text(encoding="utf-8")
    )
    n_samples = int(raw_manifest["samples"])
    train_indices, heldout_indices = evaluation_split(n_samples, test_size, seed)
    rng = np.random.RandomState(seed)
    sample_images = rng.choice(train_indices, size=pca_sample_tokens, replace=True)
    sample_patches = rng.randint(0, PATCH_COUNT, size=pca_sample_tokens)
    destination = patch_feature_root(output_dir, subject, seed)
    manifest_path = destination / "manifest.json"
    expected = {
        "subject": subject,
        "model": MODEL_NAME,
        "layers": list(LAYER_NAMES[:-1]),
        "representation": "7x7_patch_tokens_training_only_pca_from_raw_cache",
        "samples": n_samples,
        "patch_grid": 7,
        "pca_components": pca_components,
        "pca_sample_tokens": pca_sample_tokens,
        "seed": seed,
        "test_size": test_size,
        "train_indices_sha256": arrays_sha256(train_indices),
        "heldout_indices_sha256": arrays_sha256(heldout_indices),
        "pca_sample_pairs_sha256": arrays_sha256(sample_images, sample_patches),
        "nsd_ids": raw_manifest["nsd_ids"],
    }
    shape = (n_samples, PATCH_COUNT, pca_components)
    final_paths = {
        name: destination / f"all_{name}_patch_pca.npy"
        for name in LAYER_NAMES[:-1]
    }
    if not force and all(
        validate_array(path, shape, np.float16) for path in final_paths.values()
    ):
        write_json(manifest_path, expected)
        print(f"subj{subject:02d}/seed_{seed:04d}: valid PCA cache found")
        return

    destination.mkdir(parents=True, exist_ok=True)
    pca_dir = destination / "pca"
    pca_dir.mkdir(parents=True, exist_ok=True)
    for name in LAYER_NAMES[:-1]:
        raw = np.load(raw_root / f"all_{name}_patch_raw.npy", mmap_mode="r")
        sample = np.asarray(
            raw[sample_images, sample_patches], dtype=np.float32
        )
        pca = PCA(
            n_components=pca_components,
            whiten=True,
            svd_solver="randomized",
            random_state=seed,
        )
        pca.fit(sample)
        joblib.dump(pca, pca_dir / f"{name}.joblib")
        final_path = final_paths[name]
        temporary = final_path.with_suffix(final_path.suffix + ".tmp")
        output = np.lib.format.open_memmap(
            temporary,
            mode="w+",
            dtype=np.float16,
            shape=shape,
        )
        for start in tqdm(
            range(0, n_samples, transform_batch_size),
            desc=f"seed {seed} {name} PCA",
            unit="batch",
        ):
            stop = min(start + transform_batch_size, n_samples)
            flat = np.asarray(raw[start:stop], dtype=np.float32).reshape(-1, 768)
            output[start:stop] = pca.transform(flat).reshape(
                stop - start, PATCH_COUNT, pca_components
            ).astype(np.float16)
        output.flush()
        del output, raw, sample, flat
        gc.collect()
        temporary.replace(final_path)
        print(
            f"seed {seed} {name}: variance="
            f"{pca.explained_variance_ratio_.sum():.4f}"
        )
    write_json(manifest_path, expected)


def main() -> None:
    workspace = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=workspace)
    parser.add_argument(
        "--output-dir", type=Path, default=workspace / "clip2brain_results"
    )
    parser.add_argument("--subject", type=int, default=1)
    parser.add_argument("--seeds", type=int, nargs="+", default=(7, 77))
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--pca-components", type=int, default=64)
    parser.add_argument("--pca-sample-tokens", type=int, default=16000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--transform-batch-size", type=int, default=128)
    parser.add_argument("--force-raw", action="store_true")
    parser.add_argument("--force-pca", action="store_true")
    parser.add_argument(
        "--allow-overwrite-canonical",
        action="store_true",
        help="Allow --force-pca to replace an existing seed-42 canonical cache",
    )
    args = parser.parse_args()
    workspace = args.workspace.resolve()
    output_dir = args.output_dir.resolve()
    raw_root = extract_raw_tokens(
        workspace=workspace,
        output_dir=output_dir,
        subject=args.subject,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        force=args.force_raw,
    )
    for seed in args.seeds:
        canonical = patch_feature_root(output_dir, args.subject, seed)
        if (
            seed == 42
            and args.force_pca
            and canonical.exists()
            and not args.allow_overwrite_canonical
        ):
            raise ValueError(
                "Refusing to force-overwrite an existing seed-42 canonical cache; "
                "pass --allow-overwrite-canonical to confirm"
            )
        build_split_pca(
            raw_root=raw_root,
            output_dir=output_dir,
            subject=args.subject,
            seed=seed,
            test_size=args.test_size,
            pca_components=args.pca_components,
            pca_sample_tokens=args.pca_sample_tokens,
            transform_batch_size=args.transform_batch_size,
            force=args.force_pca,
        )


if __name__ == "__main__":
    main()
