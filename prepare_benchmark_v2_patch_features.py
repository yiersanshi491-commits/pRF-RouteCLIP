"""Build leakage-free CLIP patch PCA features for benchmark-v2."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.decomposition import PCA
from tqdm import tqdm

from benchmark_v2 import OUTER_SEED, OUTER_TEST_SIZE, PROTOCOL_ID, outer_split, source_order
from reproduce_algonauts import write_json
from reproduce_prf_patch import LAYER_NAMES


PATCH_COUNT = 49
RAW_CHANNELS = 768


def arrays_sha256(*arrays: np.ndarray) -> str:
    digest = hashlib.sha256()
    for array in arrays:
        values = np.ascontiguousarray(array)
        digest.update(str(values.dtype).encode("ascii"))
        digest.update(str(values.shape).encode("ascii"))
        digest.update(values.tobytes())
    return digest.hexdigest()


def validate_array(path: Path, shape: tuple[int, ...], dtype) -> bool:
    if not path.exists():
        return False
    try:
        values = np.load(path, mmap_mode="r")
        return values.shape == shape and values.dtype == np.dtype(dtype)
    except (OSError, ValueError):
        return False


def prepare_subject(
    output_dir: Path,
    subject: int,
    pca_components: int,
    pca_sample_tokens: int,
    transform_batch_size: int,
    seed: int,
    force: bool,
) -> None:
    raw_root = output_dir / "features" / "vit_b32_patch_raw" / f"subj{subject:02d}"
    raw_manifest = json.loads(
        (raw_root / "manifest.json").read_text(encoding="utf-8")
    )
    nsd_ids_raw = np.asarray(raw_manifest["nsd_ids"], dtype=np.int32)
    order = source_order(nsd_ids_raw)
    nsd_ids = nsd_ids_raw[order]
    outer_train, heldout = outer_split(
        nsd_ids.size, test_size=OUTER_TEST_SIZE, seed=seed
    )
    rng = np.random.RandomState(seed)
    sample_ordered_images = rng.choice(
        outer_train, size=pca_sample_tokens, replace=True
    )
    sample_raw_images = order[sample_ordered_images]
    sample_patches = rng.randint(0, PATCH_COUNT, size=pca_sample_tokens)

    destination = (
        output_dir
        / "features"
        / "vit_b32_patch_pca_benchmark_v2"
        / f"subj{subject:02d}"
    )
    manifest_path = destination / "manifest.json"
    expected = {
        "protocol_id": PROTOCOL_ID,
        "subject": subject,
        "model": "ViT-B/32",
        "layers": list(LAYER_NAMES[:-1]),
        "representation": "ordered_7x7_patch_tokens_training_only_whitened_pca",
        "samples": int(nsd_ids.size),
        "patch_grid": 7,
        "pca_components": pca_components,
        "pca_sample_tokens": pca_sample_tokens,
        "seed": seed,
        "test_size": OUTER_TEST_SIZE,
        "sample_order": "ascending_nsd_id",
        "source_order_indices_sha256": arrays_sha256(order),
        "train_indices_sha256": arrays_sha256(outer_train),
        "heldout_indices_sha256": arrays_sha256(heldout),
        "pca_sample_pairs_sha256": arrays_sha256(
            sample_ordered_images, sample_patches
        ),
        "nsd_ids": nsd_ids.tolist(),
    }
    shape = (nsd_ids.size, PATCH_COUNT, pca_components)
    final_paths = {
        name: destination / f"all_{name}_patch_pca.npy"
        for name in LAYER_NAMES[:-1]
    }
    if not force and all(
        validate_array(path, shape, np.float16) for path in final_paths.values()
    ):
        write_json(manifest_path, expected)
        print(f"subj{subject:02d}: valid benchmark-v2 PCA cache found")
        return

    destination.mkdir(parents=True, exist_ok=True)
    pca_dir = destination / "pca"
    pca_dir.mkdir(parents=True, exist_ok=True)
    np.save(destination / "source_order_indices.npy", order)
    np.save(destination / "outer_train_indices.npy", outer_train)
    np.save(destination / "heldout_indices.npy", heldout)
    np.save(destination / "heldout_nsd_ids.npy", nsd_ids[heldout])

    for name in LAYER_NAMES[:-1]:
        raw = np.load(raw_root / f"all_{name}_patch_raw.npy", mmap_mode="r")
        if raw.shape != (nsd_ids.size, PATCH_COUNT, RAW_CHANNELS):
            raise ValueError(f"Unexpected raw shape for {name}: {raw.shape}")
        sample = np.asarray(
            raw[sample_raw_images, sample_patches], dtype=np.float32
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
            range(0, nsd_ids.size, transform_batch_size),
            desc=f"benchmark-v2 {name} PCA",
            unit="batch",
        ):
            stop = min(start + transform_batch_size, nsd_ids.size)
            raw_indices = order[start:stop]
            flat = np.asarray(raw[raw_indices], dtype=np.float32).reshape(
                -1, RAW_CHANNELS
            )
            output[start:stop] = pca.transform(flat).reshape(
                stop - start, PATCH_COUNT, pca_components
            ).astype(np.float16)
        output.flush()
        del output, raw, sample, flat
        gc.collect()
        temporary.replace(final_path)
        print(
            f"subj{subject:02d} {name}: variance="
            f"{pca.explained_variance_ratio_.sum():.4f}"
        )
    write_json(manifest_path, expected)


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=root / "clip2brain_results"
    )
    parser.add_argument("--subjects", type=int, nargs="+", default=[1])
    parser.add_argument("--pca-components", type=int, default=64)
    parser.add_argument("--pca-sample-tokens", type=int, default=16000)
    parser.add_argument("--transform-batch-size", type=int, default=100)
    parser.add_argument("--seed", type=int, default=OUTER_SEED)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    for subject in args.subjects:
        prepare_subject(
            output_dir=args.output_dir.resolve(),
            subject=subject,
            pca_components=args.pca_components,
            pca_sample_tokens=args.pca_sample_tokens,
            transform_batch_size=args.transform_batch_size,
            seed=args.seed,
            force=args.force,
        )


if __name__ == "__main__":
    main()
