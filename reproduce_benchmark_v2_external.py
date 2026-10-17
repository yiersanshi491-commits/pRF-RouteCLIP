"""Run image-only external visual baselines under benchmark-v2.

The two supported baselines are standard ImageNet ResNet-50 and DINOv2
ViT-S/14.  Both use the same ordered samples, reliable V1-hV4 mask, source
alpha grid, inner validation split, and held-out metrics as benchmark-v2.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from benchmark_v2 import (
    INNER_SEED,
    N_ALPHAS,
    OUTER_SEED,
    OUTER_TEST_SIZE,
    PROTOCOL_ID,
    fit_source_equivalent_ridge,
    outer_split,
    source_alpha_grid,
    source_order,
)
from reproduce_algonauts import (
    atomic_save_npy,
    image_key,
    load_fmri,
    subject_paths,
    write_json,
)


MODEL_SLUGS = {
    "imagenet_resnet50": "imagenet_resnet50",
    "dinov2_vits14": "dinov2_vits14",
}

MODEL_LABELS = {
    "imagenet_resnet50": "ImageNet ResNet-50",
    "dinov2_vits14": "DINOv2 ViT-S/14",
}

ROI_NAMES = {
    1: "V1v",
    2: "V1d",
    3: "V2v",
    4: "V2d",
    5: "V3v",
    6: "V3d",
    7: "hV4",
}


class ImageDataset(Dataset):
    def __init__(self, paths: list[Path], preprocess) -> None:
        self.paths = paths
        self.preprocess = preprocess

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> torch.Tensor:
        with Image.open(self.paths[index]) as image:
            return self.preprocess(image.convert("RGB"))


def feature_dir(output_dir: Path, model_name: str, subject: int) -> Path:
    return output_dir / "features" / MODEL_SLUGS[model_name] / f"subj{subject:02d}"


def result_dir(output_dir: Path, model_name: str, subject: int) -> Path:
    return (
        output_dir
        / "encoding"
        / f"benchmark_v2_external_{MODEL_SLUGS[model_name]}"
        / f"subj{subject:02d}"
    )


def load_model(model_name: str, device: torch.device):
    if model_name == "imagenet_resnet50":
        import torchvision
        from torchvision.models import ResNet50_Weights, resnet50

        weights = ResNet50_Weights.IMAGENET1K_V2
        model = resnet50(weights=weights)
        model.fc = torch.nn.Identity()
        preprocess = weights.transforms()
        metadata = {
            "architecture": "torchvision.resnet50",
            "weights": "ResNet50_Weights.IMAGENET1K_V2",
            "representation": "post-global-average-pooling 2048-D",
            "feature_normalization": "none before ridge",
            "image_preprocessing": "torchvision ImageNet V2 weights transform",
            "torchvision_version": torchvision.__version__,
        }
    elif model_name == "dinov2_vits14":
        import transformers
        from transformers import AutoImageProcessor, AutoModel

        model_id = "facebook/dinov2-small"
        processor = AutoImageProcessor.from_pretrained(model_id, use_fast=True)
        model = AutoModel.from_pretrained(model_id)

        def preprocess(image: Image.Image) -> torch.Tensor:
            return processor(images=image, return_tensors="pt")["pixel_values"][0]

        metadata = {
            "architecture": "transformers Dinov2Model",
            "weights": model_id,
            "representation": "final-layer CLS token 384-D",
            "feature_normalization": "none before ridge",
            "image_preprocessing": "Hugging Face AutoImageProcessor with use_fast=True",
            "transformers_version": transformers.__version__,
        }
    else:
        raise ValueError(f"Unsupported external model: {model_name}")

    model.to(device)
    model.eval()
    return model, preprocess, metadata


def encode_images(
    model_name: str,
    model,
    paths: list[Path],
    preprocess,
    device: torch.device,
    batch_size: int,
    num_workers: int,
) -> np.ndarray:
    loader = DataLoader(
        ImageDataset(paths, preprocess),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )
    batches: list[np.ndarray] = []
    with torch.inference_mode():
        for images in tqdm(loader, desc=f"{MODEL_LABELS[model_name]} features", unit="batch"):
            images = images.to(device, non_blocking=True)
            if model_name == "dinov2_vits14":
                output = model(pixel_values=images)
                features = output.last_hidden_state[:, 0, :]
            else:
                features = model(images)
            batches.append(features.float().cpu().numpy())
    return np.concatenate(batches, axis=0)


def extract_subject_features(
    workspace: Path,
    output_dir: Path,
    subject: int,
    model_name: str,
    batch_size: int,
    num_workers: int,
    force: bool,
) -> None:
    paths = subject_paths(workspace, subject)
    train_images = list(paths["train_images"])
    test_images = list(paths["test_images"])
    destination = feature_dir(output_dir, model_name, subject)
    manifest_path = destination / "manifest.json"
    expected_base = {
        "subject": subject,
        "model": model_name,
        "label": MODEL_LABELS[model_name],
        "train_count": len(train_images),
        "test_count": len(test_images),
        "train_nsd_ids": [image_key(path)[1] for path in train_images],
        "test_nsd_ids": [image_key(path)[1] for path in test_images],
    }
    train_path = destination / "train_features.npy"
    test_path = destination / "test_features.npy"
    if not force and train_path.exists() and test_path.exists() and manifest_path.exists():
        current = json.loads(manifest_path.read_text(encoding="utf-8"))
        if all(current.get(key) == value for key, value in expected_base.items()):
            print(f"subj{subject:02d}: cached {MODEL_LABELS[model_name]} features are valid")
            return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"subj{subject:02d}: loading {MODEL_LABELS[model_name]} on {device}")
    model, preprocess, metadata = load_model(model_name, device)
    train_features = encode_images(
        model_name, model, train_images, preprocess, device, batch_size, num_workers
    )
    test_features = encode_images(
        model_name, model, test_images, preprocess, device, batch_size, num_workers
    )
    if train_features.shape[1] != test_features.shape[1]:
        raise ValueError("Train/test feature dimensions differ")
    manifest = {
        **expected_base,
        **metadata,
        "feature_dim": int(train_features.shape[1]),
        "feature_extraction_batch_size": batch_size,
        "feature_extraction_num_workers": num_workers,
        "dtype": "float32 on disk",
        "sample_order": "subject release order; benchmark restores ascending NSD ID",
    }
    atomic_save_npy(train_path, train_features.astype(np.float32))
    atomic_save_npy(test_path, test_features.astype(np.float32))
    write_json(manifest_path, manifest)
    print(
        f"subj{subject:02d}: saved {train_features.shape} train and "
        f"{test_features.shape} test features"
    )


def reliable_visual_mask(prf_path: Path, threshold: float) -> tuple[np.ndarray, np.ndarray]:
    with np.load(prf_path) as archive:
        visual_roi = np.asarray(archive["visual_roi"], dtype=np.float32)
        reliable = (
            np.isfinite(archive["x_degrees"])
            & np.isfinite(archive["y_degrees"])
            & np.isfinite(archive["size"])
            & np.isfinite(archive["r2"])
            & (visual_roi > 0)
            & (archive["r2"] >= threshold)
            & (archive["size"] > 0)
        )
    return reliable, visual_roi


def fit_subject(
    workspace: Path,
    output_dir: Path,
    subject: int,
    model_name: str,
    prf_r2_threshold: float,
    outer_seed: int,
    inner_seed: int,
    target_batch_size: int,
    alpha_batch_size: int,
    save_predictions: bool,
) -> None:
    source = feature_dir(output_dir, model_name, subject)
    manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    train_features = np.load(source / "train_features.npy", mmap_mode="r")
    test_features = np.load(source / "test_features.npy", mmap_mode="r")
    features = np.concatenate([train_features, test_features], axis=0)
    nsd_ids = np.asarray(
        manifest["train_nsd_ids"] + manifest["test_nsd_ids"], dtype=np.int32
    )
    order = source_order(nsd_ids)
    features = np.asarray(features[order], dtype=np.float64)
    nsd_ids = nsd_ids[order]
    train_indices, heldout_indices = outer_split(
        features.shape[0], test_size=OUTER_TEST_SIZE, seed=outer_seed
    )

    destination = result_dir(output_dir, model_name, subject)
    destination.mkdir(parents=True, exist_ok=True)
    atomic_save_npy(destination / "source_order_indices.npy", order)
    atomic_save_npy(destination / "ordered_nsd_ids.npy", nsd_ids)
    atomic_save_npy(destination / "train_indices.npy", train_indices)
    atomic_save_npy(destination / "heldout_indices.npy", heldout_indices)
    atomic_save_npy(destination / "heldout_nsd_ids.npy", nsd_ids[heldout_indices])

    prf_root = workspace / "nsd_prf" / f"subj{subject:02d}" / "processed"
    summaries: dict[str, object] = {}
    train_count = int(manifest["train_count"])
    test_count = int(manifest["test_count"])
    for hemisphere in ("lh", "rh"):
        reliable, visual_roi = reliable_visual_mask(
            prf_root / f"{hemisphere}_prf_challenge.npz", prf_r2_threshold
        )
        reliable_vertices = np.flatnonzero(reliable)
        train_fmri, test_fmri, noise_ceiling = load_fmri(workspace, subject, hemisphere)
        if train_fmri.shape[0] != train_count or test_fmri.shape[0] != test_count:
            raise ValueError(f"Feature/fMRI row mismatch for subj{subject:02d} {hemisphere}")
        if train_fmri.shape[1] != reliable.size:
            raise ValueError(f"pRF/fMRI vertex mismatch for subj{subject:02d} {hemisphere}")
        responses = np.concatenate(
            [np.asarray(train_fmri[:, reliable_vertices]), np.asarray(test_fmri[:, reliable_vertices])],
            axis=0,
        ).astype(np.float64)
        responses = responses[order]
        print(
            f"subj{subject:02d} {hemisphere}: {MODEL_LABELS[model_name]}, "
            f"train={train_indices.size}, heldout={heldout_indices.size}, "
            f"features={features.shape[1]}, vertices={reliable_vertices.size}"
        )
        result = fit_source_equivalent_ridge(
            features[train_indices],
            responses[train_indices],
            features[heldout_indices],
            responses[heldout_indices],
            inner_seed=inner_seed,
            target_batch_size=target_batch_size,
            alpha_batch_size=alpha_batch_size,
        )
        correlation = np.full(reliable.size, np.nan, dtype=np.float32)
        r2 = np.full(reliable.size, np.nan, dtype=np.float32)
        best_alphas = np.full(reliable.size, np.nan, dtype=np.float64)
        correlation[reliable_vertices] = result.correlation.astype(np.float32)
        r2[reliable_vertices] = result.r2.astype(np.float32)
        best_alphas[reliable_vertices] = result.best_alphas
        hemisphere_dir = destination / hemisphere
        hemisphere_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            hemisphere_dir / "metrics.npz",
            correlation=correlation,
            r2=r2,
            best_alphas=best_alphas,
            reliable_mask=reliable,
            visual_roi=visual_roi,
            noise_ceiling=np.asarray(noise_ceiling, dtype=np.float32),
        )
        if save_predictions:
            atomic_save_npy(
                hemisphere_dir / "predictions_reliable.npy",
                result.prediction.astype(np.float32),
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
            "mean_correlation_reliable_visual": float(np.mean(result.correlation)),
            "mean_r2_reliable_visual": float(np.mean(result.r2)),
            "roi_summary": roi_summary,
        }

    summary = {
        "subject": subject,
        "model": model_name,
        "label": MODEL_LABELS[model_name],
        "method": "image-only external visual encoding baseline",
        "protocol_id": PROTOCOL_ID,
        "sample_order": "ascending_nsd_id",
        "outer_test_size": OUTER_TEST_SIZE,
        "outer_seed": outer_seed,
        "inner_validation_size": 0.15,
        "inner_seed": inner_seed,
        "n_alphas": N_ALPHAS,
        "alpha_min": float(source_alpha_grid(features.shape[1]).min()),
        "alpha_max": float(source_alpha_grid(features.shape[1]).max()),
        "feature_dim": int(features.shape[1]),
        "feature_normalization": "mean_center_only_in_ridge",
        "reliable_visual_mask": "visual ROI labels 1-7, pRF R2 >= threshold, finite positive pRF size",
        "prf_r2_threshold": prf_r2_threshold,
        "train_samples": int(train_indices.size),
        "heldout_samples": int(heldout_indices.size),
        "hemispheres": summaries,
    }
    write_json(destination / "summary.json", summary)
    print(json.dumps(summary, indent=2))


def write_summary(output_dir: Path, model_name: str) -> None:
    root = output_dir / "encoding" / f"benchmark_v2_external_{MODEL_SLUGS[model_name]}"
    rows = []
    for path in sorted(root.glob("subj*/summary.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        for hemisphere, metrics in payload["hemispheres"].items():
            rows.append(
                {
                    "subject": payload["subject"],
                    "hemisphere": hemisphere,
                    "model": payload["model"],
                    "label": payload["label"],
                    "feature_dim": payload["feature_dim"],
                    **metrics,
                }
            )
    if not rows:
        return
    with (root / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def build_parser() -> argparse.ArgumentParser:
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("extract", "fit", "run"))
    parser.add_argument("--workspace", type=Path, default=root)
    parser.add_argument("--output-dir", type=Path, default=root / "clip2brain_results")
    parser.add_argument("--subjects", type=int, nargs="+", default=[1])
    parser.add_argument("--model", choices=tuple(MODEL_SLUGS), required=True)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--outer-seed", type=int, default=OUTER_SEED)
    parser.add_argument("--inner-seed", type=int, default=INNER_SEED)
    parser.add_argument("--prf-r2-threshold", type=float, default=10.0)
    parser.add_argument("--target-batch-size", type=int, default=128)
    parser.add_argument("--alpha-batch-size", type=int, default=1)
    parser.add_argument("--save-predictions", action="store_true")
    parser.add_argument("--force", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    workspace = args.workspace.resolve()
    output_dir = args.output_dir.resolve()
    if args.command in ("extract", "run"):
        for subject in args.subjects:
            extract_subject_features(
                workspace,
                output_dir,
                subject,
                args.model,
                args.batch_size,
                args.num_workers,
                args.force,
            )
    if args.command in ("fit", "run"):
        for subject in args.subjects:
            fit_subject(
                workspace,
                output_dir,
                subject,
                args.model,
                args.prf_r2_threshold,
                args.outer_seed,
                args.inner_seed,
                args.target_batch_size,
                args.alpha_batch_size,
                args.save_predictions,
            )
        write_summary(output_dir, args.model)


if __name__ == "__main__":
    main()
