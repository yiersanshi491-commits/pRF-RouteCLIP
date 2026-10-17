"""Reproduce the core Clip2Brain encoding model on Algonauts 2023 data."""

from __future__ import annotations

import argparse
import csv
import io
import json
import re
import zipfile
from pathlib import Path

import clip
import numpy as np
import torch
from himalaya.backend import set_backend
from himalaya.ridge import RidgeCV
from PIL import Image
from sklearn.model_selection import KFold, train_test_split
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm


IMAGE_RE = re.compile(r"(?:train|test)-(\d+)_nsd-(\d+)\.png$")
MODEL_SLUGS = {"ViT-B/32": "vit_b32", "RN50": "rn50"}


def parse_subjects(values: list[int]) -> list[int]:
    subjects = sorted(set(values))
    invalid = [subject for subject in subjects if subject not in range(1, 9)]
    if invalid:
        raise ValueError(f"Subject IDs must be between 1 and 8: {invalid}")
    return subjects


def image_key(path_or_name: str | Path) -> tuple[int, int]:
    name = Path(path_or_name).name
    match = IMAGE_RE.fullmatch(name)
    if match is None:
        raise ValueError(f"Unexpected image filename: {name}")
    return int(match.group(1)), int(match.group(2))


def find_subject_root(data_dir: Path, subject: int) -> Path:
    subject_name = f"subj{subject:02d}"
    candidates = sorted(data_dir.glob(f"{subject_name}-*-1-001/{subject_name}"))
    if len(candidates) != 1:
        raise FileNotFoundError(
            f"Expected one {subject_name}-*-1-001/{subject_name} directory, "
            f"found {len(candidates)} under {data_dir}"
        )
    return candidates[0]


def subject_paths(workspace: Path, subject: int) -> dict[str, object]:
    name = f"subj{subject:02d}"
    root = find_subject_root(workspace / "train_data", subject)
    train_dir = root / "training_split" / "training_images"
    train_images = sorted(train_dir.glob("*.png"), key=image_key)
    test_by_name: dict[str, Path] = {}
    for path in sorted(
        (workspace / "train_data").glob(
            f"{name}-*/{name}/test_split/test_images/*.png"
        )
    ):
        test_by_name.setdefault(path.name, path)
    test_images = sorted(test_by_name.values(), key=image_key)
    zip_path = workspace / "test_data" / f"{name}.zip"
    if not zip_path.exists():
        raise FileNotFoundError(zip_path)

    with zipfile.ZipFile(zip_path) as archive:
        zipped_test = sorted(
            [Path(item).name for item in archive.namelist() if "/test_images/" in item and item.endswith(".png")],
            key=image_key,
        )
    local_test = [path.name for path in test_images]
    if local_test != zipped_test:
        raise ValueError(f"Local and zipped test-image order differs for {name}")

    return {
        "name": name,
        "root": root,
        "zip": zip_path,
        "train_images": train_images,
        "test_images": test_images,
    }


def load_zip_npy(zip_path: Path, member: str) -> np.ndarray:
    with zipfile.ZipFile(zip_path) as archive:
        return np.load(io.BytesIO(archive.read(member)))


def load_fmri(workspace: Path, subject: int, hemisphere: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    paths = subject_paths(workspace, subject)
    name = str(paths["name"])
    root = Path(paths["root"])
    zip_path = Path(paths["zip"])
    train = np.load(
        root / "training_split" / "training_fmri" / f"{hemisphere}_training_fmri.npy",
        mmap_mode="r",
    )
    test = load_zip_npy(
        zip_path,
        f"{name}/test_split/test_fmri/{hemisphere}_test_fmri.npy",
    )
    noise_ceiling = load_zip_npy(
        zip_path,
        f"{name}/test_split/noise_ceiling/{hemisphere}_noise_ceiling.npy",
    )
    return train, test, noise_ceiling


class ImageDataset(Dataset):
    def __init__(self, paths: list[Path], preprocess):
        self.paths = paths
        self.preprocess = preprocess

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int):
        path = self.paths[index]
        with Image.open(path) as image:
            tensor = self.preprocess(image.convert("RGB"))
        return tensor


def atomic_save_npy(path: Path, array: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as stream:
        np.save(stream, array)
    temporary.replace(path)


def write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temporary.replace(path)


def feature_dir(output_dir: Path, model_name: str, subject: int) -> Path:
    return output_dir / "features" / MODEL_SLUGS[model_name] / f"subj{subject:02d}"


def encode_images(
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
    batches = []
    with torch.inference_mode():
        for images in tqdm(loader, desc="CLIP features", unit="batch"):
            images = images.to(device, non_blocking=True)
            features = model.encode_image(images)
            batches.append(features.float().cpu().numpy())
    return np.concatenate(batches, axis=0)


def extract_subject_features(
    workspace: Path,
    output_dir: Path,
    subject: int,
    model_name: str,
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

    destination = feature_dir(output_dir, model_name, subject)
    train_path = destination / "train_features.npy"
    test_path = destination / "test_features.npy"
    manifest_path = destination / "manifest.json"
    expected = {
        "subject": subject,
        "model": model_name,
        "normalized": False,
        "train_count": len(train_images),
        "test_count": len(test_images),
        "train_nsd_ids": [image_key(path)[1] for path in train_images],
        "test_nsd_ids": [image_key(path)[1] for path in test_images],
    }
    if not force and train_path.exists() and test_path.exists() and manifest_path.exists():
        current = json.loads(manifest_path.read_text(encoding="utf-8"))
        if current == expected:
            print(f"subj{subject:02d}: cached features are valid, skipping")
            return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"subj{subject:02d}: loading {model_name} on {device}")
    model, preprocess = clip.load(model_name, device=device)
    model.eval()
    print(f"subj{subject:02d}: extracting {len(train_images)} training images")
    train_features = encode_images(
        model, train_images, preprocess, device, batch_size, num_workers
    )
    print(f"subj{subject:02d}: extracting {len(test_images)} test images")
    test_features = encode_images(
        model, test_images, preprocess, device, batch_size, num_workers
    )
    atomic_save_npy(train_path, train_features.astype(np.float32))
    atomic_save_npy(test_path, test_features.astype(np.float32))
    write_json(manifest_path, expected)
    print(
        f"subj{subject:02d}: saved train {train_features.shape}, "
        f"test {test_features.shape} to {destination}"
    )


def vertex_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    residual = y_true - y_pred
    centered_true = y_true - y_true.mean(axis=0, keepdims=True)
    centered_pred = y_pred - y_pred.mean(axis=0, keepdims=True)
    numerator = np.sum(centered_true * centered_pred, axis=0)
    denominator = np.sqrt(
        np.sum(centered_true**2, axis=0) * np.sum(centered_pred**2, axis=0)
    )
    correlation = np.full(numerator.shape, np.nan, dtype=np.float32)
    np.divide(numerator, denominator, out=correlation, where=denominator > 0)
    total = np.sum(centered_true**2, axis=0)
    r2 = np.full(total.shape, np.nan, dtype=np.float32)
    np.divide(
        np.sum(residual**2, axis=0),
        total,
        out=r2,
        where=total > 0,
    )
    r2 = 1.0 - r2
    return correlation, r2


def to_numpy(array) -> np.ndarray:
    if isinstance(array, np.ndarray):
        return array
    if torch.is_tensor(array):
        return array.detach().cpu().numpy()
    return np.asarray(array)


def predict_and_score(
    x_test: np.ndarray,
    y_test: np.ndarray,
    coefficients: np.ndarray,
    intercept: np.ndarray,
    batch_size: int,
    prediction_path: Path | None,
) -> tuple[np.ndarray, np.ndarray]:
    n_targets = y_test.shape[1]
    correlations = np.empty(n_targets, dtype=np.float32)
    r2_scores = np.empty(n_targets, dtype=np.float32)
    prediction_map = None
    if prediction_path is not None:
        prediction_path.parent.mkdir(parents=True, exist_ok=True)
        prediction_map = np.lib.format.open_memmap(
            prediction_path,
            mode="w+",
            dtype=np.float32,
            shape=y_test.shape,
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x_tensor = torch.as_tensor(x_test, dtype=torch.float32, device=device)
    for start in tqdm(range(0, n_targets, batch_size), desc="Scoring vertices"):
        stop = min(start + batch_size, n_targets)
        coef_tensor = torch.as_tensor(
            coefficients[:, start:stop], dtype=torch.float32, device=device
        )
        intercept_tensor = torch.as_tensor(
            intercept[start:stop], dtype=torch.float32, device=device
        )
        prediction = (x_tensor @ coef_tensor + intercept_tensor).cpu().numpy()
        correlation, r2 = vertex_metrics(y_test[:, start:stop], prediction)
        correlations[start:stop] = correlation
        r2_scores[start:stop] = r2
        if prediction_map is not None:
            prediction_map[:, start:stop] = prediction
    if prediction_map is not None:
        prediction_map.flush()
    return correlations, r2_scores


def fit_hemisphere(
    x_train: np.ndarray,
    x_test: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
    noise_ceiling: np.ndarray,
    alphas: np.ndarray,
    folds: int,
    target_batch_size: int,
    alpha_batch_size: int,
    output_path: Path,
    save_weights: bool,
    save_predictions: bool,
) -> dict[str, float]:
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
    model.fit(x_train, y_train)
    coefficients = to_numpy(model.coef_).astype(np.float32, copy=False)
    if coefficients.shape[0] != x_train.shape[1]:
        coefficients = coefficients.T
    intercept = to_numpy(model.intercept_).astype(np.float32, copy=False)
    prediction_path = output_path / "predictions.npy" if save_predictions else None
    correlation, r2 = predict_and_score(
        x_test,
        y_test,
        coefficients,
        intercept,
        target_batch_size,
        prediction_path,
    )
    output_path.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path / "metrics.npz",
        correlation=correlation,
        r2=r2,
        noise_ceiling=np.asarray(noise_ceiling, dtype=np.float32),
        best_alphas=to_numpy(model.best_alphas_).astype(np.float32),
        cv_scores=to_numpy(model.cv_scores_).astype(np.float32),
    )
    if save_weights:
        atomic_save_npy(output_path / "weights.npy", coefficients)
        atomic_save_npy(output_path / "intercept.npy", intercept)

    valid = np.isfinite(correlation)
    reliable = valid & (noise_ceiling > 0)
    return {
        "vertices": int(correlation.size),
        "valid_vertices": int(valid.sum()),
        "reliable_vertices": int(reliable.sum()),
        "mean_correlation": float(np.nanmean(correlation)),
        "median_correlation": float(np.nanmedian(correlation)),
        "mean_correlation_reliable": float(np.nanmean(correlation[reliable])),
        "mean_r2": float(np.nanmean(r2)),
        "mean_r2_reliable": float(np.nanmean(r2[reliable])),
    }


def fit_subject(
    workspace: Path,
    output_dir: Path,
    subject: int,
    model_name: str,
    seed: int,
    test_size: float,
    folds: int,
    n_alphas: int,
    target_batch_size: int,
    alpha_batch_size: int,
    save_weights: bool,
    save_predictions: bool,
) -> None:
    source = feature_dir(output_dir, model_name, subject)
    train_features = np.load(source / "train_features.npy")
    test_features = np.load(source / "test_features.npy")
    manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    x_all = np.concatenate([train_features, test_features], axis=0).astype(np.float32)
    image_ids = np.asarray(
        manifest["train_nsd_ids"] + manifest["test_nsd_ids"], dtype=np.int32
    )
    indices = np.arange(x_all.shape[0])
    train_indices, heldout_indices = train_test_split(
        indices, test_size=test_size, random_state=seed
    )
    x_train = x_all[train_indices]
    x_test = x_all[heldout_indices]
    alphas = np.logspace(-8, 10, n_alphas, dtype=np.float32)
    result_root = output_dir / "encoding" / MODEL_SLUGS[model_name] / f"subj{subject:02d}"
    atomic_save_npy(result_root / "heldout_indices.npy", heldout_indices)
    atomic_save_npy(result_root / "heldout_nsd_ids.npy", image_ids[heldout_indices])

    summaries: dict[str, dict[str, float]] = {}
    train_count = int(manifest["train_count"])
    test_count = int(manifest["test_count"])
    for hemisphere in ("lh", "rh"):
        train_fmri, test_fmri, noise_ceiling = load_fmri(
            workspace, subject, hemisphere
        )
        if train_count > train_fmri.shape[0] or test_count > test_fmri.shape[0]:
            raise ValueError(f"Feature/fMRI row mismatch for subj{subject:02d} {hemisphere}")
        y_all = np.concatenate(
            [np.asarray(train_fmri[:train_count]), np.asarray(test_fmri[:test_count])],
            axis=0,
        ).astype(np.float32)
        print(
            f"subj{subject:02d} {hemisphere}: fitting {x_train.shape[0]} samples, "
            f"{x_train.shape[1]} features, {y_all.shape[1]} vertices"
        )
        summaries[hemisphere] = fit_hemisphere(
            x_train=x_train,
            x_test=x_test,
            y_train=y_all[train_indices],
            y_test=y_all[heldout_indices],
            noise_ceiling=noise_ceiling,
            alphas=alphas,
            folds=folds,
            target_batch_size=target_batch_size,
            alpha_batch_size=alpha_batch_size,
            output_path=result_root / hemisphere,
            save_weights=save_weights,
            save_predictions=save_predictions,
        )
        del y_all

    summary = {
        "subject": subject,
        "model": model_name,
        "seed": seed,
        "test_size": test_size,
        "folds": folds,
        "n_alphas": n_alphas,
        "alpha_min": float(alphas.min()),
        "alpha_max": float(alphas.max()),
        "samples": int(x_all.shape[0]),
        "train_samples": int(train_indices.size),
        "heldout_samples": int(heldout_indices.size),
        "hemispheres": summaries,
    }
    write_json(result_root / "summary.json", summary)
    print(json.dumps(summary, indent=2))


def write_summary(output_dir: Path, model_name: str) -> None:
    model_root = output_dir / "encoding" / MODEL_SLUGS[model_name]
    rows = []
    for path in sorted(model_root.glob("subj*/summary.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        for hemisphere, metrics in payload["hemispheres"].items():
            rows.append(
                {
                    "subject": payload["subject"],
                    "hemisphere": hemisphere,
                    "model": payload["model"],
                    "samples": payload["samples"],
                    **metrics,
                }
            )
    if not rows:
        return
    summary_path = model_root / "summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {summary_path}")


def audit(workspace: Path) -> None:
    for subject in range(1, 9):
        paths = subject_paths(workspace, subject)
        train_count = len(paths["train_images"])
        test_count = len(paths["test_images"])
        hemispheres = []
        for hemisphere in ("lh", "rh"):
            train, test, noise_ceiling = load_fmri(workspace, subject, hemisphere)
            if train.shape[0] != train_count or test.shape[0] != test_count:
                raise ValueError(f"Image/fMRI mismatch for subj{subject:02d} {hemisphere}")
            if train.shape[1] != test.shape[1] or test.shape[1] != noise_ceiling.size:
                raise ValueError(f"Vertex mismatch for subj{subject:02d} {hemisphere}")
            hemispheres.append(f"{hemisphere}={train.shape[1]}")
        print(
            f"subj{subject:02d}: train={train_count}, test={test_count}, "
            + ", ".join(hemispheres)
        )


def build_parser() -> argparse.ArgumentParser:
    default_workspace = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command", choices=("audit", "extract", "fit", "run"), help="Pipeline stage"
    )
    parser.add_argument("--workspace", type=Path, default=default_workspace)
    parser.add_argument(
        "--output-dir", type=Path, default=default_workspace / "clip2brain_results"
    )
    parser.add_argument("--subjects", type=int, nargs="+", default=list(range(1, 9)))
    parser.add_argument("--model", choices=tuple(MODEL_SLUGS), default="ViT-B/32")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--folds", type=int, default=7)
    parser.add_argument("--n-alphas", type=int, default=100)
    parser.add_argument("--target-batch-size", type=int, default=512)
    parser.add_argument("--alpha-batch-size", type=int, default=10)
    parser.add_argument(
        "--save-weights", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--save-predictions", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    workspace = args.workspace.resolve()
    output_dir = args.output_dir.resolve()
    subjects = parse_subjects(args.subjects)
    if args.command == "audit":
        audit(workspace)
        return
    if args.command in ("extract", "run"):
        for subject in subjects:
            extract_subject_features(
                workspace=workspace,
                output_dir=output_dir,
                subject=subject,
                model_name=args.model,
                batch_size=args.batch_size,
                num_workers=args.num_workers,
                limit=args.limit,
                force=args.force,
            )
    if args.command in ("fit", "run"):
        for subject in subjects:
            fit_subject(
                workspace=workspace,
                output_dir=output_dir,
                subject=subject,
                model_name=args.model,
                seed=args.seed,
                test_size=args.test_size,
                folds=args.folds,
                n_alphas=args.n_alphas,
                target_batch_size=args.target_batch_size,
                alpha_batch_size=args.alpha_batch_size,
                save_weights=args.save_weights,
                save_predictions=args.save_predictions,
            )
        write_summary(output_dir, args.model)


if __name__ == "__main__":
    main()
