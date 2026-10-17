"""Source-faithful Clip2Brain encoding adaptation for Algonauts responses."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

from benchmark_v2 import (
    INNER_SEED,
    N_ALPHAS,
    OUTER_SEED,
    OUTER_TEST_SIZE,
    PROTOCOL_ID,
    fit_source_equivalent_ridge,
    outer_split,
    source_alpha_grid,
    source_inner_cv,
    source_order,
    vertex_metrics,
)
from reproduce_algonauts import (
    MODEL_SLUGS,
    atomic_save_npy,
    extract_subject_features,
    feature_dir,
    load_fmri,
    write_json,
)


UPSTREAM_COMMIT = "ab227bf1bca612c4860c5a27374cb7dead6e67ee"
ROI_NAMES = {
    1: "V1v",
    2: "V1d",
    3: "V2v",
    4: "V2d",
    5: "V3v",
    6: "V3d",
    7: "hV4",
}


def result_root(output_dir: Path, model_name: str, solver: str, subject: int) -> Path:
    slug = MODEL_SLUGS[model_name]
    return (
        output_dir
        / "encoding"
        / f"clip2brain_source_{slug}_{solver}"
        / f"subj{subject:02d}"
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


def fit_official_ridge(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    inner_seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    source_dir = Path(__file__).resolve().parent / "src"
    if str(source_dir) not in sys.path:
        sys.path.insert(0, str(source_dir))
    from encodingmodel.ridge import RidgeCVEstimator

    def negative_mse(y_true, y_pred):
        return -torch.nn.functional.mse_loss(y_pred, y_true)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    alphas = source_alpha_grid(x_train.shape[1])
    estimator = RidgeCVEstimator(
        torch.from_numpy(alphas).to(device),
        source_inner_cv(x_train.shape[0], seed=inner_seed),
        negative_mse,
        scale_X=False,
    )
    estimator.fit(
        torch.from_numpy(np.asarray(x_train, dtype=np.float64)).to(device),
        torch.from_numpy(np.asarray(y_train, dtype=np.float64)).to(device),
    )
    prediction = estimator.predict(
        torch.from_numpy(np.asarray(x_test, dtype=np.float64)).to(device)
    ).cpu().numpy()
    correlation, r2 = vertex_metrics(np.asarray(y_test, dtype=np.float64), prediction)
    best_indices = estimator.best_l_idxs.cpu().numpy()
    return prediction, correlation, r2, alphas[best_indices]


def fit_subject(
    workspace: Path,
    output_dir: Path,
    subject: int,
    model_name: str,
    solver: str,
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

    destination = result_root(output_dir, model_name, solver, subject)
    destination.mkdir(parents=True, exist_ok=True)
    atomic_save_npy(destination / "source_order_indices.npy", order)
    atomic_save_npy(destination / "ordered_nsd_ids.npy", nsd_ids)
    atomic_save_npy(destination / "train_indices.npy", train_indices)
    atomic_save_npy(destination / "heldout_indices.npy", heldout_indices)
    atomic_save_npy(destination / "heldout_nsd_ids.npy", nsd_ids[heldout_indices])

    train_count = int(manifest["train_count"])
    test_count = int(manifest["test_count"])
    summaries = {}
    for hemisphere in ("lh", "rh"):
        prf_path = (
            workspace
            / "nsd_prf"
            / f"subj{subject:02d}"
            / "processed"
            / f"{hemisphere}_prf_challenge.npz"
        )
        reliable, visual_roi = reliable_visual_mask(prf_path, prf_r2_threshold)
        reliable_vertices = np.flatnonzero(reliable)
        train_fmri, test_fmri, noise_ceiling = load_fmri(
            workspace, subject, hemisphere
        )
        if train_fmri.shape[0] < train_count or test_fmri.shape[0] < test_count:
            raise ValueError("Feature/fMRI row mismatch")
        if train_fmri.shape[1] != reliable.size:
            raise ValueError("pRF/fMRI vertex mismatch")
        responses = np.empty(
            (train_count + test_count, reliable_vertices.size), dtype=np.float64
        )
        responses[:train_count] = train_fmri[:train_count, reliable_vertices]
        responses[train_count:] = test_fmri[:test_count, reliable_vertices]
        responses = responses[order]

        print(
            f"subj{subject:02d} {hemisphere}: {solver}, "
            f"train={train_indices.size}, heldout={heldout_indices.size}, "
            f"features={features.shape[1]}, vertices={reliable_vertices.size}"
        )
        if solver == "official":
            prediction, local_corr, local_r2, local_alphas = fit_official_ridge(
                features[train_indices],
                responses[train_indices],
                features[heldout_indices],
                responses[heldout_indices],
                inner_seed,
            )
        else:
            result = fit_source_equivalent_ridge(
                features[train_indices],
                responses[train_indices],
                features[heldout_indices],
                responses[heldout_indices],
                inner_seed=inner_seed,
                target_batch_size=target_batch_size,
                alpha_batch_size=alpha_batch_size,
            )
            prediction = result.prediction
            local_corr = result.correlation
            local_r2 = result.r2
            local_alphas = result.best_alphas

        correlation = np.full(reliable.size, np.nan, dtype=np.float32)
        r2 = np.full(reliable.size, np.nan, dtype=np.float32)
        best_alphas = np.full(reliable.size, np.nan, dtype=np.float64)
        correlation[reliable_vertices] = local_corr.astype(np.float32)
        r2[reliable_vertices] = local_r2.astype(np.float32)
        best_alphas[reliable_vertices] = local_alphas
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
                prediction.astype(np.float32),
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
            "mean_correlation_reliable_visual": float(np.mean(local_corr)),
            "mean_r2_reliable_visual": float(np.mean(local_r2)),
            "roi_summary": roi_summary,
        }

    summary = {
        "subject": subject,
        "model": model_name,
        "method": "Clip2Brain source-faithful encoding adaptation",
        "solver": solver,
        "upstream_commit": UPSTREAM_COMMIT,
        "protocol_id": PROTOCOL_ID,
        "sample_order": "ascending_nsd_id",
        "response_preprocessing": "released_algonauts_aggregated_surface_responses",
        "outer_test_size": OUTER_TEST_SIZE,
        "outer_seed": outer_seed,
        "inner_validation_size": 0.15,
        "inner_seed": inner_seed,
        "n_alphas": N_ALPHAS,
        "target_batch_size": target_batch_size,
        "alpha_batch_size": alpha_batch_size,
        "alpha_min": float(source_alpha_grid(features.shape[1]).min()),
        "alpha_max": float(source_alpha_grid(features.shape[1]).max()),
        "feature_normalization": "mean_center_only_in_ridge",
        "feature_l2_normalized": False,
        "numeric_precision": "float64",
        "train_samples": int(train_indices.size),
        "heldout_samples": int(heldout_indices.size),
        "prf_r2_threshold": prf_r2_threshold,
        "hemispheres": summaries,
        "limitation": (
            "Algonauts responses do not expose original NSD run/trial betas; "
            "run-wise z-scoring and repeat averaging cannot be rerun here."
        ),
    }
    write_json(destination / "summary.json", summary)
    print(json.dumps(summary, indent=2))


def build_parser() -> argparse.ArgumentParser:
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("extract", "fit", "run"))
    parser.add_argument("--workspace", type=Path, default=root)
    parser.add_argument(
        "--output-dir", type=Path, default=root / "clip2brain_results"
    )
    parser.add_argument("--subjects", type=int, nargs="+", default=[1])
    parser.add_argument("--model", choices=tuple(MODEL_SLUGS), default="ViT-B/32")
    parser.add_argument("--solver", choices=("official", "equivalent"), default="official")
    parser.add_argument("--batch-size", type=int, default=128)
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
                workspace=workspace,
                output_dir=output_dir,
                subject=subject,
                model_name=args.model,
                batch_size=args.batch_size,
                num_workers=args.num_workers,
                limit=None,
                force=args.force,
            )
    if args.command in ("fit", "run"):
        for subject in args.subjects:
            fit_subject(
                workspace=workspace,
                output_dir=output_dir,
                subject=subject,
                model_name=args.model,
                solver=args.solver,
                prf_r2_threshold=args.prf_r2_threshold,
                outer_seed=args.outer_seed,
                inner_seed=args.inner_seed,
                target_batch_size=args.target_batch_size,
                alpha_batch_size=args.alpha_batch_size,
                save_predictions=args.save_predictions,
            )


if __name__ == "__main__":
    main()
