"""Map official NSD pRF surface parameters into Algonauts challenge space."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from urllib.request import urlopen

import nibabel as nib
import numpy as np
import h5py
from scipy.io import loadmat

from reproduce_algonauts import subject_paths, write_json


S3_ROOT = "https://natural-scenes-dataset.s3.amazonaws.com/nsddata/freesurfer"
PARAMETERS = {
    "angle": "prfangle",
    "eccentricity": "prfeccentricity",
    "size": "prfsize",
    "r2": "prfR2",
}
NSDCODE_COMMIT = "bfd36a503cc90a3eb3ebfd69b269403f7e186924"


def source_url(subject: int, path: Path) -> str:
    directory = "surf" if path.suffix == ".mat" else "label"
    return f"{S3_ROOT}/subj{subject:02d}/{directory}/{path.name}"


def valid_source_file(path: Path) -> bool:
    if not path.exists() or path.stat().st_size == 0:
        return False
    try:
        if path.suffix == ".mat":
            validix = load_validix(path)
            return validix.size == 163842
        return np.asarray(nib.load(str(path)).dataobj).size > 0
    except (EOFError, OSError, ValueError, KeyError, nib.filebasedimages.ImageFileError):
        return False


def load_validix(path: Path) -> np.ndarray:
    try:
        return np.asarray(loadmat(path)["validix"])
    except NotImplementedError:
        with h5py.File(path, "r") as archive:
            return np.asarray(archive["validix"])


def download_sources(source: Path, subject: int) -> None:
    source.mkdir(parents=True, exist_ok=True)
    names = []
    for hemisphere in ("lh", "rh"):
        names.append(f"{hemisphere}.orig_to_fsaverage.mat")
        names.append(f"{hemisphere}.prf-visualrois.mgz")
        names.extend(
            f"{hemisphere}.{parameter}.mgz" for parameter in PARAMETERS.values()
        )
    for name in names:
        destination = source / name
        if valid_source_file(destination):
            print(f"Found {destination.name}, skipping download")
            continue
        temporary = destination.with_name(
            f".{destination.stem}.download{destination.suffix}"
        )
        url = source_url(subject, destination)
        for attempt in range(1, 6):
            print(f"Downloading {url} (attempt {attempt}/5)")
            try:
                with urlopen(url) as response, temporary.open("wb") as output:
                    expected_bytes = response.headers.get("Content-Length")
                    while chunk := response.read(1024 * 1024):
                        output.write(chunk)
                if temporary.stat().st_size == 0:
                    raise ValueError(f"Downloaded empty file from {url}")
                if (
                    expected_bytes is not None
                    and temporary.stat().st_size != int(expected_bytes)
                ):
                    raise ValueError(
                        f"Incomplete download from {url}: "
                        f"{temporary.stat().st_size} of {expected_bytes} bytes"
                    )
                if not valid_source_file(temporary):
                    raise ValueError(f"Downloaded invalid source file from {url}")
                temporary.replace(destination)
                break
            except (EOFError, OSError, ValueError) as error:
                if attempt == 5:
                    raise
                print(f"Download failed: {error}; retrying", flush=True)
                time.sleep(attempt)
            finally:
                if temporary.exists():
                    temporary.unlink()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_mgz(path: Path) -> np.ndarray:
    return np.asarray(nib.load(str(path)).dataobj, dtype=np.float32).reshape(-1)


def prepare_hemisphere(
    source: Path,
    roi_dir: Path,
    destination: Path,
    hemisphere: str,
    subject: int,
) -> dict[str, object]:
    mapping_path = source / f"{hemisphere}.orig_to_fsaverage.mat"
    native_indices = load_validix(mapping_path).reshape(-1).astype(np.int64) - 1
    if native_indices.shape != (163842,) or native_indices.min() < 0:
        raise ValueError(f"Unexpected {hemisphere} native-to-fsaverage mapping")

    native_roi_path = source / f"{hemisphere}.prf-visualrois.mgz"
    native_roi = load_mgz(native_roi_path).astype(np.int64)
    fsaverage_roi = native_roi[native_indices]
    expected_roi = np.load(
        roi_dir / f"{hemisphere}.prf-visualrois_fsaverage_space.npy"
    )
    mismatch_mask = fsaverage_roi != expected_roi
    mismatches = int(mismatch_mask.sum())
    allowed_algonauts_exclusions = (
        mismatch_mask & (fsaverage_roi > 0) & (expected_roi == 0)
    )
    if mismatches != int(allowed_algonauts_exclusions.sum()):
        raise ValueError(
            f"{hemisphere} mapped pRF ROI has conflicting Algonauts labels at "
            f"{mismatches - int(allowed_algonauts_exclusions.sum())} vertices"
        )
    raw_roi_mapping_agreement = float(np.mean(~mismatch_mask))
    # Algonauts removes a few official NSD boundary/island vertices for some
    # subjects. Use its released ROI as the evaluation mask while retaining
    # the independently measured continuous pRF parameters at every vertex.
    fsaverage_roi = expected_roi.astype(np.int64, copy=False)

    fsaverage = {}
    source_files = [mapping_path, native_roi_path]
    for output_name, source_name in PARAMETERS.items():
        path = source / f"{hemisphere}.{source_name}.mgz"
        values = load_mgz(path)
        if native_indices.max() >= values.size:
            raise ValueError(f"{hemisphere} mapping exceeds {path.name}")
        fsaverage[output_name] = values[native_indices]
        source_files.append(path)

    angle_radians = np.deg2rad(fsaverage["angle"])
    fsaverage["x_degrees"] = fsaverage["eccentricity"] * np.cos(angle_radians)
    fsaverage["y_degrees"] = fsaverage["eccentricity"] * np.sin(angle_radians)
    fsaverage["visual_roi"] = fsaverage_roi.astype(np.int16)

    challenge_mask = np.load(
        roi_dir / f"{hemisphere}.all-vertices_fsaverage_space.npy"
    ).astype(bool)
    if int(challenge_mask.sum()) == 0:
        raise ValueError(f"Empty {hemisphere} challenge mask")

    destination.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        destination / f"{hemisphere}_prf_fsaverage.npz",
        **{name: np.asarray(values, dtype=np.float32) for name, values in fsaverage.items()},
    )
    challenge = {
        name: np.asarray(values[challenge_mask], dtype=np.float32)
        for name, values in fsaverage.items()
    }
    np.savez_compressed(
        destination / f"{hemisphere}_prf_challenge.npz", **challenge
    )

    finite = np.logical_and.reduce(
        [np.isfinite(challenge[name]) for name in PARAMETERS]
    )
    reliable_visual = (
        finite
        & (challenge["visual_roi"] > 0)
        & (challenge["r2"] >= 10)
        & (challenge["size"] > 0)
    )
    return {
        "fsaverage_vertices": int(fsaverage_roi.size),
        "challenge_vertices": int(challenge_mask.sum()),
        "roi_mapping_agreement": raw_roi_mapping_agreement,
        "roi_mapping_exact": mismatches == 0,
        "roi_mapping_agreement_after_reconciliation": 1.0,
        "algonauts_excluded_official_roi_vertices": mismatches,
        "roi_reconciliation": (
            "exact"
            if mismatches == 0
            else "algonauts_zero_mask_applied_to_official_extra_vertices"
        ),
        "finite_vertices": int(finite.sum()),
        "visual_roi_vertices": int(np.sum(challenge["visual_roi"] > 0)),
        "reliable_visual_vertices_r2_ge_10": int(reliable_visual.sum()),
        "source_files": {
            path.name: {
                "bytes": path.stat().st_size,
                "sha256": sha256(path),
                "url": source_url(subject, path),
            }
            for path in source_files
        },
    }


def main() -> None:
    workspace = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=workspace)
    parser.add_argument("--subject", type=int, default=1)
    parser.add_argument("--source-dir", type=Path)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="Download missing official NSD pRF source files from S3",
    )
    args = parser.parse_args()
    if not 1 <= args.subject <= 8:
        raise ValueError("Algonauts 2023 subjects are numbered 1 through 8")

    subject_root = Path(subject_paths(args.workspace.resolve(), args.subject)["root"])
    roi_dir = subject_root / "roi_masks"
    default_source = workspace / "nsd_prf" / f"subj{args.subject:02d}"
    source = (args.source_dir or default_source).resolve()
    destination = (args.output_dir or source / "processed").resolve()
    if args.download:
        download_sources(source, args.subject)
    hemispheres = {
        hemisphere: prepare_hemisphere(
            source, roi_dir, destination, hemisphere, args.subject
        )
        for hemisphere in ("lh", "rh")
    }
    summary = {
        "subject": args.subject,
        "coordinate_convention": {
            "angle_degrees": "0=right, 90=upper, 180=left, 270=lower",
            "x_degrees": "eccentricity * cos(angle)",
            "y_degrees": "eccentricity * sin(angle), positive is upper visual field",
            "stimulus_extent_degrees": [-4.2, 4.2],
        },
        "mapping": "MATLAB 1-based validix converted to Python 0-based indexing",
        "nsdcode_commit": NSDCODE_COMMIT,
        "hemispheres": hemispheres,
    }
    write_json(destination / "summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
