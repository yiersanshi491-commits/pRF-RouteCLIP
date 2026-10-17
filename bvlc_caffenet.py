"""BVLC reference CaffeNet activation extraction through OpenCV DNN."""

from __future__ import annotations

import hashlib
from pathlib import Path

import cv2
import numpy as np


FEATURE_NAMES = ("conv1", "conv2", "conv3", "conv4", "conv5", "fc6", "fc7", "fc8")
# The Caffe blobs are modified by in-place ReLU layers. Requesting these layer
# outputs reproduces the non-negative blob values saved by the source pipeline.
CAFFE_OUTPUT_LAYER_NAMES = (
    "relu1",
    "relu2",
    "relu3",
    "relu4",
    "relu5",
    "relu6",
    "relu7",
    "fc8",
)
EXPECTED_MODEL_BYTES = 243862418
EXPECTED_MODEL_MD5 = "af678f0bd3cdd2437e35679d88665170"
CAFFE_BGR_MEAN = (104.00698793, 116.66876762, 122.67891434)


def file_md5(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.md5()
    with path.open("rb") as stream:
        while chunk := stream.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def validate_model_file(path: Path, *, check_hash: bool = True) -> dict[str, object]:
    if not path.exists():
        raise FileNotFoundError(path)
    size = path.stat().st_size
    if size != EXPECTED_MODEL_BYTES:
        raise ValueError(
            f"Incomplete or unexpected CaffeNet weights: {size} bytes, "
            f"expected {EXPECTED_MODEL_BYTES}"
        )
    checksum = file_md5(path) if check_hash else None
    if check_hash and checksum != EXPECTED_MODEL_MD5:
        raise ValueError(
            f"CaffeNet MD5 mismatch: {checksum}, expected {EXPECTED_MODEL_MD5}"
        )
    return {"bytes": size, "md5": checksum}


def load_network(prototxt: Path, weights: Path):
    validate_model_file(weights)
    network = cv2.dnn.readNetFromCaffe(str(prototxt), str(weights))
    network.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
    network.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
    return network


def load_bgr_images(paths: list[Path]) -> list[np.ndarray]:
    images = []
    for path in paths:
        # cv2.imread uses an ANSI path API on this Windows build. Reading bytes
        # with NumPy preserves non-ASCII workspace paths.
        encoded = np.fromfile(path, dtype=np.uint8)
        image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Cannot read image: {path}")
        height, width = image.shape[:2]
        scale = 256.0 / min(height, width)
        resized = cv2.resize(
            image,
            (int(round(width * scale)), int(round(height * scale))),
            interpolation=cv2.INTER_LINEAR,
        )
        top = (resized.shape[0] - 227) // 2
        left = (resized.shape[1] - 227) // 2
        images.append(resized[top : top + 227, left : left + 227])
    return images


def extract_activations(
    network,
    paths: list[Path],
    *,
    batch_size: int = 16,
) -> list[np.ndarray]:
    """Extract post-ReLU conv/fc blobs in stable sample order."""
    activations: list[np.ndarray] | None = None
    for start in range(0, len(paths), batch_size):
        stop = min(start + batch_size, len(paths))
        images = load_bgr_images(paths[start:stop])
        blob = cv2.dnn.blobFromImages(
            images,
            scalefactor=1.0,
            size=(227, 227),
            mean=CAFFE_BGR_MEAN,
            swapRB=False,
            crop=False,
        )
        network.setInput(blob)
        outputs = network.forward(list(CAFFE_OUTPUT_LAYER_NAMES))
        if activations is None:
            activations = [
                np.empty((len(paths), *values.shape[1:]), dtype=np.float32)
                for values in outputs
            ]
        for destination, values in zip(activations, outputs):
            destination[start:stop] = np.asarray(values, dtype=np.float32)
    if activations is None:
        raise ValueError("At least one image is required")
    return activations


def extract_activation_batch(network, paths: list[Path]) -> list[np.ndarray]:
    """Extract one activation batch without allocating a full-dataset buffer."""
    if not paths:
        raise ValueError("At least one image is required")
    images = load_bgr_images(paths)
    blob = cv2.dnn.blobFromImages(
        images,
        scalefactor=1.0,
        size=(227, 227),
        mean=CAFFE_BGR_MEAN,
        swapRB=False,
        crop=False,
    )
    network.setInput(blob)
    return [
        np.asarray(values, dtype=np.float32)
        for values in network.forward(list(CAFFE_OUTPUT_LAYER_NAMES))
    ]
