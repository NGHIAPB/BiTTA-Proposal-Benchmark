"""Dataset loader for CIFAR-100-C (Severity 5) for the Live GPU backend.

Prefers local numpy files under ``dataset/CIFAR-100-C/`` if present, otherwise
downloads and caches the corresponding Severity-5 parquet file from
``WNJXYK/TTA-CIFAR-100-C`` on Hugging Face.
"""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CACHE_DIR = Path(__file__).resolve().parent / "cache"
LOCAL_DATASET_DIR = REPO_ROOT / "dataset" / "CIFAR-100-C"
HF_REPO_ID = "WNJXYK/TTA-CIFAR-100-C"

CORRUPTIONS_15 = [
    "gaussian_noise",
    "shot_noise",
    "impulse_noise",
    "defocus_blur",
    "glass_blur",
    "motion_blur",
    "zoom_blur",
    "snow",
    "frost",
    "fog",
    "brightness",
    "contrast",
    "elastic_transform",
    "pixelate",
    "jpeg_compression",
]


def _decode_parquet_image(val) -> np.ndarray:
    """Decode a single parquet image entry to an RGB uint8 HWC numpy array."""
    if isinstance(val, dict) and "bytes" in val:
        pil_img = Image.open(io.BytesIO(val["bytes"])).convert("RGB")
        return np.asarray(pil_img, dtype=np.uint8)
    if isinstance(val, (bytes, bytearray)):
        pil_img = Image.open(io.BytesIO(val)).convert("RGB")
        return np.asarray(pil_img, dtype=np.uint8)
    if isinstance(val, np.ndarray):
        return val.astype(np.uint8)
    raise TypeError(f"Unsupported parquet image column type: {type(val)}")


def _load_raw_corruption(corruption: str, cache_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load full (10000, 32, 32, 3) uint8 images and (10000,) int64 labels."""
    if corruption not in CORRUPTIONS_15:
        raise ValueError(f"Unsupported corruption '{corruption}'. Must be one of {CORRUPTIONS_15}.")

    local_imgs = LOCAL_DATASET_DIR / "corrupted" / "severity-5" / f"{corruption}.npy"
    local_labels = LOCAL_DATASET_DIR / "origin" / "labels.npy"
    if local_imgs.exists() and local_labels.exists():
        imgs = np.load(local_imgs)
        labels = np.load(local_labels)
        return imgs.astype(np.uint8), labels.astype(np.int64)

    cache_dir.mkdir(parents=True, exist_ok=True)
    cached_npz = cache_dir / f"{corruption}_severity_5.npz"
    if cached_npz.exists():
        with np.load(cached_npz) as z:
            return z["images"].astype(np.uint8), z["labels"].astype(np.int64)

    pq_relpath = f"data/{corruption}/severity_5/data-00000.parquet"
    pq_path = hf_hub_download(
        repo_id=HF_REPO_ID,
        filename=pq_relpath,
        repo_type="dataset",
        local_dir=str(cache_dir),
    )

    table = pq.read_table(pq_path)
    df = table.to_pandas()
    labels = df["label"].to_numpy(dtype=np.int64)
    imgs = np.stack([_decode_parquet_image(v) for v in df["image"].tolist()], axis=0)

    np.savez(cached_npz, images=imgs, labels=labels)
    return imgs, labels


def load_cifar100c_corruption(
    corruption: str,
    n_samples: int,
    seed: int = 0,
    shuffle: bool = True,
    cache_dir: Path | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Load CIFAR-100-C severity-5 samples for a single corruption.

    Args:
        corruption: One of ``CORRUPTIONS_15``.
        n_samples: Number of samples to return (clamped to available size).
        seed: Random seed for deterministic stream ordering when ``shuffle=True``.
        shuffle: Whether to apply a deterministic permutation (matching ``tgt_train_dist=1``).
        cache_dir: Optional directory for cached parquet/npz files.

    Returns:
        Tuple of ``(images_uint8_nhwc, labels_int64)``.
    """
    resolved_cache = cache_dir if cache_dir is not None else DEFAULT_CACHE_DIR
    imgs, labels = _load_raw_corruption(corruption, resolved_cache)

    total = len(imgs)
    take = min(max(1, int(n_samples)), total)
    if shuffle:
        rng = np.random.default_rng(int(seed))
        perm = rng.permutation(total)[:take]
        return imgs[perm], labels[perm]

    return imgs[:take], labels[:take]
