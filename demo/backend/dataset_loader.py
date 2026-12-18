"""Dataset loaders for CIFAR-100-C, Tiny-ImageNet-C, and ImageNet-C (Severity 5)."""

from __future__ import annotations

import concurrent.futures as cf
import io
import json
import tarfile
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import requests
from huggingface_hub import hf_hub_download
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = Path(__file__).resolve().parent
DEFAULT_CACHE_DIR = BACKEND_DIR / "cache"

LOCAL_CIFAR100_DIR = REPO_ROOT / "dataset" / "CIFAR-100-C"
LOCAL_TINY_DIR = REPO_ROOT / "dataset" / "Tiny-ImageNet-C"

HF_CIFAR100_REPO = "WNJXYK/TTA-CIFAR-100-C"
HF_TINY_REPO = "ifm23/TinyImageNet-C"
HF_IMAGENET_C_DATASET = "WNJXYK/TTA-ImageNet-C"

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

SUPPORTED_DATASETS = {
    "cifar100": {
        "id": "cifar100",
        "name": "CIFAR-100-C",
        "num_classes": 100,
        "img_size": 32,
        "default_samples": 512,
        "requires_checkpoint": True,
    },
    "tiny_imagenet": {
        "id": "tiny_imagenet",
        "name": "Tiny-ImageNet-C",
        "num_classes": 200,
        "img_size": 224,
        "default_samples": 256,
        "requires_checkpoint": True,
    },
    "imagenet_c": {
        "id": "imagenet_c",
        "name": "ImageNet-C",
        "num_classes": 1000,
        "img_size": 224,
        "default_samples": 256,
        "requires_checkpoint": False,
    },
}


def get_class_names(dataset: str) -> list[str]:
    """Return ordered human-readable class names for the given dataset."""
    if dataset == "cifar100":
        import conf
        return list(conf.CIFAR100Opt["classes"])

    if dataset == "tiny_imagenet":
        tiny_cls_path = BACKEND_DIR / "tiny_classes.json"
        if tiny_cls_path.exists():
            data = json.loads(tiny_cls_path.read_text(encoding="utf-8"))
            return list(data["classes"])
        tiny_samples_path = REPO_ROOT / "demo" / "public" / "data" / "tiny_samples.json"
        if tiny_samples_path.exists():
            data = json.loads(tiny_samples_path.read_text(encoding="utf-8"))
            return list(data["classes"])
        return [f"class_{i}" for i in range(200)]

    if dataset == "imagenet_c":
        from torchvision.models import ResNet18_Weights
        return list(ResNet18_Weights.IMAGENET1K_V1.meta["categories"])

    raise ValueError(f"Unsupported dataset: {dataset}")


def _decode_parquet_image(val) -> np.ndarray:
    if isinstance(val, dict) and "bytes" in val:
        return np.asarray(Image.open(io.BytesIO(val["bytes"])).convert("RGB"), dtype=np.uint8)
    if isinstance(val, (bytes, bytearray)):
        return np.asarray(Image.open(io.BytesIO(val)).convert("RGB"), dtype=np.uint8)
    if isinstance(val, np.ndarray):
        return val.astype(np.uint8)
    raise TypeError(f"Unsupported parquet image column type: {type(val)}")


def _load_raw_cifar100c(corruption: str, cache_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    local_imgs = LOCAL_CIFAR100_DIR / "corrupted" / "severity-5" / f"{corruption}.npy"
    local_labels = LOCAL_CIFAR100_DIR / "origin" / "labels.npy"
    if local_imgs.exists() and local_labels.exists():
        return np.load(local_imgs).astype(np.uint8), np.load(local_labels).astype(np.int64)

    cache_dir.mkdir(parents=True, exist_ok=True)
    cached_npz = cache_dir / f"{corruption}_severity_5.npz"
    if cached_npz.exists():
        with np.load(cached_npz) as z:
            return z["images"].astype(np.uint8), z["labels"].astype(np.int64)

    pq_path = hf_hub_download(
        repo_id=HF_CIFAR100_REPO,
        filename=f"data/{corruption}/severity_5/data-00000.parquet",
        repo_type="dataset",
        local_dir=str(cache_dir),
    )
    df = pq.read_table(pq_path).to_pandas()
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
    if corruption not in CORRUPTIONS_15:
        raise ValueError(f"Unsupported corruption '{corruption}'.")
    resolved_cache = cache_dir if cache_dir is not None else DEFAULT_CACHE_DIR
    imgs, labels = _load_raw_cifar100c(corruption, resolved_cache)
    total = len(imgs)
    take = min(max(1, int(n_samples)), total)
    if shuffle:
        perm = np.random.default_rng(int(seed)).permutation(total)[:take]
        return imgs[perm], labels[perm]
    return imgs[:take], labels[:take]


def _load_tiny_wnids() -> dict[str, int]:
    tiny_cls_path = BACKEND_DIR / "tiny_classes.json"
    data = json.loads(tiny_cls_path.read_text(encoding="utf-8"))
    return {w: i for i, w in enumerate(data["wnids"])}


def _load_raw_tiny_imagenet_c(corruption: str, cache_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    wnid_to_idx = _load_tiny_wnids()

    local_corr_dir = LOCAL_TINY_DIR / "corrupted" / corruption / "5"
    if local_corr_dir.exists():
        imgs_list, labels_list = [], []
        for wnid_dir in sorted(local_corr_dir.iterdir()):
            if not wnid_dir.is_dir() or wnid_dir.name not in wnid_to_idx:
                continue
            cls_idx = wnid_to_idx[wnid_dir.name]
            for img_file in sorted(wnid_dir.iterdir()):
                if img_file.suffix.lower() in (".jpeg", ".jpg", ".png"):
                    imgs_list.append(np.asarray(Image.open(img_file).convert("RGB"), dtype=np.uint8))
                    labels_list.append(cls_idx)
        if imgs_list:
            return np.stack(imgs_list, axis=0), np.asarray(labels_list, dtype=np.int64)

    tiny_cache = cache_dir / "tiny_imagenet"
    tiny_cache.mkdir(parents=True, exist_ok=True)
    cached_npz = tiny_cache / f"{corruption}_severity_5.npz"
    if cached_npz.exists():
        with np.load(cached_npz) as z:
            return z["images"].astype(np.uint8), z["labels"].astype(np.int64)

    tar_path = hf_hub_download(
        repo_id=HF_TINY_REPO,
        filename="tiny-imagenet-c.tar",
        repo_type="dataset",
        local_dir=str(tiny_cache),
    )

    entries = []
    with tarfile.open(tar_path, "r") as tf:
        for member in tf:
            if not member.isfile() or not member.name.lower().endswith((".jpeg", ".jpg", ".png")):
                continue
            parts = member.name.replace("\\", "/").split("/")
            if len(parts) < 5:
                continue
            corr, sev, wnid, fname = parts[-4], parts[-3], parts[-2], parts[-1]
            if corr == corruption and sev == "5" and wnid in wnid_to_idx:
                entries.append((wnid, fname, member))

        entries.sort(key=lambda x: (x[0], x[1]))
        if not entries:
            raise RuntimeError(f"No severity-5 images found for {corruption} in {tar_path}")

        imgs_list, labels_list = [], []
        for wnid, _, member in entries:
            fobj = tf.extractfile(member)
            pil_img = Image.open(io.BytesIO(fobj.read())).convert("RGB")
            imgs_list.append(np.asarray(pil_img, dtype=np.uint8))
            labels_list.append(wnid_to_idx[wnid])

    imgs = np.stack(imgs_list, axis=0)
    labels = np.asarray(labels_list, dtype=np.int64)
    np.savez(cached_npz, images=imgs, labels=labels)
    return imgs, labels


def load_tiny_imagenet_c_corruption(
    corruption: str,
    n_samples: int,
    seed: int = 0,
    shuffle: bool = True,
    cache_dir: Path | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    if corruption not in CORRUPTIONS_15:
        raise ValueError(f"Unsupported corruption '{corruption}'.")
    resolved_cache = cache_dir if cache_dir is not None else DEFAULT_CACHE_DIR
    imgs, labels = _load_raw_tiny_imagenet_c(corruption, resolved_cache)
    total = len(imgs)
    take = min(max(1, int(n_samples)), total)
    if shuffle:
        perm = np.random.default_rng(int(seed)).permutation(total)[:take]
        return imgs[perm], labels[perm]
    return imgs[:take], labels[:take]


def load_imagenet_c_corruption(
    corruption: str,
    n_samples: int,
    seed: int = 0,
    shuffle: bool = True,
    cache_dir: Path | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Stream distributed severity-5 rows across ImageNet-1K classes via HF Datasets Server."""
    if corruption not in CORRUPTIONS_15:
        raise ValueError(f"Unsupported corruption '{corruption}'.")

    resolved_cache = (cache_dir if cache_dir is not None else DEFAULT_CACHE_DIR) / "imagenet_c"
    resolved_cache.mkdir(parents=True, exist_ok=True)
    take = min(max(1, int(n_samples)), 50000)

    cached_npz = resolved_cache / f"{corruption}_s5_n{take}_seed{seed}.npz"
    if cached_npz.exists():
        with np.load(cached_npz) as z:
            return z["images"].astype(np.uint8), z["labels"].astype(np.int64)

    # WNJXYK/TTA-ImageNet-C stores 50,000 rows sorted by class (50 rows/class across 1,000 classes).
    # Sample evenly spaced chunks across classes so batches cover diverse ImageNet-1K categories quickly.
    n_chunks = min(32, max(8, (take + 15) // 16))
    per_chunk = max(1, (take + n_chunks - 1) // n_chunks)
    offsets = np.linspace(0, 50000 - per_chunk, n_chunks, dtype=int)
    shift = (int(seed) * 17) % 50
    offsets = [int(min(50000 - per_chunk, o + shift)) for o in offsets]

    def _fetch_page(offset: int) -> list[tuple[str, int]]:
        url = (
            "https://datasets-server.huggingface.co/rows"
            f"?dataset=WNJXYK%2FTTA-ImageNet-C&config={corruption}&split=severity_5"
            f"&offset={offset}&length={per_chunk}"
        )
        resp = requests.get(url, timeout=30)
        resp.raise_for_status()
        rows = resp.json()["rows"]
        return [(r["row"]["image"]["src"], int(r["row"]["label"])) for r in rows]

    items: list[tuple[str, int]] = []
    with cf.ThreadPoolExecutor(max_workers=8) as ex:
        for page_rows in ex.map(_fetch_page, offsets):
            items.extend(page_rows)
    items = items[:take]

    def _fetch_img(entry: tuple[str, int]) -> tuple[np.ndarray, int]:
        img_url, lbl = entry
        resp = requests.get(img_url, timeout=30)
        resp.raise_for_status()
        pil_img = Image.open(io.BytesIO(resp.content)).convert("RGB").resize((224, 224), Image.BILINEAR)
        return np.asarray(pil_img, dtype=np.uint8), lbl

    imgs_list, labels_list = [], []
    with cf.ThreadPoolExecutor(max_workers=16) as ex:
        for arr, lbl in ex.map(_fetch_img, items):
            imgs_list.append(arr)
            labels_list.append(lbl)

    imgs = np.stack(imgs_list, axis=0)
    labels = np.asarray(labels_list, dtype=np.int64)
    if shuffle:
        perm = np.random.default_rng(int(seed)).permutation(len(imgs))
        imgs = imgs[perm]
        labels = labels[perm]

    np.savez(cached_npz, images=imgs, labels=labels)
    return imgs, labels


def load_corruption_samples(
    dataset: str,
    corruption: str,
    n_samples: int,
    seed: int = 0,
    shuffle: bool = True,
    cache_dir: Path | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    if dataset == "cifar100":
        return load_cifar100c_corruption(corruption, n_samples, seed=seed, shuffle=shuffle, cache_dir=cache_dir)
    if dataset == "tiny_imagenet":
        return load_tiny_imagenet_c_corruption(corruption, n_samples, seed=seed, shuffle=shuffle, cache_dir=cache_dir)
    if dataset == "imagenet_c":
        return load_imagenet_c_corruption(corruption, n_samples, seed=seed, shuffle=shuffle, cache_dir=cache_dir)
    raise ValueError(f"Unsupported dataset: {dataset}")
