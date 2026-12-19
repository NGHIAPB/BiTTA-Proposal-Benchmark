"""Dataset loaders for CIFAR-100-C, Tiny-ImageNet-C, and ImageNet-C (Severity 5)."""

from __future__ import annotations

import io
import json
import shutil
import tarfile
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from PIL import Image

from .corruptions import apply_corruption

REPO_ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = Path(__file__).resolve().parent
DEFAULT_CACHE_DIR = BACKEND_DIR / "cache"

LOCAL_CIFAR100_DIR = REPO_ROOT / "dataset" / "CIFAR-100-C"
LOCAL_TINY_DIR = REPO_ROOT / "dataset" / "Tiny-ImageNet-C"

HF_CIFAR100_REPO = "WNJXYK/TTA-CIFAR-100-C"
HF_TINY_REPO = "ifm23/TinyImageNet-C"
HF_IMAGENET_C_DATASET = "WNJXYK/TTA-ImageNet-C"

NATURAL_DOMAIN_ID = "field_natural"

PATHMNIST_CLASSES: list[str] = [
    "adipose",
    "background",
    "debris",
    "lymphocytes",
    "mucus",
    "smooth muscle",
    "normal colon mucosa",
    "cancer-associated stroma",
    "colorectal adenocarcinoma epithelium",
]

PLANTDOC_CLASS_MAPPING: list[tuple[str, str]] = [
    ("Apple Scab Leaf", "Apple___Apple_scab"),
    ("Apple leaf", "Apple___healthy"),
    ("Apple rust leaf", "Apple___Cedar_apple_rust"),
    ("Bell_pepper leaf", "Pepper,_bell___healthy"),
    ("Bell_pepper leaf spot", "Pepper,_bell___Bacterial_spot"),
    ("Blueberry leaf", "Blueberry___healthy"),
    ("Cherry leaf", "Cherry_(including_sour)___healthy"),
    ("Corn Gray leaf spot", "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot"),
    ("Corn leaf blight", "Corn_(maize)___Northern_Leaf_Blight"),
    ("Corn rust leaf", "Corn_(maize)___Common_rust_"),
    ("Peach leaf", "Peach___healthy"),
    ("Potato leaf early blight", "Potato___Early_blight"),
    ("Potato leaf late blight", "Potato___Late_blight"),
    ("Raspberry leaf", "Raspberry___healthy"),
    ("Soyabean leaf", "Soybean___healthy"),
    ("Squash Powdery mildew leaf", "Squash___Powdery_mildew"),
    ("Strawberry leaf", "Strawberry___healthy"),
    ("Tomato Early blight leaf", "Tomato___Early_blight"),
    ("Tomato Septoria leaf spot", "Tomato___Septoria_leaf_spot"),
    ("Tomato leaf", "Tomato___healthy"),
    ("Tomato leaf bacterial spot", "Tomato___Bacterial_spot"),
    ("Tomato leaf late blight", "Tomato___Late_blight"),
    ("Tomato leaf mosaic virus", "Tomato___Tomato_mosaic_virus"),
    ("Tomato leaf yellow virus", "Tomato___Tomato_Yellow_Leaf_Curl_Virus"),
    ("Tomato mold leaf", "Tomato___Leaf_Mold"),
    ("Tomato two spotted spider mites leaf", "Tomato___Spider_mites Two-spotted_spider_mite"),
    ("grape leaf", "Grape___healthy"),
    ("grape leaf black rot", "Grape___Black_rot"),
]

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
        "shift_mode": "corruptions",
        "continuous_only": False,
        "category": "benchmark",
    },
    "tiny_imagenet": {
        "id": "tiny_imagenet",
        "name": "Tiny-ImageNet-C",
        "num_classes": 200,
        "img_size": 224,
        "default_samples": 256,
        "requires_checkpoint": True,
        "shift_mode": "corruptions",
        "continuous_only": False,
        "category": "benchmark",
    },
    "imagenet_c": {
        "id": "imagenet_c",
        "name": "ImageNet-C",
        "num_classes": 1000,
        "img_size": 224,
        "default_samples": 256,
        "requires_checkpoint": False,
        "shift_mode": "corruptions",
        "continuous_only": False,
        "category": "benchmark",
    },
    "food101": {
        "id": "food101",
        "name": "Food-101",
        "num_classes": 101,
        "img_size": 224,
        "default_samples": 256,
        "requires_checkpoint": True,
        "shift_mode": "corruptions",
        "continuous_only": True,
        "category": "application",
        "hf_repo": "ethz/food101",
    },
    "resisc45": {
        "id": "resisc45",
        "name": "NWPU-RESISC45 Satellite",
        "num_classes": 45,
        "img_size": 224,
        "default_samples": 256,
        "requires_checkpoint": True,
        "shift_mode": "corruptions",
        "continuous_only": True,
        "category": "application",
        "hf_repo": "timm/resisc45",
    },
    "plantdoc": {
        "id": "plantdoc",
        "name": "PlantVillage → PlantDoc",
        "num_classes": 28,
        "img_size": 224,
        "default_samples": 512,
        "requires_checkpoint": True,
        "shift_mode": "natural",
        "continuous_only": True,
        "category": "application",
        "hf_repo": "Project-AgML/plant_doc_classification",
    },
    "pathmnist": {
        "id": "pathmnist",
        "name": "PathMNIST Medical",
        "num_classes": 9,
        "img_size": 224,
        "default_samples": 256,
        "requires_checkpoint": True,
        "shift_mode": "corruptions",
        "continuous_only": True,
        "category": "application",
        "hf_repo": "danjacobellis/pathmnist_224",
    },
    "stanford_cars": {
        "id": "stanford_cars",
        "name": "Stanford Cars",
        "num_classes": 196,
        "img_size": 224,
        "default_samples": 256,
        "requires_checkpoint": True,
        "shift_mode": "corruptions",
        "continuous_only": True,
        "category": "application",
        "hf_repo": "tanganke/stanford_cars",
    },
}


def get_valid_domains(dataset: str) -> list[str]:
    meta = SUPPORTED_DATASETS.get(dataset)
    if meta is None:
        raise ValueError(f"Unsupported dataset: {dataset}")
    if meta.get("shift_mode") == "natural":
        return [NATURAL_DOMAIN_ID]
    return list(CORRUPTIONS_15)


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

    if dataset == "plantdoc":
        return [pd_name for pd_name, _ in PLANTDOC_CLASS_MAPPING]

    if dataset == "pathmnist":
        return list(PATHMNIST_CLASSES)

    if dataset in ("food101", "resisc45", "stanford_cars"):
        meta = SUPPORTED_DATASETS[dataset]
        cls_cache = DEFAULT_CACHE_DIR / f"{dataset}_classes.json"
        if cls_cache.exists():
            try:
                cached = json.loads(cls_cache.read_text(encoding="utf-8"))
                if len(cached) == meta["num_classes"]:
                    return list(cached)
            except Exception:
                pass
        try:
            from datasets import load_dataset_builder

            builder = load_dataset_builder(meta["hf_repo"])
            names = list(builder.info.features["label"].names)
            if len(names) == meta["num_classes"]:
                cls_cache.parent.mkdir(parents=True, exist_ok=True)
                cls_cache.write_text(json.dumps(names), encoding="utf-8")
                return names
        except Exception:
            pass
        return [f"class_{i}" for i in range(meta["num_classes"])]

    raise ValueError(f"Unsupported dataset: {dataset}")


def _extract_scalar_label(val) -> int:
    if isinstance(val, (list, tuple)):
        return int(val[0])
    if isinstance(val, np.ndarray):
        return int(val.reshape(-1)[0])
    return int(val)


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


def _decode_parquet_image_resized(val, size: tuple[int, int] = (224, 224)) -> np.ndarray:
    if isinstance(val, dict) and "bytes" in val:
        pil_img = Image.open(io.BytesIO(val["bytes"])).convert("RGB")
    elif isinstance(val, (bytes, bytearray)):
        pil_img = Image.open(io.BytesIO(val)).convert("RGB")
    elif isinstance(val, np.ndarray):
        pil_img = Image.fromarray(val.astype(np.uint8)).convert("RGB")
    else:
        raise TypeError(f"Unsupported parquet image column type: {type(val)}")
    if pil_img.size != size:
        pil_img = pil_img.resize(size, Image.BILINEAR)
    return np.asarray(pil_img, dtype=np.uint8)


def _sample_parquet_rows(
    pq_path: Path,
    n_samples: int,
    seed: int,
    size: tuple[int, int] = (224, 224),
    shuffle: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    pf = pq.ParquetFile(pq_path)
    total = pf.metadata.num_rows
    if total <= 0:
        raise RuntimeError(f"Parquet file has no rows: {pq_path}")

    take = min(max(1, int(n_samples)), total)
    rng = np.random.default_rng(int(seed))
    if take >= total:
        target_indices = np.arange(total, dtype=np.int64)
    else:
        step = total / take
        starts = np.floor(np.arange(take) * step).astype(np.int64)
        ends = np.maximum(np.floor((np.arange(take) + 1) * step).astype(np.int64), starts + 1)
        target_indices = np.array(
            [int(rng.integers(int(s), min(int(e), total))) for s, e in zip(starts, ends)],
            dtype=np.int64,
        )

    imgs_list: list[np.ndarray] = []
    labels_list: list[int] = []
    row_start = 0
    for rg_idx in range(pf.metadata.num_row_groups):
        rg_rows = pf.metadata.row_group(rg_idx).num_rows
        row_end = row_start + rg_rows
        mask = (target_indices >= row_start) & (target_indices < row_end)
        if np.any(mask):
            local_idx = (target_indices[mask] - row_start).tolist()
            table = pf.read_row_group(rg_idx, columns=["image", "label"]).take(local_idx)
            for v in table["image"].to_pylist():
                imgs_list.append(_decode_parquet_image_resized(v, size=size))
            labels_list.extend(int(x) for x in table["label"].to_pylist())
        row_start = row_end

    imgs = np.stack(imgs_list, axis=0)
    labels = np.asarray(labels_list, dtype=np.int64)
    if shuffle:
        perm = np.random.default_rng(int(seed)).permutation(len(imgs))
        imgs = imgs[perm]
        labels = labels[perm]
    return imgs, labels


def load_imagenet_c_corruption(
    corruption: str,
    n_samples: int,
    seed: int = 0,
    shuffle: bool = True,
    cache_dir: Path | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Load stratified severity-5 samples across ImageNet-1K classes via HF Hub Parquet."""
    if corruption not in CORRUPTIONS_15:
        raise ValueError(f"Unsupported corruption '{corruption}'.")

    resolved_cache = (cache_dir if cache_dir is not None else DEFAULT_CACHE_DIR) / "imagenet_c"
    resolved_cache.mkdir(parents=True, exist_ok=True)
    take = min(max(1, int(n_samples)), 50000)

    cached_npz = resolved_cache / f"{corruption}_s5_n{take}_seed{seed}.npz"
    if cached_npz.exists():
        with np.load(cached_npz) as z:
            return z["images"].astype(np.uint8), z["labels"].astype(np.int64)

    pq_path = Path(
        hf_hub_download(
            repo_id=HF_IMAGENET_C_DATASET,
            filename=f"data/{corruption}/severity_5/data-00000.parquet",
            repo_type="dataset",
            local_dir=str(resolved_cache),
        )
    )
    imgs, labels = _sample_parquet_rows(pq_path, take, seed=seed, size=(224, 224), shuffle=shuffle)
    np.savez(cached_npz, images=imgs, labels=labels)

    try:
        if shutil.disk_usage(resolved_cache).free < 15 * 1024**3:
            if pq_path.exists() and pq_path.resolve().is_relative_to(resolved_cache.resolve()):
                pq_path.unlink()
    except OSError:
        pass

    return imgs, labels


def _load_hf_app_dataset_corruption(
    dataset: str,
    hf_repo: str,
    split: str,
    corruption: str,
    n_samples: int,
    seed: int = 0,
    shuffle: bool = True,
    cache_dir: Path | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    valid_domains = get_valid_domains(dataset)
    if corruption not in valid_domains:
        raise ValueError(f"Unsupported domain '{corruption}' for dataset '{dataset}'.")

    resolved_cache = (cache_dir if cache_dir is not None else DEFAULT_CACHE_DIR) / dataset
    resolved_cache.mkdir(parents=True, exist_ok=True)
    take_req = max(1, int(n_samples))

    cached_npz = resolved_cache / f"{corruption}_n{take_req}_seed{seed}.npz"
    if cached_npz.exists():
        with np.load(cached_npz) as z:
            return z["images"].astype(np.uint8), z["labels"].astype(np.int64)

    from datasets import load_dataset

    ds = load_dataset(hf_repo, split=split)
    total = len(ds)
    take = min(take_req, total)

    if shuffle:
        indices = np.random.default_rng(int(seed)).permutation(total)[:take].tolist()
    else:
        indices = list(range(take))

    is_natural = corruption == NATURAL_DOMAIN_ID
    corr_rng = np.random.default_rng(int(seed) + 10007)

    imgs_list: list[np.ndarray] = []
    labels_list: list[int] = []
    for idx in indices:
        row = ds[int(idx)]
        img_obj = row["image"]
        if not isinstance(img_obj, Image.Image):
            img_obj = Image.open(io.BytesIO(img_obj["bytes"] if isinstance(img_obj, dict) else img_obj))
        pil_img = img_obj.convert("RGB")
        if pil_img.size != (224, 224):
            pil_img = pil_img.resize((224, 224), Image.BILINEAR)
        arr = np.asarray(pil_img, dtype=np.uint8)
        if not is_natural:
            arr = apply_corruption(arr, corruption, corr_rng)
        imgs_list.append(arr)
        labels_list.append(_extract_scalar_label(row["label"]))

    imgs = np.stack(imgs_list, axis=0)
    labels = np.asarray(labels_list, dtype=np.int64)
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
    if dataset == "food101":
        return _load_hf_app_dataset_corruption(
            "food101", "ethz/food101", "validation", corruption, n_samples, seed=seed, shuffle=shuffle, cache_dir=cache_dir
        )
    if dataset == "resisc45":
        return _load_hf_app_dataset_corruption(
            "resisc45", "timm/resisc45", "test", corruption, n_samples, seed=seed, shuffle=shuffle, cache_dir=cache_dir
        )
    if dataset == "plantdoc":
        return _load_hf_app_dataset_corruption(
            "plantdoc", "Project-AgML/plant_doc_classification", "train", corruption, n_samples, seed=seed, shuffle=shuffle, cache_dir=cache_dir
        )
    if dataset == "pathmnist":
        return _load_hf_app_dataset_corruption(
            "pathmnist", "danjacobellis/pathmnist_224", "test", corruption, n_samples, seed=seed, shuffle=shuffle, cache_dir=cache_dir
        )
    if dataset == "stanford_cars":
        return _load_hf_app_dataset_corruption(
            "stanford_cars", "tanganke/stanford_cars", "test", corruption, n_samples, seed=seed, shuffle=shuffle, cache_dir=cache_dir
        )
    raise ValueError(f"Unsupported dataset: {dataset}")
