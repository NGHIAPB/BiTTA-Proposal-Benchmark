"""Fast source-model fine-tuning for the 5 Real-World Application Live GPU datasets.

Trains ResNetDropout18 (ImageNet-1K initialized) on:
  - food101       (ethz/food101, 101 classes)
  - resisc45      (timm/resisc45, 45 classes)
  - plantvillage  (BrandonFors/Plant-Diseases-PlantVillage-Dataset, 28-class subset aligned 1-to-1 with PlantDoc)
  - pathmnist     (danjacobellis/pathmnist_224, 9 classes, medical histology)
  - stanford_cars (tanganke/stanford_cars, 196 classes)

Checkpoints are saved as raw state_dicts (strict=True compatible with src/learner/dnn.py) to:
  <output_dir>/<dataset>/cp_last_<seed>.pth.tar
"""

from __future__ import annotations

import argparse
import io
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from datasets import load_dataset
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import ResNet18_Weights, resnet18

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
DEMO_BACKEND_DIR = REPO_ROOT / "demo" / "backend"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from demo.backend.dataset_loader import PLANTDOC_CLASS_MAPPING, _extract_scalar_label
from models.ResNet import ResNetDropout18

_IMAGENET_MEAN = [0.485, 0.456, 0.406]
_IMAGENET_STD = [0.229, 0.224, 0.225]

DATASET_SPECS = {
    "food101": {
        "hf_repo": "ethz/food101",
        "train_split": "train",
        "eval_split": "validation",
        "num_classes": 101,
        "default_epochs": 5,
        "allow_hflip": True,
    },
    "resisc45": {
        "hf_repo": "timm/resisc45",
        "train_split": "train",
        "eval_split": "test",
        "num_classes": 45,
        "default_epochs": 8,
        "allow_hflip": True,
    },
    "plantvillage": {
        "hf_repo": "BrandonFors/Plant-Diseases-PlantVillage-Dataset",
        "train_split": "train",
        "eval_split": "test",
        "num_classes": len(PLANTDOC_CLASS_MAPPING),
        "default_epochs": 5,
        "allow_hflip": True,
    },
    "pathmnist": {
        "hf_repo": "danjacobellis/pathmnist_224",
        "train_split": "train",
        "eval_split": "test",
        "num_classes": 9,
        "default_epochs": 4,
        "allow_hflip": True,
    },
    "stanford_cars": {
        "hf_repo": "tanganke/stanford_cars",
        "train_split": "train",
        "eval_split": "test",
        "num_classes": 196,
        "default_epochs": 15,
        "allow_hflip": True,
    },
}


class _HFTorchDataset(Dataset):
    def __init__(self, hf_ds, transform, indices: list[int] | None = None, label_remap: dict[int, int] | None = None):
        self.hf_ds = hf_ds
        self.transform = transform
        self.indices = indices
        self.label_remap = label_remap

    def __len__(self) -> int:
        return len(self.indices) if self.indices is not None else len(self.hf_ds)

    def __getitem__(self, idx: int):
        real_idx = self.indices[idx] if self.indices is not None else idx
        row = self.hf_ds[int(real_idx)]
        img = row["image"]
        if not isinstance(img, Image.Image):
            img = Image.open(io.BytesIO(img["bytes"] if isinstance(img, dict) else img))
        img = img.convert("RGB")
        lbl = _extract_scalar_label(row["label"])
        if self.label_remap is not None:
            lbl = self.label_remap[lbl]
        return self.transform(img), lbl


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _build_plantvillage_subset(hf_ds, seed: int, max_samples: int = 0) -> tuple[list[int], dict[int, int]]:
    orig_names = list(hf_ds.features["label"].names)
    pv_name_to_orig_id = {name: i for i, name in enumerate(orig_names)}

    label_remap: dict[int, int] = {}
    for target_id, (_, pv_name) in enumerate(PLANTDOC_CLASS_MAPPING):
        if pv_name not in pv_name_to_orig_id:
            raise KeyError(f"Expected PlantVillage class '{pv_name}' not found in {orig_names}")
        label_remap[pv_name_to_orig_id[pv_name]] = target_id

    raw_labels = hf_ds["label"]
    filtered_indices = [i for i, y in enumerate(raw_labels) if int(y) in label_remap]
    if max_samples > 0 and len(filtered_indices) > max_samples:
        perm = np.random.default_rng(seed).permutation(len(filtered_indices))[:max_samples]
        filtered_indices = [filtered_indices[int(j)] for j in perm]
    return filtered_indices, label_remap


@torch.no_grad()
def _evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    correct = 0
    total = 0
    for imgs, labels in loader:
        imgs = imgs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        logits = model(imgs, dropout=0.0)
        preds = logits.argmax(dim=1)
        correct += int((preds == labels).sum().item())
        total += len(labels)
    return (correct / total) * 100.0 if total else 0.0


def train_single_dataset(
    name: str,
    output_dir: Path,
    seed: int = 0,
    epochs: int | None = None,
    batch_size: int = 256,
    lr: float = 6e-4,
    max_train_samples: int = 0,
    num_workers: int = 8,
    overwrite: bool = False,
) -> Path:
    spec = DATASET_SPECS[name]
    out_path = output_dir / name / f"cp_last_{seed}.pth.tar"
    if out_path.exists() and not overwrite:
        print(f"[SKIP] {name}: checkpoint already exists at {out_path} (pass --overwrite to retrain)")
        return out_path

    n_epochs = epochs if epochs is not None and epochs > 0 else spec["default_epochs"]
    num_classes = spec["num_classes"]

    _set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n{'=' * 68}")
    print(f"[{name}] repo={spec['hf_repo']} | classes={num_classes} | epochs={n_epochs} | device={device}")

    train_tfms = [transforms.RandomResizedCrop(224, scale=(0.75, 1.0))]
    if spec["allow_hflip"]:
        train_tfms.append(transforms.RandomHorizontalFlip())
    train_tfms.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize(_IMAGENET_MEAN, _IMAGENET_STD),
        ]
    )
    train_transform = transforms.Compose(train_tfms)
    eval_transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(_IMAGENET_MEAN, _IMAGENET_STD),
        ]
    )

    hf_train = load_dataset(spec["hf_repo"], split=spec["train_split"])
    hf_eval = load_dataset(spec["hf_repo"], split=spec["eval_split"])

    if name == "plantvillage":
        train_indices, label_remap = _build_plantvillage_subset(hf_train, seed=seed, max_samples=max_train_samples)
        eval_indices, _ = _build_plantvillage_subset(hf_eval, seed=seed, max_samples=0)
    else:
        label_remap = None
        if max_train_samples > 0 and len(hf_train) > max_train_samples:
            perm = np.random.default_rng(seed).permutation(len(hf_train))[:max_train_samples]
            train_indices = [int(i) for i in perm]
        else:
            train_indices = None
        eval_indices = None

    train_ds = _HFTorchDataset(hf_train, train_transform, indices=train_indices, label_remap=label_remap)
    eval_ds = _HFTorchDataset(hf_eval, eval_transform, indices=eval_indices, label_remap=label_remap)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=(len(train_ds) > batch_size),
    )
    eval_loader = DataLoader(
        eval_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    pretrained = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    model = ResNetDropout18()
    model.load_state_dict(pretrained.state_dict())
    del pretrained
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    model.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, n_epochs * len(train_loader)))
    criterion = nn.CrossEntropyLoss()
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    t0 = time.perf_counter()
    for ep in range(1, n_epochs + 1):
        model.train()
        running_loss = 0.0
        seen = 0
        for imgs, labels in train_loader:
            imgs = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(imgs, dropout=0.0)
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            running_loss += float(loss.item()) * len(labels)
            seen += len(labels)
        val_acc = _evaluate(model, eval_loader, device)
        print(
            f"  Epoch {ep}/{n_epochs} | train_loss={running_loss / max(1, seen):.4f} "
            f"| clean_eval_acc={val_acc:.2f}% | elapsed={time.perf_counter() - t0:.1f}s"
        )

    out_path = output_dir / name / f"cp_last_{seed}.pth.tar"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cpu_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save(cpu_state, out_path)
    print(f"Saved source checkpoint -> {out_path}")
    return out_path


def main():
    parser = argparse.ArgumentParser(description="Fine-tune ResNet18 source weights for Live application datasets.")
    parser.add_argument(
        "--dataset",
        type=str,
        default="all",
        choices=["food101", "resisc45", "plantvillage", "pathmnist", "stanford_cars", "all"],
    )
    parser.add_argument("--epochs", type=int, default=0, help="Override epochs (>0); 0 uses per-dataset default.")
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max_train_samples", type=int, default=0)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--overwrite", action="store_true", help="Retrain even if cp_last_<seed>.pth.tar already exists.")
    parser.add_argument("--output_dir", type=Path, default=REPO_ROOT / "pretrained_weights")
    args = parser.parse_args()

    targets = list(DATASET_SPECS.keys()) if args.dataset == "all" else [args.dataset]
    for ds_name in targets:
        train_single_dataset(
            name=ds_name,
            output_dir=args.output_dir,
            seed=args.seed,
            epochs=args.epochs if args.epochs > 0 else None,
            batch_size=args.batch_size,
            lr=args.lr,
            max_train_samples=args.max_train_samples,
            num_workers=args.num_workers,
            overwrite=args.overwrite,
        )


if __name__ == "__main__":
    main()
