"""
Build extended ReplayStream artifacts for demo/:
  1) demo/public/data/tiny_continuous.json  (Tiny-ImageNet-C Continuous, 6 methods x 3 seeds)
  2) demo/public/data/tiny_samples.json + demo/public/data/images_tiny/<cid>/*.webp
  3) demo/public/data/fully_replay.json     (CIFAR-100-C Fully TTA per-corruption online replay)

Usage:
  python -X utf8 demo/scripts/build_extended_replay.py
"""

from __future__ import annotations

import argparse
import io
import json
import os
import tarfile
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq
import skimage as sk
from huggingface_hub import hf_hub_download
from PIL import Image
from scipy.ndimage import map_coordinates, zoom as nd_zoom

from build_demo_data import (
    BATCH_SAMPLE_INDICES,
    CONT_METHODS,
    CORRUPTIONS,
    FULLY_METHODS,
    METHOD_LOG_DIR,
    SEEDS,
    read_json_long,
    sample_stats,
    win_long_path,
)

ONLINE_FULLY_METHODS = [m for m in FULLY_METHODS if m["id"] != "memo"]


def _apply_hendrycks_s5(img_pil: Image.Image, corruption: str, seed: int) -> Image.Image:
    """Apply standard Hendrycks & Dietterich (ICLR 2019) severity-5 corruption to a 64x64 image."""
    rng = np.random.default_rng(seed)
    x = np.asarray(img_pil.convert("RGB"), dtype=np.float32) / 255.0

    if corruption == "gaussian_noise":
        out = np.clip(x + rng.normal(0.0, 0.38, size=x.shape), 0.0, 1.0)
    elif corruption == "shot_noise":
        out = np.clip(rng.poisson(x * 3.0) / 3.0, 0.0, 1.0)
    elif corruption == "impulse_noise":
        out = sk.util.random_noise(x, mode="s&p", amount=0.25, rng=rng)
    elif corruption == "defocus_blur":
        k = np.zeros((11, 11), dtype=np.float32)
        cv2.circle(k, (5, 5), 5, 1.0, -1)
        k /= k.sum()
        out = np.clip(cv2.filter2D(x, -1, k), 0.0, 1.0)
    elif corruption == "glass_blur":
        arr = (cv2.GaussianBlur(x, (5, 5), 1.0) * 255.0).astype(np.uint8)
        h, w, _ = arr.shape
        for _ in range(2):
            for i in range(4, h - 4):
                for j in range(4, w - 4):
                    dx, dy = rng.integers(-3, 4, size=2)
                    arr[i, j], arr[i + dy, j + dx] = arr[i + dy, j + dx].copy(), arr[i, j].copy()
        out = np.clip(cv2.GaussianBlur(arr.astype(np.float32) / 255.0, (5, 5), 1.0), 0.0, 1.0)
    elif corruption == "motion_blur":
        k = np.zeros((15, 15), dtype=np.float32)
        k[7, :] = 1.0 / 15.0
        M = cv2.getRotationMatrix2D((7, 7), float(rng.uniform(-45, 45)), 1.0)
        k = cv2.warpAffine(k, M, (15, 15))
        k /= max(k.sum(), 1e-8)
        out = np.clip(cv2.filter2D(x, -1, k), 0.0, 1.0)
    elif corruption == "zoom_blur":
        acc = np.zeros_like(x)
        h, w, _ = x.shape
        factors = np.arange(1.0, 1.32, 0.04)
        for zf in factors:
            zh, zw = int(round(h * zf)), int(round(w * zf))
            resized = cv2.resize(x, (zw, zh), interpolation=cv2.INTER_LINEAR)
            y0, x0 = (zh - h) // 2, (zw - w) // 2
            acc += resized[y0 : y0 + h, x0 : x0 + w]
        out = np.clip((x + acc) / (len(factors) + 1), 0.0, 1.0)
    elif corruption == "snow":
        snow_layer = rng.normal(0.55, 0.3, size=x.shape[:2]).astype(np.float32)
        snow_layer = cv2.GaussianBlur(np.where(snow_layer > 0.78, snow_layer, 0.0), (5, 5), 1.5)
        out = np.clip(0.8 * x + 0.2 * x.mean(axis=2, keepdims=True) + snow_layer[..., None], 0.0, 1.0)
    elif corruption == "frost":
        frost = rng.uniform(0.35, 0.85, size=x.shape[:2]).astype(np.float32)
        frost = cv2.GaussianBlur(frost, (7, 7), 2.0)
        out = np.clip(0.62 * x + 0.52 * frost[..., None], 0.0, 1.0)
    elif corruption == "fog":
        fog = cv2.GaussianBlur(rng.uniform(0.2, 1.0, size=x.shape[:2]).astype(np.float32), (21, 21), 8.0)
        fog = (fog - fog.min()) / max(fog.max() - fog.min(), 1e-6)
        out = np.clip(0.45 * x + 0.55 * fog[..., None], 0.0, 1.0)
    elif corruption == "brightness":
        hsv = cv2.cvtColor((x * 255.0).astype(np.uint8), cv2.COLOR_RGB2HSV).astype(np.float32)
        hsv[..., 2] = np.clip(hsv[..., 2] + 90.0, 0, 255)
        out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB).astype(np.float32) / 255.0
    elif corruption == "contrast":
        means = np.mean(x, axis=(0, 1), keepdims=True)
        out = np.clip((x - means) * 0.2 + means, 0.0, 1.0)
    elif corruption == "elastic_transform":
        h, w, c = x.shape
        dx = cv2.GaussianBlur(rng.uniform(-1, 1, size=(h, w)).astype(np.float32), (17, 17), 5.0) * 18.0
        dy = cv2.GaussianBlur(rng.uniform(-1, 1, size=(h, w)).astype(np.float32), (17, 17), 5.0) * 18.0
        yy, xx, zz = np.meshgrid(np.arange(h), np.arange(w), np.arange(c), indexing="ij")
        coords = [yy + dy[..., None], xx + dx[..., None], zz]
        out = np.clip(map_coordinates(x, coords, order=1, mode="reflect"), 0.0, 1.0)
    elif corruption == "pixelate":
        small = img_pil.convert("RGB").resize((16, 16), Image.BILINEAR)
        return small.resize((64, 64), Image.NEAREST)
    elif corruption == "jpeg_compression":
        buf = io.BytesIO()
        img_pil.convert("RGB").save(buf, format="JPEG", quality=8)
        buf.seek(0)
        return Image.open(buf).convert("RGB").resize((64, 64), Image.BILINEAR)
    else:
        out = x

    return Image.fromarray(np.clip(out * 255.0, 0.0, 255.0).round().astype(np.uint8), mode="RGB")


def find_tiny_continuous_logs(root: Path) -> dict:
    tiny_root = root / "log" / "continuous" / "tiny-imagenet"
    data = {m["id"]: {s: {} for s in SEEDS} for m in CONT_METHODS}

    for s in SEEDS:
        paths = {
            "bitta_proposal": tiny_root / "BiTTA" / "tgt_cont" / f"bitta_proposal_tiny_imagenet_c_continuous_s{s}",
            "bitta_baseline": tiny_root / "BiTTA" / "tgt_cont" / f"bitta_baseline_tiny_imagenet_c_continuous_s{s}",
            "sar": tiny_root / f"tiny-imagenet_sar_continuous_s{s}" / "log" / "tiny-imagenet" / "SAR" / "tgt_cont" / f"sar_tiny_imagenet_c_continuous_s{s}",
            "eata": tiny_root / f"tiny-imagenet_eata_continuous_s{s}" / "log" / "tiny-imagenet" / "EATA" / "tgt_cont" / f"eata_tiny_imagenet_c_continuous_s{s}",
            "tent": tiny_root / f"tiny-imagenet_tent_continuous_s{s}" / "log" / "tiny-imagenet" / "TENT" / "tgt_cont" / f"tent_tiny_imagenet_c_continuous_s{s}",
            "simatta": tiny_root / f"simatta_tiny_imagenet_continuous_seed{s}" / "log" / "tiny-imagenet" / "SimATTA" / "tgt_cont" / f"simatta_tiny_imagenet_c_continuous_s{s}",
        }
        for mid, base in paths.items():
            for c in CORRUPTIONS:
                cid = c["id"]
                p = base / f"{cid}-5" / "online_eval.json"
                if not os.path.exists(win_long_path(p)):
                    raise FileNotFoundError(f"Missing Tiny-ImageNet-C log: {p}")
                data[mid][s][cid] = read_json_long(p)
    return data


def build_tiny_continuous_json(cont_data: dict, out_dir: Path) -> None:
    expected_means = {
        "bitta_proposal": 42.11,
        "bitta_baseline": 40.88,
        "sar": 40.13,
        "eata": 39.27,
        "simatta": 38.65,
        "tent": 10.01,
    }

    method_meta = []
    for m in CONT_METHODS:
        mid = m["id"]
        seed_means = [
            float(np.mean([float(cont_data[mid][s][c["id"]]["accuracy"][-1]) for c in CORRUPTIONS]))
            for s in SEEDS
        ]
        mean, std = sample_stats(seed_means)
        diff = abs(mean - expected_means[mid])
        assert diff <= 0.05, f"Tiny continuous {mid} mean {mean} differs from thesis {expected_means[mid]}"
        print(f"[verify tiny cont]  {mid:15s}: {mean:.2f} ± {std:.2f} (thesis {expected_means[mid]:.2f})")
        method_meta.append({**m, "mean": mean, "std": std})

    per_corruption = {}
    for c in CORRUPTIONS:
        cid = c["id"]
        per_corruption[cid] = {}
        for m in CONT_METHODS:
            mid = m["id"]
            s_vals = [round(float(cont_data[mid][s][cid]["accuracy"][-1]), 2) for s in SEEDS]
            mean, std = sample_stats(s_vals)
            per_corruption[cid][mid] = {"seeds": s_vals, "mean": mean, "std": std}

    timelines = {"avg": [], "seed0": [], "seed1": [], "seed2": []}
    for stream_mode in timelines:
        frame_idx = 0
        for c_idx, c in enumerate(CORRUPTIONS):
            cid = c["id"]
            for b_idx in BATCH_SAMPLE_INDICES:
                frame = {
                    "frame": frame_idx,
                    "corruptionIdx": c_idx,
                    "corruptionId": cid,
                    "corruptionName": c["name"],
                    "corruptionShort": c["shortName"],
                    "category": c["category"],
                    "batchIdx": b_idx,
                    "samplesProcessed": c_idx * 9984 + (b_idx + 1) * 64,
                    "acc": {},
                    "cumAcc": {},
                }
                for m in CONT_METHODS:
                    mid = m["id"]
                    if stream_mode == "avg":
                        cur_vals = [float(cont_data[mid][s][cid]["accuracy"][b_idx]) for s in SEEDS]
                        cur_val = float(np.mean(cur_vals))
                        prev_fin = [
                            float(np.mean([cont_data[mid][s][CORRUPTIONS[k]["id"]]["accuracy"][-1] for s in SEEDS]))
                            for k in range(c_idx)
                        ]
                    else:
                        s = int(stream_mode.replace("seed", ""))
                        cur_val = float(cont_data[mid][s][cid]["accuracy"][b_idx])
                        prev_fin = [float(cont_data[mid][s][CORRUPTIONS[k]["id"]]["accuracy"][-1]) for k in range(c_idx)]
                    cum_val = float(np.mean(prev_fin + [cur_val]))
                    frame["acc"][mid] = round(cur_val, 2)
                    frame["cumAcc"][mid] = round(cum_val, 2)
                timelines[stream_mode].append(frame)
                frame_idx += 1

    payload = {
        "dataset": "Tiny-ImageNet-C",
        "numClasses": 200,
        "severity": 5,
        "setting": "Continuous Shift",
        "batchesPerCorruption": 156,
        "samplesPerCorruption": 9984,
        "corruptions": CORRUPTIONS,
        "methods": method_meta,
        "perCorruption": per_corruption,
        "timelines": timelines,
    }
    out_path = out_dir / "tiny_continuous.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, separators=(",", ":"))
    print(f"[write] {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")


def build_tiny_samples(root: Path, cont_data: dict, tar_path: Path | None, out_dir: Path) -> None:
    tiny_cls_path = root / "demo" / "backend" / "tiny_classes.json"
    cls_meta = json.loads(tiny_cls_path.read_text(encoding="utf-8"))
    wnid_to_idx = {w: i for i, w in enumerate(cls_meta["wnids"])}
    classes = cls_meta["classes"]
    assert len(classes) == 200

    # Exact seed=0 shuffle permutation on 10,000 items matching src/learner/dnn.py:312-318
    np.random.seed(0)
    pool = list(range(10000))
    perm = np.asarray([pool.pop(np.random.randint(len(pool))) for _ in range(10000)], dtype=np.int64)

    img_root = out_dir / "images_tiny"
    img_root.mkdir(parents=True, exist_ok=True)

    use_tar = tar_path is not None and tar_path.exists()
    grouped_members: dict[str, list[tuple[str, str, tarfile.TarInfo]]] = {c["id"]: [] for c in CORRUPTIONS}
    tf = None
    valid_df = None

    if use_tar:
        print(f"[tar] Scanning {tar_path} for severity-5 members...")
        tf = tarfile.open(tar_path, "r")
        for member in tf:
            if not member.isfile() or not member.name.lower().endswith((".jpeg", ".jpg", ".png")):
                continue
            parts = member.name.replace("\\", "/").split("/")
            if len(parts) < 5:
                continue
            corr, sev, wnid, fname = parts[-4], parts[-3], parts[-2], parts[-1]
            if sev == "5" and corr in grouped_members and wnid in wnid_to_idx:
                grouped_members[corr].append((wnid, fname, member))
    else:
        print("[tiny samples] Using zh-plus/tiny-imagenet valid parquet + Hendrycks s5 transforms...")
        pq_path = hf_hub_download(
            "zh-plus/tiny-imagenet",
            "data/valid-00000-of-00001-70d52db3c749a935.parquet",
            repo_type="dataset",
        )
        valid_df = pq.read_table(pq_path).to_pandas()
        assert len(valid_df) == 10000

    try:
        by_corruption = {}
        for c_idx, c in enumerate(CORRUPTIONS):
            cid = c["id"]
            if use_tar:
                entries = sorted(grouped_members[cid], key=lambda x: (x[0], x[1]))
                assert len(entries) == 10000
                labels = np.asarray([wnid_to_idx[x[0]] for x in entries], dtype=np.int64)
            else:
                labels = valid_df["label"].to_numpy(dtype=np.int64)

            log_gt = np.asarray(cont_data["bitta_proposal"][0][cid]["gt"], dtype=np.int64)
            assert len(log_gt) == 9984
            match_rate = float(np.mean(labels[perm[:9984]] == log_gt))
            if match_rate != 1.0:
                raise AssertionError(f"Tiny-ImageNet-C {cid} label mismatch: match_rate={match_rate:.4f}")

            preds_map = {
                mid: np.asarray(cont_data[mid][0][cid]["pred"], dtype=np.int64)
                for mid in [m["id"] for m in CONT_METHODS]
            }

            win_pos = np.where((preds_map["bitta_proposal"] == log_gt) & (preds_map["bitta_baseline"] != log_gt))[0]
            sel_wins = win_pos[np.linspace(0, len(win_pos) - 1, min(12, len(win_pos)), dtype=int)].tolist() if len(win_pos) > 0 else []

            collapse_pos = np.where((preds_map["bitta_proposal"] == log_gt) & ((preds_map["tent"] != log_gt) | (preds_map["eata"] != log_gt)))[0]
            sel_col = collapse_pos[np.linspace(0, len(collapse_pos) - 1, min(6, len(collapse_pos)), dtype=int)].tolist() if len(collapse_pos) > 0 else []

            stream_pos = np.linspace(16, 9950, 12, dtype=int).tolist()

            ordered = []
            seen = set()
            for pos in sel_wins + sel_col + stream_pos:
                pos = int(pos)
                if pos not in seen:
                    seen.add(pos)
                    ordered.append(pos)
                if len(ordered) >= 24:
                    break

            c_dir = img_root / cid
            c_dir.mkdir(parents=True, exist_ok=True)
            items = []
            for pos in ordered:
                raw_idx = int(perm[pos])
                if use_tar:
                    _, _, member = entries[raw_idx]
                    fobj = tf.extractfile(member)
                    pil_img = Image.open(io.BytesIO(fobj.read())).convert("RGB").resize((64, 64), Image.BILINEAR)
                else:
                    clean_bytes = valid_df["image"].iloc[raw_idx]["bytes"]
                    clean_pil = Image.open(io.BytesIO(clean_bytes)).convert("RGB").resize((64, 64), Image.BILINEAR)
                    pil_img = _apply_hendrycks_s5(clean_pil, cid, seed=c_idx * 10000 + pos)

                rel_path = f"data/images_tiny/{cid}/{pos}.webp"
                pil_img.save(out_dir.parent / rel_path, format="WEBP", quality=80)
                items.append(
                    {
                        "id": f"tiny_{cid}_{pos}",
                        "streamPos": pos,
                        "batchIdx": pos // 64,
                        "gt": int(log_gt[pos]),
                        "img": rel_path,
                        "preds": {mid: int(preds_map[mid][pos]) for mid in preds_map},
                    }
                )
            by_corruption[cid] = items
            print(f"[tiny samples] {cid:18s}: verified 100% gt match, exported {len(items)} WebP (wins={len(sel_wins)})")
    finally:
        if tf is not None:
            tf.close()

    samples_path = out_dir / "tiny_samples.json"
    with open(samples_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "dataset": "Tiny-ImageNet-C",
                "seed": 0,
                "setting": "Continuous Shift",
                "classes": classes,
                "byCorruption": by_corruption,
            },
            f,
            separators=(",", ":"),
        )
    print(f"[write] {samples_path} ({samples_path.stat().st_size / 1024:.1f} KB)")


def build_fully_replay_json(root: Path, out_dir: Path) -> None:
    fully_root = root / "log" / "fully" / "cifar-100c"
    samples_json = json.loads((out_dir / "samples.json").read_text(encoding="utf-8"))

    logs = {m["id"]: {s: {} for s in SEEDS} for m in ONLINE_FULLY_METHODS}
    for s in SEEDS:
        seed_base = fully_root / f"cifar100c_fully_seed{s}" / "log" / "cifar100"
        for mid in ("bitta_proposal", "bitta_baseline", "tent", "sar", "eata"):
            mdir, mprefix = METHOD_LOG_DIR[mid]
            for c in CORRUPTIONS:
                cid = c["id"]
                p = seed_base / mdir / f"tgt_{cid}-5" / f"{mprefix}_cifar100_c_fully_s{s}" / "online_eval.json"
                if not os.path.exists(win_long_path(p)):
                    raise FileNotFoundError(f"Missing fully log: {p}")
                logs[mid][s][cid] = read_json_long(p)

        sim_root = fully_root / f"simatta_cifar100_fully_seed{s}"
        for dp, _, fn in os.walk(win_long_path(sim_root)):
            if "online_eval.json" in fn and f"_s{s}" in dp:
                for c in CORRUPTIONS:
                    cid = c["id"]
                    if f"tgt_{cid}-5" in dp:
                        logs["simatta"][s][cid] = read_json_long(Path(dp) / "online_eval.json")

        assert len(logs["simatta"][s]) == 15, f"Missing SimATTA fully seed {s} logs"

    timelines_by_corr = {}
    samples_by_corr = {}

    for c in CORRUPTIONS:
        cid = c["id"]
        timelines = {"avg": [], "seed0": [], "seed1": [], "seed2": []}
        for stream_mode in timelines:
            for f_idx, b_idx in enumerate(BATCH_SAMPLE_INDICES):
                row = {
                    "frame": f_idx,
                    "batchIdx": b_idx,
                    "samplesProcessed": (b_idx + 1) * 64,
                    "acc": {},
                    "batchAcc": {},
                }
                for m in ONLINE_FULLY_METHODS:
                    mid = m["id"]
                    if stream_mode == "avg":
                        cum_v = float(np.mean([float(logs[mid][s][cid]["accuracy"][b_idx]) for s in SEEDS]))
                        cur_v = float(np.mean([float(logs[mid][s][cid]["current_accuracy"][b_idx]) for s in SEEDS]))
                    else:
                        s = int(stream_mode.replace("seed", ""))
                        cum_v = float(logs[mid][s][cid]["accuracy"][b_idx])
                        cur_v = float(logs[mid][s][cid]["current_accuracy"][b_idx])
                    row["acc"][mid] = round(cum_v, 2)
                    row["batchAcc"][mid] = round(cur_v, 2)
                timelines[stream_mode].append(row)
        timelines_by_corr[cid] = timelines

        base_items = samples_json["byCorruption"][cid]
        for m in ONLINE_FULLY_METHODS:
            mid = m["id"]
            gt_arr = logs[mid][0][cid]["gt"]
            for it in base_items:
                if int(gt_arr[it["streamPos"]]) != int(it["gt"]):
                    raise AssertionError(f"Fully replay gt mismatch on {cid} {mid} pos={it['streamPos']}")

        aligned_items = []
        for it in base_items:
            pos = it["streamPos"]
            aligned_items.append(
                {
                    "id": f"fully_{cid}_{pos}",
                    "streamPos": pos,
                    "batchIdx": it["batchIdx"],
                    "gt": it["gt"],
                    "img": it["img"],
                    "preds": {
                        m["id"]: int(logs[m["id"]][0][cid]["pred"][pos])
                        for m in ONLINE_FULLY_METHODS
                    },
                }
            )
        samples_by_corr[cid] = aligned_items

    out_path = out_dir / "fully_replay.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "dataset": "CIFAR-100-C",
                "setting": "Fully TTA (Online Per-Corruption Replay)",
                "batchesPerCorruption": 156,
                "methods": ONLINE_FULLY_METHODS,
                "classes": samples_json["classes"],
                "timelinesByCorruption": timelines_by_corr,
                "samplesByCorruption": samples_by_corr,
            },
            f,
            separators=(",", ":"),
        )
    print(f"[write] {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tiny-tar", type=str, default="")
    args = parser.parse_args()

    root = Path(os.getcwd())
    out_dir = root / "demo" / "public" / "data"
    out_dir.mkdir(parents=True, exist_ok=True)

    tiny_cont_data = find_tiny_continuous_logs(root)
    build_tiny_continuous_json(tiny_cont_data, out_dir)
    build_fully_replay_json(root, out_dir)
    tar_p = root / args.tiny_tar if args.tiny_tar else None
    build_tiny_samples(root, tiny_cont_data, tar_p, out_dir)


if __name__ == "__main__":
    main()
