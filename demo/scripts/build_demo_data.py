"""
Build verified replay datasets and authentic CIFAR-100-C image packs for demo/.

Usage:
  1) Download 15 severity-5 parquet files (requires network):
     python -X utf8 demo/scripts/build_demo_data.py --download-only
  2) Verify logs, match image indices, export JSON + WebP into demo/public/data/:
     python -X utf8 demo/scripts/build_demo_data.py --pack-only
"""

import argparse
import concurrent.futures as cf
import glob
import io
import json
import math
import os
import pickle
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

CORRUPTIONS = [
    {"id": "gaussian_noise", "name": "Gaussian Noise", "shortName": "Gauss", "category": "Noise"},
    {"id": "shot_noise", "name": "Shot Noise", "shortName": "Shot", "category": "Noise"},
    {"id": "impulse_noise", "name": "Impulse Noise", "shortName": "Impulse", "category": "Noise"},
    {"id": "defocus_blur", "name": "Defocus Blur", "shortName": "Defocus", "category": "Blur"},
    {"id": "glass_blur", "name": "Glass Blur", "shortName": "Glass", "category": "Blur"},
    {"id": "motion_blur", "name": "Motion Blur", "shortName": "Motion", "category": "Blur"},
    {"id": "zoom_blur", "name": "Zoom Blur", "shortName": "Zoom", "category": "Blur"},
    {"id": "snow", "name": "Snow", "shortName": "Snow", "category": "Weather"},
    {"id": "frost", "name": "Frost", "shortName": "Frost", "category": "Weather"},
    {"id": "fog", "name": "Fog", "shortName": "Fog", "category": "Weather"},
    {"id": "brightness", "name": "Brightness", "shortName": "Bright", "category": "Weather"},
    {"id": "contrast", "name": "Contrast", "shortName": "Contrast", "category": "Digital"},
    {"id": "elastic_transform", "name": "Elastic Transform", "shortName": "Elastic", "category": "Digital"},
    {"id": "pixelate", "name": "Pixelate", "shortName": "Pixelate", "category": "Digital"},
    {"id": "jpeg_compression", "name": "JPEG Compression", "shortName": "JPEG", "category": "Digital"},
]

CONT_METHODS = [
    {"id": "bitta_proposal", "name": "BiTTA-Proposal", "color": "#22C55E", "role": "Proposed"},
    {"id": "bitta_baseline", "name": "Original BiTTA", "color": "#38BDF8", "role": "Baseline"},
    {"id": "sar", "name": "SAR*", "color": "#A78BFA", "role": "Baseline"},
    {"id": "simatta", "name": "SimATTA", "color": "#F59E0B", "role": "Baseline"},
    {"id": "tent", "name": "TENT*", "color": "#F472B6", "role": "Baseline"},
    {"id": "eata", "name": "EATA*", "color": "#EF4444", "role": "Baseline"},
]

FULLY_METHODS = [
    {"id": "bitta_proposal", "name": "BiTTA-Proposal", "color": "#22C55E", "role": "Proposed"},
    {"id": "bitta_baseline", "name": "Original BiTTA", "color": "#38BDF8", "role": "Baseline"},
    {"id": "tent", "name": "TENT*", "color": "#F472B6", "role": "Baseline"},
    {"id": "sar", "name": "SAR*", "color": "#A78BFA", "role": "Baseline"},
    {"id": "simatta", "name": "SimATTA", "color": "#F59E0B", "role": "Baseline"},
    {"id": "memo", "name": "MEMO", "color": "#2DD4BF", "role": "Episodic"},
    {"id": "eata", "name": "EATA*", "color": "#EF4444", "role": "Baseline"},
]

METHOD_LOG_DIR = {
    "bitta_proposal": ("BiTTA", "bitta_proposal"),
    "bitta_baseline": ("BiTTA", "bitta_baseline"),
    "sar": ("SAR", "sar"),
    "tent": ("TENT", "tent"),
    "eata": ("EATA", "eata"),
    "simatta": ("SimATTA", "simatta"),
}

SEEDS = [0, 1, 2]
BATCH_SAMPLE_INDICES = [0, 10, 20, 31, 41, 52, 62, 72, 83, 93, 104, 114, 124, 135, 145, 155]
assert len(BATCH_SAMPLE_INDICES) == 16 and BATCH_SAMPLE_INDICES[0] == 0 and BATCH_SAMPLE_INDICES[-1] == 155


def win_long_path(path: Path) -> str:
    abs_p = os.path.abspath(str(path))
    if os.name == "nt" and not abs_p.startswith("\\\\?\\"):
        return "\\\\?\\" + abs_p
    return abs_p


def read_json_long(path: Path) -> dict:
    with open(win_long_path(path), "r", encoding="utf-8") as f:
        return json.load(f)


def sample_stats(values: list[float]) -> tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    return round(mean, 2), round(std, 2)


def download_parquet_files(tmp_dir: Path) -> None:
    tmp_dir.mkdir(parents=True, exist_ok=True)

    def _dl(c_id: str) -> None:
        out_path = tmp_dir / f"{c_id}_severity_5.parquet"
        if out_path.exists() and out_path.stat().st_size > 1_000_000:
            print(f"[skip] {out_path.name} already exists ({out_path.stat().st_size} bytes)")
            return
        url = (
            f"https://huggingface.co/datasets/WNJXYK/TTA-CIFAR-100-C/resolve/main/"
            f"data/{c_id}/severity_5/data-00000.parquet"
        )
        print(f"[download] {c_id} -> {out_path.name}")
        subprocess.run(
            ["curl.exe", "-L", "--fail", "--retry", "3", "-sS", "-o", str(out_path), url],
            check=True,
        )

    with cf.ThreadPoolExecutor(max_workers=4) as ex:
        list(ex.map(_dl, [c["id"] for c in CORRUPTIONS]))
    print("All 15 CIFAR-100-C severity-5 parquet files downloaded.")


def find_continuous_logs(root: Path) -> dict:
    cont_root = root / "log" / "continuous" / "cifar-100c"
    seed_dirs = {}
    for s in SEEDS:
        matches = sorted(cont_root.glob(f"TTA-Proposal-Benchmark_cifar100_c_continuous_seed{s}_*"))
        if len(matches) != 1:
            raise RuntimeError(f"Expected 1 continuous folder for seed {s}, got {matches}")
        seed_dirs[s] = matches[0]
    simatta_root = cont_root / "simatta_cifar100c_continuous"

    data = {m["id"]: {s: {} for s in SEEDS} for m in CONT_METHODS}
    for s in SEEDS:
        for m in CONT_METHODS:
            mid = m["id"]
            mdir, mprefix = METHOD_LOG_DIR[mid]
            base = (
                (simatta_root if mid == "simatta" else seed_dirs[s])
                / "log"
                / "cifar100"
                / mdir
                / "tgt_cont"
                / f"{mprefix}_cifar100_c_continuous_s{s}"
            )
            for c in CORRUPTIONS:
                cid = c["id"]
                p = base / f"{cid}-5" / "online_eval.json"
                if not os.path.exists(win_long_path(p)):
                    raise FileNotFoundError(f"Missing continuous log: {p}")
                data[mid][s][cid] = read_json_long(p)
    return data


def find_fully_logs(root: Path) -> dict:
    fully_root = root / "log" / "fully" / "cifar-100c"
    data = {m["id"]: {s: {} for s in SEEDS} for m in FULLY_METHODS}

    for s in SEEDS:
        # 5 standard methods in cifar100c_fully_seed{s}
        seed_base = fully_root / f"cifar100c_fully_seed{s}" / "log" / "cifar100"
        for mid in ["bitta_proposal", "bitta_baseline", "tent", "sar", "eata"]:
            mdir, mprefix = METHOD_LOG_DIR[mid]
            for c in CORRUPTIONS:
                cid = c["id"]
                p = (
                    seed_base
                    / mdir
                    / f"tgt_{cid}-5"
                    / f"{mprefix}_cifar100_c_fully_s{s}"
                    / "online_eval.json"
                )
                if not os.path.exists(win_long_path(p)):
                    raise FileNotFoundError(f"Missing fully log: {p}")
                d = read_json_long(p)
                data[mid][s][cid] = float(d["accuracy"][-1])

        # SimATTA in simatta_cifar100_fully_seed{s}
        sim_root = fully_root / f"simatta_cifar100_fully_seed{s}"
        sim_found = {}
        for dp, _, fn in os.walk(win_long_path(sim_root)):
            if "online_eval.json" in fn and f"_s{s}" in dp:
                for c in CORRUPTIONS:
                    cid = c["id"]
                    if f"tgt_{cid}-5" in dp:
                        d = read_json_long(Path(dp) / "online_eval.json")
                        sim_found[cid] = float(d["accuracy"][-1])
        if len(sim_found) != 15:
            raise RuntimeError(f"SimATTA fully seed {s} expected 15 corruptions, got {len(sim_found)}")
        data["simatta"][s] = sim_found

        # MEMO text logs
        memo_dir = fully_root / f"memo_cifar100_fully_seed{s}" / "log" / f"memo_memo_cifar100_s{s}"
        for c in CORRUPTIONS:
            cid = c["id"]
            p = memo_dir / f"cifar100_{cid}_L5_s{s}.txt"
            with open(win_long_path(p), "r", encoding="utf-8") as f:
                text = f.read()
            m_obj = re.search(r"average:\s*([0-9]*\.?[0-9]+)", text)
            if not m_obj:
                raise RuntimeError(f"Could not parse MEMO accuracy in {p}")
            data["memo"][s][cid] = float(m_obj.group(1)) * 100.0

    return data


def build_continuous_json(cont_data: dict, out_dir: Path) -> None:
    expected_means = {
        "bitta_proposal": 64.16,
        "bitta_baseline": 62.71,
        "sar": 60.76,
        "simatta": 54.44,
        "tent": 44.82,
        "eata": 2.88,
    }

    per_corruption = {}
    method_meta = []
    for m in CONT_METHODS:
        mid = m["id"]
        seed_means = []
        for s in SEEDS:
            vals = [float(cont_data[mid][s][c["id"]]["accuracy"][-1]) for c in CORRUPTIONS]
            seed_means.append(float(np.mean(vals)))
        mean, std = sample_stats(seed_means)
        diff = abs(mean - expected_means[mid])
        assert diff <= 0.03, f"Continuous {mid} mean {mean} differs from thesis {expected_means[mid]}"
        print(f"[verify continuous] {mid:15s}: {mean:.2f} ± {std:.2f} (thesis {expected_means[mid]:.2f})")
        method_meta.append({**m, "mean": mean, "std": std})

    for c in CORRUPTIONS:
        cid = c["id"]
        per_corruption[cid] = {}
        for m in CONT_METHODS:
            mid = m["id"]
            s_vals = [round(float(cont_data[mid][s][cid]["accuracy"][-1]), 2) for s in SEEDS]
            mean, std = sample_stats(s_vals)
            per_corruption[cid][mid] = {"seeds": s_vals, "mean": mean, "std": std}

    # Build 240 timeline frames across 15 corruptions x 16 batches
    timelines = {"avg": [], "seed0": [], "seed1": [], "seed2": []}
    for stream_mode in timelines:
        frame_idx = 0
        # Track completed corruptions per method to compute cumulative stream mean cleanly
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
        "dataset": "CIFAR-100-C",
        "severity": 5,
        "setting": "Continuous Shift",
        "batchesPerCorruption": 156,
        "samplesPerCorruption": 9984,
        "corruptions": CORRUPTIONS,
        "methods": method_meta,
        "perCorruption": per_corruption,
        "timelines": timelines,
    }
    out_path = out_dir / "continuous.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, separators=(",", ":"))
    print(f"[write] {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")


def build_fully_json(fully_data: dict, out_dir: Path) -> None:
    expected_means = {
        "bitta_proposal": 59.96,
        "bitta_baseline": 59.58,
        "tent": 58.92,
        "sar": 57.57,
        "simatta": 53.78,
        "memo": 34.18,
        "eata": 23.80,
    }

    method_meta = []
    for m in FULLY_METHODS:
        mid = m["id"]
        seed_means = [float(np.mean([fully_data[mid][s][c["id"]] for c in CORRUPTIONS])) for s in SEEDS]
        mean, std = sample_stats(seed_means)
        diff = abs(mean - expected_means[mid])
        assert diff <= 0.03, f"Fully {mid} mean {mean} differs from thesis {expected_means[mid]}"
        print(f"[verify fully]      {mid:15s}: {mean:.2f} ± {std:.2f} (thesis {expected_means[mid]:.2f})")
        method_meta.append({**m, "mean": mean, "std": std})

    per_corruption = {}
    for c in CORRUPTIONS:
        cid = c["id"]
        per_corruption[cid] = {}
        for m in FULLY_METHODS:
            mid = m["id"]
            s_vals = [round(fully_data[mid][s][cid], 2) for s in SEEDS]
            mean, std = sample_stats(s_vals)
            per_corruption[cid][mid] = {"seeds": s_vals, "mean": mean, "std": std}

    payload = {
        "dataset": "CIFAR-100-C",
        "severity": 5,
        "setting": "Fully TTA",
        "corruptions": CORRUPTIONS,
        "methods": method_meta,
        "perCorruption": per_corruption,
    }
    out_path = out_dir / "fully.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, separators=(",", ":"))
    print(f"[write] {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")


def decode_parquet_image(val) -> Image.Image:
    if isinstance(val, dict) and "bytes" in val:
        return Image.open(io.BytesIO(val["bytes"])).convert("RGB")
    if isinstance(val, (bytes, bytearray)):
        return Image.open(io.BytesIO(val)).convert("RGB")
    if isinstance(val, np.ndarray):
        return Image.fromarray(val.astype(np.uint8)).convert("RGB")
    raise TypeError(f"Unsupported image column type: {type(val)}")


def build_image_samples(root: Path, cont_data: dict, tmp_dir: Path, out_dir: Path) -> None:
    meta_path = root / "verify" / ".cache" / "cifar-100-python" / "meta"
    with open(meta_path, "rb") as f:
        meta = pickle.load(f, encoding="bytes")
    classes = [x.decode("utf-8").replace("_", " ") for x in meta[b"fine_label_names"]]
    assert len(classes) == 100

    # Exact seed=0 shuffle order from src/learner/dnn.py:312-318
    np.random.seed(0)
    pool = list(range(10000))
    perm = []
    for _ in range(10000):
        idx = np.random.randint(len(pool))
        perm.append(pool.pop(idx))
    perm = np.asarray(perm, dtype=np.int64)

    img_root = out_dir / "images"
    img_root.mkdir(parents=True, exist_ok=True)
    by_corruption = {}

    for c in CORRUPTIONS:
        cid = c["id"]
        pq_path = tmp_dir / f"{cid}_severity_5.parquet"
        table = pq.read_table(pq_path)
        df = table.to_pandas()
        if cid == "gaussian_noise":
            print(f"[parquet schema] columns={list(df.columns)}, rows={len(df)}")

        labels = df["label"].to_numpy(dtype=np.int64)
        log_gt = np.asarray(cont_data["bitta_proposal"][0][cid]["gt"], dtype=np.int64)
        assert len(log_gt) == 9984
        # Verify exact alignment between shuffled parquet labels and log gt
        shuffled_labels = labels[perm[:9984]]
        match_rate = float(np.mean(shuffled_labels == log_gt))
        if match_rate != 1.0:
            raise AssertionError(
                f"Label mismatch on {cid}: match_rate={match_rate:.4f} (expected 1.0000)"
            )

        preds_map = {
            mid: np.asarray(cont_data[mid][0][cid]["pred"], dtype=np.int64)
            for mid in [m["id"] for m in CONT_METHODS]
        }

        # 1) Select up to 24 evenly spaced "Proposal wins vs Original BiTTA" samples
        win_positions = np.where(
            (preds_map["bitta_proposal"] == log_gt) & (preds_map["bitta_baseline"] != log_gt)
        )[0]
        if len(win_positions) > 24:
            pick_idx = np.linspace(0, len(win_positions) - 1, 24, dtype=int)
            selected_wins = win_positions[pick_idx].tolist()
        else:
            selected_wins = win_positions.tolist()

        # 2) Select 24 representative stream samples across batches (including collapse cases)
        stream_candidates = np.linspace(16, 9950, 24, dtype=int).tolist()
        collapse_positions = np.where(
            (preds_map["bitta_proposal"] == log_gt)
            & ((preds_map["eata"] != log_gt) | (preds_map["tent"] != log_gt))
        )[0]
        if len(collapse_positions) >= 8:
            c_picks = collapse_positions[np.linspace(0, len(collapse_positions) - 1, 8, dtype=int)].tolist()
            stream_candidates = c_picks + stream_candidates[:16]

        ordered_positions = []
        seen = set()
        for pos in selected_wins + stream_candidates:
            pos = int(pos)
            if pos not in seen:
                seen.add(pos)
                ordered_positions.append(pos)
            if len(ordered_positions) >= 48:
                break

        c_img_dir = img_root / cid
        c_img_dir.mkdir(parents=True, exist_ok=True)
        items = []
        for pos in ordered_positions:
            raw_idx = int(perm[pos])
            pil_img = decode_parquet_image(df["image"].iloc[raw_idx])
            rel_img_path = f"data/images/{cid}/{pos}.webp"
            pil_img.save(out_dir.parent / rel_img_path, format="WEBP", lossless=True)
            items.append(
                {
                    "id": f"{cid}_{pos}",
                    "streamPos": pos,
                    "batchIdx": pos // 64,
                    "gt": int(log_gt[pos]),
                    "img": rel_img_path,
                    "preds": {mid: int(preds_map[mid][pos]) for mid in preds_map},
                }
            )
        by_corruption[cid] = items
        print(f"[samples] {cid:18s}: verified 100% gt match, saved {len(items)} WebP images (wins={len(selected_wins)})")

    samples_path = out_dir / "samples.json"
    with open(samples_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "seed": 0,
                "setting": "Continuous Shift",
                "classes": classes,
                "byCorruption": by_corruption,
            },
            f,
            separators=(",", ":"),
        )
    print(f"[write] {samples_path} ({samples_path.stat().st_size / 1024:.1f} KB)")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--download-only", action="store_true")
    parser.add_argument("--pack-only", action="store_true")
    args = parser.parse_args()

    root = Path(os.getcwd())
    tmp_dir = root / "tmp_cifar100c_parquet"
    out_dir = root / "demo" / "public" / "data"
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.download_only:
        download_parquet_files(tmp_dir)
        return

    cont_data = find_continuous_logs(root)
    fully_data = find_fully_logs(root)
    build_continuous_json(cont_data, out_dir)
    build_fully_json(fully_data, out_dir)

    if not args.pack_only:
        download_parquet_files(tmp_dir)
    build_image_samples(root, cont_data, tmp_dir, out_dir)


if __name__ == "__main__":
    main()
