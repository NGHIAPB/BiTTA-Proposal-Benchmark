# -*- coding: utf-8 -*-
"""Kiem thu cac thanh phan ha tang xung quanh 7 phuong phap:
- Nap checkpoint that trong pretrained_weights/ khop dung kien truc va forward sach
- Script khao sat ban dau verify/common.py
- Bo tong hop ket qua results/aggregate_results.py (JSON + MEMO text log)
- Tinh hop le va dong bo cua configs/**/*.yaml.
"""
import csv
import glob
import json
import math
import os
import sys

import numpy as np
import pytest
import torch
import torch.nn as nn
import yaml

from models.ResNet import ResNet18, ResNetDropout18
from utils.normalize_layer import NormalizeLayer

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.mark.parametrize(
    "rel_path,arch,num_class,img_size",
    [
        ("pretrained_weights/cifar10/cp_last_0.pth.tar", "cifar", 10, 32),
        ("pretrained_weights/cifar100/cp_last_0.pth.tar", "cifar", 100, 32),
        ("pretrained_weights/tiny-imagenet/cp_last_0.pth.tar", "pretrained", 200, 64),
        ("pretrained_weights/pacs/cp_last.pth.tar", "pretrained", 7, 64),
        ("pretrained_weights/colored-mnist/cp_last_0.pth.tar", "pretrained", 2, 64),
        ("pretrained_weights/waterbirds/cp_last.pth.tar", "pretrained", 2, 64),
    ],
)
def test_nap_pretrained_weights_khop_kien_truc(rel_path, arch, num_class, img_size):
    ckpt_path = os.path.join(REPO_ROOT, rel_path)
    if not os.path.exists(ckpt_path):
        pytest.skip(f"Khong tim thay checkpoint {rel_path}")

    net = ResNet18() if arch == "cifar" else ResNetDropout18()
    net.fc = nn.Linear(net.fc.in_features, num_class)
    state = torch.load(ckpt_path, map_location="cpu")
    net.load_state_dict(state, strict=True)
    net.eval()

    x = torch.randn(1, 3, img_size, img_size)
    with torch.no_grad():
        out = net(x)
    assert out.shape == (1, num_class)
    assert torch.isfinite(out).all()


def test_verify_common_end_to_end(tmp_path):
    verify_dir = os.path.join(REPO_ROOT, "verify")
    if verify_dir not in sys.path:
        sys.path.insert(0, verify_dir)
    import common as verify_common

    torch.manual_seed(0)
    net = ResNet18()
    net.fc = nn.Linear(net.fc.in_features, 10)
    model = nn.Sequential(
        NormalizeLayer((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
        net,
    )
    verify_common.set_bn_track_running_stats(model)

    rng = np.random.RandomState(0)
    clean_imgs = rng.rand(16, 32, 32, 3).astype(np.float32)
    noisy = verify_common.gaussian_noise(clean_imgs, sigma=0.26, rng=rng)
    assert noisy.min() >= 0.0 and noisy.max() <= 1.0

    imgs_chw = torch.from_numpy(noisy).permute(0, 3, 1, 2).contiguous()
    labels = torch.randint(0, 10, (16,))

    C_all, correct_all = verify_common.run_stream(
        model,
        imgs_chw,
        labels,
        update_every_x=8,
        n_dropouts=2,
        dropout_rate=0.3,
        num_class=10,
        bn_momentum=0.3,
        device=torch.device("cpu"),
    )
    assert C_all.shape == (16,)
    assert np.all((C_all >= 0.0) & (C_all <= 1.0))

    rows = verify_common.bin_and_entropy(C_all, correct_all, n_bins=10)
    assert len(rows) == 10
    for _, _, n, _, _, hb in rows:
        if n > 0:
            assert 0.0 <= hb <= math.log(2.0) + 1e-6

    csv_path = tmp_path / "verify_out.csv"
    verify_common.save_csv(rows, str(csv_path))
    with open(csv_path, encoding="utf-8") as fh:
        csv_rows = list(csv.reader(fh))
    assert len(csv_rows) == 11  # 1 header + 10 bins


def test_aggregate_results_json_va_memo_text(tmp_path):
    results_dir = os.path.join(REPO_ROOT, "results")
    if results_dir not in sys.path:
        sys.path.insert(0, results_dir)
    import aggregate_results as agg

    log_root = tmp_path / "log"

    # 1. Continuous (PACS co 3 domain)
    pacs_cfg = agg.DATASET_CFG["pacs"]
    for idx, unit in enumerate(pacs_cfg["units"]):
        p = log_root / "pacs" / "BiTTA" / "tgt_cont" / "bitta_proposal_pacs_continuous_s0" / unit
        p.mkdir(parents=True)
        (p / "online_eval.json").write_text(json.dumps({"accuracy": [50.0, 70.0 + idx]}))
    cont_val = agg.load_run(str(log_root), pacs_cfg, "bitta_proposal", "pacs", "continuous", 0)
    assert cont_val == pytest.approx(71.0)

    # 2. Mixed shift (25/50/75/100%)
    mix_p = log_root / "pacs" / "BiTTA" / "tgt_cont" / "bitta_baseline_pacs_mixed_s0" / "random"
    mix_p.mkdir(parents=True)
    (mix_p / "online_eval.json").write_text(json.dumps({"accuracy": [10.0, 20.0, 30.0, 40.0]}))
    mix_val = agg.load_run(str(log_root), pacs_cfg, "bitta_baseline", "pacs", "mixed", 0)
    assert mix_val == [10.0, 20.0, 30.0, 40.0]

    # 3. Fully TTA (PACS)
    for idx, unit in enumerate(pacs_cfg["units"]):
        p = log_root / "pacs" / "TENT" / f"tgt_{unit}" / "tent_pacs_fully_s0"
        p.mkdir(parents=True)
        (p / "online_eval.json").write_text(json.dumps({"accuracy": [60.0 + idx]}))
    fully_val = agg.load_run(str(log_root), pacs_cfg, "tent", "pacs", "fully", 0)
    assert fully_val == pytest.approx(61.0)

    # 4. MEMO text log (WaterBirds avg + worst)
    wb_cfg = agg.DATASET_CFG["waterbirds"]
    memo_dir = log_root / "memo_memo_waterbirds_s0"
    memo_dir.mkdir(parents=True)
    (memo_dir / "waterbirds_test_L5_s0.txt").write_text(
        "- Detailed result under test. LL: 0.90000, LS: 0.80000, SL: 0.70000, SS: 0.50000, raw_acc: 0.80000, worst: 0.50000\n"
        "Result under test. The adaptation accuracy of MEMO is  average: 0.72500\n",
        encoding="utf-8",
    )
    assert agg.load_run(str(log_root), wb_cfg, "memo", "waterbirds", "fully", 0, metric="acc") == pytest.approx(72.5)
    assert agg.load_run(str(log_root), wb_cfg, "memo", "waterbirds", "fully", 0, metric="worst") == pytest.approx(50.0)


def test_configs_yaml_hop_le_va_dong_bo():
    yaml_files = sorted(glob.glob(os.path.join(REPO_ROOT, "configs", "**", "*.yaml"), recursive=True))
    assert len(yaml_files) >= 17

    for fp in yaml_files:
        with open(fp, encoding="utf-8") as fh:
            data = yaml.safe_load(fh)
        assert isinstance(data, dict) and len(data) > 0, f"YAML rong hoac loi: {fp}"

    dataset_stems = {
        os.path.splitext(os.path.basename(p))[0]
        for p in glob.glob(os.path.join(REPO_ROOT, "configs", "datasets", "*.yaml"))
    }
    method_stems = {
        os.path.splitext(os.path.basename(p))[0]
        for p in glob.glob(os.path.join(REPO_ROOT, "configs", "methods", "*.yaml"))
    }

    for sp in glob.glob(os.path.join(REPO_ROOT, "configs", "settings", "*.yaml")):
        with open(sp, encoding="utf-8") as fh:
            cfg = yaml.safe_load(fh)
        for ds in cfg["datasets"]:
            assert ds in dataset_stems, f"Thieu configs/datasets/{ds}.yaml (tham chieu tu {sp})"
        for m in cfg["methods"]:
            if m == "deyo":
                continue  # DeYO khong thuoc 7 phuong phap cua khoa luan
            assert m in method_stems, f"Thieu configs/methods/{m}.yaml (tham chieu tu {sp})"
