# -*- coding: utf-8 -*-
"""Kiem thu end-to-end tren CPU cho ca 7 phuong phap cua khoa luan:
BiTTA goc, BiTTA-Proposal, TENT*, EATA*, SAR*, SimATTA, va MEMO.

Moi test dung anh gia lap 32x32 va kien truc ResNet18 nho de chay nhanh tren CPU,
khong can GPU hay tai du lieu that, nhung di qua dung vong lap thich nghi online
va ghi ket qua ra thu muc tam (tmp_path).
"""
import copy
import importlib.util
import json
import os
import re
import sys
import types

import numpy as np
import pytest
import torch
from PIL import Image
from torch.utils.data import Dataset

import conf
from learner.bitta import BiTTA
from learner.eata import EATA
from learner.sar import SAR
from learner.simatta import SimATTA
from learner.tent import TENT
from models.ResNet import ResNet18


def _make_common_args(method, update_every_x=16, memory_type="FIFO", enable_bitta=False):
    opt = copy.deepcopy(conf.CIFAR10Opt)
    opt["learning_rate"] = 1e-4
    opt["weight_decay"] = 0.0
    return types.SimpleNamespace(
        dataset="cifar10",
        model="resnet18",
        method=method,
        src=None,
        tgt="gaussian_noise-5",
        gpu_idx=0,
        lr=None,
        weight_decay=None,
        seed=0,
        epoch=1,
        load_checkpoint_path="",
        train_max_rows=np.inf,
        valid_max_rows=np.inf,
        test_max_rows=np.inf,
        nsample=32,
        log_prefix="",
        remove_cp=False,
        num_source=100,
        parallel=False,
        log_name="log/",
        wandb="",
        wandb_name="",
        cont_seq=0,
        tgt_train_dist=1,
        online=True,
        update_every_x=update_every_x,
        memory_size=update_every_x,
        memory_type=memory_type,
        restoration_factor=0.0,
        bn_momentum=0.3,
        use_learned_stats=True,
        validation=False,
        no_adapt=False,
        # EATA
        fisher_size=4,
        fisher_alpha=1.0,
        e_margin=2.0,
        d_margin=0.4,
        # SAR
        turn_off_reset=False,
        # Binary feedback
        n_active_sample=3,
        active_sample_per_n_step=0,
        active_full_label=False,
        feedback_error_rate=0.0,
        enable_bitta=enable_bitta,
        # SimATTA
        atta_budget=1000,
        atta_cold_start=2,
        atta_inc_rate=2.0,
        atta_upper_th=0.01,
        atta_lower_th=0.0001,
        atta_batch_size=4,
        atta_limit_mem_size=None,
        atta_limit_batch_active_sample=None,
        # BiTTA / Proposal
        w_final_bfa_loss=1.0,
        w_final_aba_loss=1.0,
        sample_selection="mc_conf",
        diversity_topn=10,
        n_dropouts=2,
        dropout_rate=0.3,
        n_dropouts_select=-1,
        explore_eps=0.0,
        platt_min_samples=3,
        platt_buffer_size=300,
        platt_refit_every=1,
        reset_every_corruption=False,
        random_setting=False,
        dataloader_batch_size=None,
        use_original_conf=False,
        dirichlet_beta=0.1,
        enable_skip=0,
        feedback_delay=0,
        opt=opt,
    )


@pytest.fixture
def restore_conf_args():
    old_args = conf.args
    yield
    conf.args = old_args


def _build_synthetic_stream(learner, n_samples=32, num_class=10):
    """Tao luong du lieu gia lap co ca mau du doan dung va sai de kich hoat du S+ va S-."""
    torch.manual_seed(123)
    feats = torch.randn(n_samples, 3, 32, 32)
    with torch.no_grad():
        learner.net.eval()
        preds = learner.net(feats).argmax(dim=1)
    cls = preds.clone()
    cls[::2] = (cls[::2] + 1) % num_class
    dls = torch.zeros(n_samples, dtype=torch.long)
    return feats, cls, dls


def _run_online_stream(learner, tmp_path, n_samples=32):
    learner.init_json(str(tmp_path) + "/")
    learner.target_train_set = _build_synthetic_stream(learner, n_samples=n_samples)
    before = [p.detach().clone() for p in learner.net.parameters() if p.requires_grad]

    statuses = [learner.train_online(i) for i in range(1, n_samples + 1)]
    learner.dump_eval_online_result()

    out_path = tmp_path / "online_eval.json"
    assert out_path.exists()
    data = json.loads(out_path.read_text(encoding="utf-8"))
    assert len(data["accuracy"]) == 2
    assert all(np.isfinite(a) for a in data["accuracy"])

    for p in learner.net.parameters():
        assert torch.isfinite(p).all()

    after = [p.detach().clone() for p in learner.net.parameters() if p.requires_grad]
    changed = any(not torch.equal(a, b) for a, b in zip(before, after))
    assert changed, "Trong so mo hinh khong thay doi sau thich nghi"
    return statuses, data


def test_e2e_bitta_baseline_va_restoration(restore_conf_args, tmp_path):
    args = _make_common_args("BiTTA", update_every_x=16, memory_type="ActivePriorityFIFO")
    args.sample_selection = "mc_conf"
    args.restoration_factor = 0.05  # kich hoat ca nhanh stochastic restoration (bitta.py:173)
    conf.args = args

    learner = BiTTA(ResNet18, ["gaussian_noise-5"])
    _, data = _run_online_stream(learner, tmp_path)
    assert data["budgets"] == [3, 6]


def test_e2e_bitta_proposal(restore_conf_args, tmp_path):
    args = _make_common_args("BiTTA", update_every_x=16, memory_type="ActivePriorityFIFO")
    args.sample_selection = "info_max"
    args.n_dropouts_select = 4
    args.platt_min_samples = 3
    args.explore_eps = 0.0
    conf.args = args

    learner = BiTTA(ResNet18, ["gaussian_noise-5"])
    _, data = _run_online_stream(learner, tmp_path)
    assert data["platt_n_pairs"] == [0, 3]
    assert len(learner.platt_conf_buf) == 6


def test_e2e_tent_star(restore_conf_args, tmp_path):
    args = _make_common_args("TENT", update_every_x=16, memory_type="FIFO", enable_bitta=True)
    args.opt["learning_rate"] = 1e-3
    conf.args = args

    learner = TENT(ResNet18, ["gaussian_noise-5"])
    _run_online_stream(learner, tmp_path)


def test_e2e_eata_star(restore_conf_args, monkeypatch, tmp_path):
    class _FakeCifar10Dataset(Dataset):
        def __init__(self, *args, **kwargs):
            torch.manual_seed(7)
            self.x = torch.randn(10, 3, 32, 32)
            self.y = torch.zeros(10, dtype=torch.long)
            self.d = torch.zeros(10, dtype=torch.long)

        def __len__(self):
            return len(self.x)

        def __getitem__(self, idx):
            return self.x[idx], self.y[idx], self.d[idx]

    import learner.eata as eata_mod

    monkeypatch.setattr(eata_mod, "CIFAR10Dataset", _FakeCifar10Dataset)

    args = _make_common_args("EATA", update_every_x=16, memory_type="FIFO", enable_bitta=True)
    args.fisher_size = 4
    args.fisher_alpha = 1.0
    args.e_margin = 10.0  # dam bao co mau thoa dieu kien loc tin cay
    args.d_margin = 0.99
    args.opt["learning_rate"] = 5e-3
    conf.args = args

    learner = EATA(ResNet18, ["gaussian_noise-5"])
    assert isinstance(learner.fishers, dict) and len(learner.fishers) > 0
    _run_online_stream(learner, tmp_path)


def test_e2e_sar_star(restore_conf_args, tmp_path):
    args = _make_common_args("SAR", update_every_x=16, memory_type="FIFO", enable_bitta=True)
    args.opt["learning_rate"] = 1e-3
    conf.args = args

    learner = SAR(ResNet18, ["gaussian_noise-5"])
    _run_online_stream(learner, tmp_path)


def test_e2e_simatta(restore_conf_args, tmp_path):
    args = _make_common_args("SimATTA", update_every_x=16, memory_type="FIFO", enable_bitta=False)
    args.atta_cold_start = 2
    args.atta_inc_rate = 2.0
    conf.args = args

    learner = SimATTA(ResNet18, ["gaussian_noise-5"])
    learner.atta_variables["n_clusters"] = 3
    learner.atta_variables["steps"] = 2
    _run_online_stream(learner, tmp_path)


def test_e2e_memo(tmp_path):
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    memo_dir = os.path.join(repo_root, "src", "methods", "memo")
    memo_main_path = os.path.join(memo_dir, "main.py")

    # Tach tam thoi utils.* trong sys.modules de import utils.augmix/utils.data cua MEMO
    saved_sys_path = list(sys.path)
    saved_utils_mods = {
        k: v for k, v in sys.modules.items() if k == "utils" or k.startswith("utils.")
    }
    try:
        for k in list(saved_utils_mods.keys()):
            sys.modules.pop(k, None)
        sys.path.insert(0, memo_dir)

        spec = importlib.util.spec_from_file_location("memo_main_e2e", memo_main_path)
        memo_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(memo_mod)
    finally:
        for k in [m for m in list(sys.modules.keys()) if m == "utils" or m.startswith("utils.")]:
            sys.modules.pop(k, None)
        sys.modules.update(saved_utils_mods)
        sys.path[:] = saved_sys_path

    from torchvision import transforms

    torch.manual_seed(0)
    net = memo_mod._CifarResNet18(num_classes=10)
    optimizer = torch.optim.SGD(net.parameters(), lr=0.005)
    mean = (0.4914, 0.4822, 0.4465)
    std = (0.2023, 0.1994, 0.2010)
    aug_fn = memo_mod.make_augmix(32, mean, std)
    te_transform = transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    img = Image.fromarray(np.random.randint(0, 256, (32, 32, 3), dtype=np.uint8))
    before = [p.detach().clone() for p in net.parameters()]
    memo_mod.adapt_single(net, img, optimizer, aug_fn, batch_size=4, niter=1, device=torch.device("cpu"))
    after = [p.detach().clone() for p in net.parameters()]
    assert any(not torch.equal(a, b) for a, b in zip(before, after))
    for p in net.parameters():
        assert torch.isfinite(p).all()

    pred_ok = memo_mod.test_single(net, img, 0, te_transform, torch.device("cpu"))
    assert pred_ok in (0, 1)

    log_file = tmp_path / "memo_out.txt"
    fake_args = types.SimpleNamespace(corruption="gaussian_noise", level=5, method="memo")
    with open(log_file, "w", encoding="utf-8") as fh:
        memo_mod.finalize(fake_args, {"groups": False}, [pred_ok, 1], [], fh)

    text = log_file.read_text(encoding="utf-8")
    m = re.search(
        r"Result under (\S+?)\. The adaptation accuracy of \S+ is\s+(?:top1:\s*([\d.]+)|average:\s*([\d.]+))",
        text,
    )
    assert m is not None
    assert m.group(1) == "gaussian_noise-5"
