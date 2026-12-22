# -*- coding: utf-8 -*-
"""Unit & integration tests cho dong gop chinh BiTTA-Proposal (C1 + C4):
- Ham diem entropy nhi phan _binary_entropy_score
- Hieu chuan Platt online _fit_platt (du mau, chan bien, tu choi do doc <= PLATT_A_MIN)
- Fallback cold-start -> info_max -> ghi log chuan doan -> reset() xoa bo dem Platt.
"""
import copy
import math
import types

import numpy as np
import pytest
import torch

import conf
from learner.bitta import BiTTA
from models.ResNet import ResNet18


def _make_bitta_proposal_args(
    platt_min_samples=20,
    platt_buffer_size=300,
    platt_refit_every=1,
    n_dropouts=2,
    n_dropouts_select=4,
    explore_eps=0.0,
    update_every_x=16,
    n_active_sample=3,
):
    return types.SimpleNamespace(
        dataset="cifar10",
        model="resnet18",
        method="BiTTA",
        gpu_idx=0,
        seed=0,
        epoch=1,
        online=True,
        update_every_x=update_every_x,
        memory_size=update_every_x,
        memory_type="ActivePriorityFIFO",
        feedback_delay=0,
        enable_bitta=False,
        enable_skip=0,
        n_active_sample=n_active_sample,
        active_sample_per_n_step=0,
        active_full_label=False,
        feedback_error_rate=0.0,
        sample_selection="info_max",
        diversity_topn=10,
        n_dropouts=n_dropouts,
        n_dropouts_select=n_dropouts_select,
        dropout_rate=0.3,
        explore_eps=explore_eps,
        platt_min_samples=platt_min_samples,
        platt_buffer_size=platt_buffer_size,
        platt_refit_every=platt_refit_every,
        w_final_bfa_loss=1.0,
        w_final_aba_loss=1.0,
        restoration_factor=0.0,
        use_learned_stats=True,
        bn_momentum=0.3,
        use_original_conf=False,
        no_adapt=False,
        tgt_train_dist=1,
        dirichlet_beta=0.1,
        nsample=100,
        load_checkpoint_path="",
        parallel=False,
        wandb="",
        wandb_name="",
        opt=copy.deepcopy(conf.CIFAR10Opt),
    )


@pytest.fixture
def restore_conf_args():
    old_args = conf.args
    yield
    conf.args = old_args


def _build_bitta(args):
    args.opt["learning_rate"] = 1e-4
    args.opt["weight_decay"] = 0.0
    conf.args = args
    torch.manual_seed(0)
    np.random.seed(0)
    return BiTTA(ResNet18, ["gaussian_noise-5"])


def test_binary_entropy_score_doi_xung_va_cuc_dai_tai_0_5(restore_conf_args):
    learner = _build_bitta(_make_bitta_proposal_args())
    learner.platt_a = 1.0
    learner.platt_b = 0.0

    confs = torch.tensor([0.05, 0.2, 0.5, 0.8, 0.95], dtype=torch.float32)
    scores = learner._binary_entropy_score(confs)

    assert torch.isclose(scores[2], torch.tensor(math.log(2.0)), atol=1e-5)
    assert torch.isclose(scores[1], scores[3], atol=1e-5)
    assert torch.isclose(scores[0], scores[4], atol=1e-5)
    assert scores[2] > scores[1] > scores[0]


def test_fit_platt_khong_fit_khi_chua_du_mau(restore_conf_args):
    learner = _build_bitta(_make_bitta_proposal_args(platt_min_samples=20))
    for i in range(19):
        learner.platt_conf_buf.append(0.1 + 0.04 * i)
        learner.platt_bin_buf.append(1 if i >= 10 else 0)

    learner._fit_platt()
    assert learner.platt_fitted is False
    assert learner.platt_a == 1.0
    assert learner.platt_b == 0.0


def test_fit_platt_fit_thanh_cong_va_chan_bien(restore_conf_args):
    learner = _build_bitta(_make_bitta_proposal_args(platt_min_samples=20))
    for i in range(30):
        c = 0.05 + 0.9 * (i / 29.0)
        learner.platt_conf_buf.append(c)
        learner.platt_bin_buf.append(1 if c >= 0.5 else 0)

    learner._fit_platt()
    assert learner.platt_fitted is True
    assert learner.PLATT_A_MIN < learner.platt_a <= 50.0
    assert np.isfinite(learner.platt_b)


def test_fit_platt_tu_choi_do_doc_am_va_giu_anh_xa_cu(restore_conf_args):
    learner = _build_bitta(_make_bitta_proposal_args(platt_min_samples=20))
    learner.platt_a = 2.0
    learner.platt_b = -0.5
    learner.platt_fitted = True

    # Du lieu nghich dao: confidence cao -> sai, thap -> dung => do doc a am -> bi tu choi
    for i in range(30):
        c = 0.05 + 0.9 * (i / 29.0)
        learner.platt_conf_buf.append(c)
        learner.platt_bin_buf.append(0 if c >= 0.5 else 1)

    rejected_before = learner.platt_n_rejected
    learner._fit_platt()
    assert learner.platt_n_rejected == rejected_before + 1
    assert learner.platt_a == 2.0
    assert learner.platt_b == -0.5


def test_info_max_cold_start_fallback_va_sau_khi_fit(restore_conf_args, tmp_path):
    bs = 16
    learner = _build_bitta(
        _make_bitta_proposal_args(
            platt_min_samples=6,
            n_dropouts=2,
            n_dropouts_select=4,
            explore_eps=0.0,
            update_every_x=bs,
            n_active_sample=3,
        )
    )
    learner.init_json(str(tmp_path) + "/")

    # Tao 3 batch x 16 anh voi nua dung, nua sai theo du doan ban dau
    torch.manual_seed(42)
    feats = torch.randn(3 * bs, 3, 32, 32)
    with torch.no_grad():
        learner.net.eval()
        preds = learner.net(feats).argmax(dim=1)
    cls = preds.clone()
    cls[::2] = (cls[::2] + 1) % 10
    dls = torch.zeros(3 * bs, dtype=torch.long)

    learner.target_train_set = (feats, cls, dls)

    for step in range(1, 3 * bs + 1):
        learner.train_online(step)

    # Batch 1 & 2 (< 6 mau truoc khi chon): fallback sang mc_conf -> overlap == 1.0
    assert learner.json_active["overlap_mc_conf"][0] == pytest.approx(1.0)
    assert learner.json_active["overlap_mc_conf"][1] == pytest.approx(1.0)

    # Sau 3 batch x 3 mau = 9 cap trong buffer; _fit_platt da duoc goi it nhat tai batch 2 & 3
    assert learner.platt_n_calls == 3
    assert len(learner.platt_conf_buf) == 9
    assert learner.platt_fitted or learner.platt_n_rejected >= 1

    for key in (
        "platt_a",
        "platt_b",
        "platt_fitted",
        "platt_n_pairs",
        "platt_n_rejected",
        "overlap_mc_conf",
        "sel_mean_conf",
    ):
        assert len(learner.json_active[key]) == 3

    learner.reset()
    assert len(learner.platt_conf_buf) == 0
    assert len(learner.platt_bin_buf) == 0
    assert learner.platt_fitted is False
    assert learner.platt_a == 1.0
    assert learner.platt_b == 0.0


def test_active_sample_selection_chinh_xac_truoc_va_sau_hieu_chuan(restore_conf_args):
    from demo.backend.verifier import run_selection_verification

    def fake_loader(corruption: str, n_samples: int, seed: int):
        rng = np.random.default_rng(int(seed))
        imgs = rng.integers(0, 256, size=(n_samples, 32, 32, 3), dtype=np.uint8)
        labels = rng.integers(0, 100, size=(n_samples,), dtype=np.int64)
        return imgs, labels

    res = run_selection_verification(seed=0, min_batches=2, max_batches=2, data_loader_fn=fake_loader)
    assert res["passed"] is True
    assert res["pre_calibration"]["passed"] is True
    assert res["post_calibration"]["passed"] is True
    assert len(res["pre_calibration"]["selected_indices"]) == 3
    assert len(res["post_calibration"]["selected_indices"]) == 3
    assert len(res["pre_calibration"]["selected_thumbs"]) == 3
    assert len(res["post_calibration"]["selected_thumbs"]) == 3
    assert res["pre_calibration"]["selected_indices"] == res["pre_calibration"]["expected_indices"]
    assert res["post_calibration"]["selected_indices"] == res["post_calibration"]["expected_indices"]


def test_evaluation_online_ghi_du_doan_truoc_cap_nhat_bn(restore_conf_args):
    from demo.backend.verifier import run_pre_bn_verification

    def fake_loader(corruption: str, n_samples: int, seed: int):
        rng = np.random.default_rng(int(seed))
        imgs = rng.integers(0, 256, size=(n_samples, 32, 32, 3), dtype=np.uint8)
        labels = rng.integers(0, 100, size=(n_samples,), dtype=np.int64)
        return imgs, labels

    res = run_pre_bn_verification(seed=0, n_batches=3, data_loader_fn=fake_loader)
    assert res["passed"] is True
    assert res["order_ok"] is True
    assert res["call_order"] == [
        "evaluation_online",
        "pre_active_sample_selection",
        "active_sample_selection",
        "test_time_adaptation",
    ]
    assert res["bn_layers_checked"] > 0
    assert res["bn_delta_at_eval"] == 0.0
    assert res["bn_delta_after_pre_select"] > 0.0
    assert len(res["batches"]) == 3
