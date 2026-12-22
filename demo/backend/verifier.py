"""Self-contained verification routines for advisor evaluation criteria.

1. ``run_selection_verification``: proves that the real, unmodified
   ``DNN.active_sample_selection`` selects the exact 3 lowest-confidence
   samples before Platt calibration (``platt_fitted = False``) and the exact
   3 samples closest to p_hat = 0.5 after Platt calibration
   (``platt_fitted = True``).
2. ``run_pre_bn_verification``: proves that ``DNN.train_online`` records
   predictions (``evaluation_online``) strictly BEFORE updating BatchNorm
   running statistics (``pre_active_sample_selection``).
"""

from __future__ import annotations

import copy
import math
import sys
import tempfile
import types
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


def _get_device(gpu_idx: int = 0) -> torch.device:
    return torch.device(f"cuda:{gpu_idx}" if torch.cuda.is_available() else "cpu")


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _logit(p: float) -> float:
    p_c = min(max(float(p), 1e-6), 1.0 - 1e-6)
    return math.log(p_c / (1.0 - p_c))


def _binary_entropy(p: float) -> float:
    p_c = min(max(float(p), 1e-6), 1.0 - 1e-6)
    return -(p_c * math.log(p_c) + (1.0 - p_c) * math.log(1.0 - p_c))


def _make_verify_args(
    update_every_x: int = 64,
    n_active_sample: int = 3,
    seed: int = 0,
    platt_min_samples: int = 20,
    n_dropouts: int = 2,
    n_dropouts_select: int = 4,
    epoch: int = 1,
):
    import conf

    return types.SimpleNamespace(
        dataset="cifar10",
        model="resnet18",
        method="BiTTA",
        gpu_idx=0,
        seed=int(seed),
        epoch=int(epoch),
        online=True,
        update_every_x=int(update_every_x),
        memory_size=int(update_every_x),
        memory_type="ActivePriorityFIFO",
        feedback_delay=0,
        enable_bitta=False,
        enable_skip=0,
        n_active_sample=int(n_active_sample),
        active_sample_per_n_step=0,
        active_full_label=False,
        feedback_error_rate=0.0,
        sample_selection="info_max",
        diversity_topn=10,
        n_dropouts=int(n_dropouts),
        n_dropouts_select=int(n_dropouts_select),
        dropout_rate=0.3,
        explore_eps=0.0,
        platt_min_samples=int(platt_min_samples),
        platt_buffer_size=300,
        platt_refit_every=1,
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


def _snapshot_bn(net: nn.Module) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    snap: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for name, module in net.named_modules():
        if isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d)):
            if module.running_mean is not None and module.running_var is not None:
                snap[name] = (
                    module.running_mean.detach().clone().float().cpu(),
                    module.running_var.detach().clone().float().cpu(),
                )
    return snap


def _bn_l2_diff(
    snap_a: dict[str, tuple[torch.Tensor, torch.Tensor]],
    snap_b: dict[str, tuple[torch.Tensor, torch.Tensor]],
) -> float:
    total_sq = 0.0
    for name in snap_a:
        ma, va = snap_a[name]
        mb, vb = snap_b[name]
        total_sq += float(((ma - mb) ** 2).sum().item())
        total_sq += float(((va - vb) ** 2).sum().item())
    return math.sqrt(total_sq)


def run_selection_verification(
    seed: int = 0,
    platt_a: float = 2.0,
    platt_b: float = -0.8,
) -> dict:
    """Verify exact top-3 selection before and after Platt calibration."""
    import conf

    batch_size = 64
    k = 3
    num_classes = 10
    device = _get_device(0)

    old_args = conf.args
    try:
        args = _make_verify_args(update_every_x=batch_size, n_active_sample=k, seed=seed)
        args.opt["learning_rate"] = 1e-4
        args.opt["weight_decay"] = 0.0
        # Assign conf.args BEFORE importing learner/utils modules because on CUDA
        # they evaluate conf.args.gpu_idx at module import time.
        conf.args = args

        from learner.bitta import BiTTA
        from models.ResNet import ResNet18
        from utils.active_memory import ActivePriorityFIFO

        torch.manual_seed(seed)
        np.random.seed(seed)
        learner = BiTTA(ResNet18, ["gaussian_noise-5"])

        # Deterministic 64-element confidence vector shuffled so indices are non-trivial.
        base_confs = np.linspace(0.03, 0.97, batch_size, dtype=np.float32)
        rng = np.random.default_rng(seed + 1337)
        perm = rng.permutation(batch_size)
        confs_np = base_confs[perm]

        confs_t = torch.tensor(confs_np, dtype=torch.float32, device=device)
        dropout_probs = torch.zeros((batch_size, num_classes), dtype=torch.float32, device=device)
        dropout_probs[:, 0] = confs_t
        dropout_probs[:, 1:] = ((1.0 - confs_t) / (num_classes - 1)).unsqueeze(1)
        pred_indices = torch.zeros(batch_size, dtype=torch.long, device=device)
        dummy_zeros = torch.zeros(batch_size, dtype=torch.float32, device=device)
        dummy_logits = torch.zeros((batch_size, num_classes), dtype=torch.float32, device=device)

        def fake_dropout_inference(x, n_iter, dropout, net=None, temperature=1.0):
            return dropout_probs

        def fake_model_inference(feats, net=None, temp=1.0, get_embedding=False, eval_mode=True):
            return (pred_indices, confs_t, dummy_zeros, dummy_zeros, None, dropout_probs, dummy_logits)

        learner.dropout_inference = fake_dropout_inference
        learner.model_inference = fake_model_inference

        feats_pool = [torch.zeros((3, 32, 32), dtype=torch.float32, device=device) for _ in range(batch_size)]

        def _execute_selection(platt_fitted: bool, a_val: float, b_val: float) -> list[int]:
            with tempfile.TemporaryDirectory(prefix="bitta_verify_sel_") as tmp_dir:
                learner.init_json(tmp_dir + "/")
                learner.platt_fitted = bool(platt_fitted)
                learner.platt_a = float(a_val)
                learner.platt_b = float(b_val)
                learner.platt_conf_buf.clear()
                learner.platt_bin_buf.clear()

                mem = ActivePriorityFIFO(batch_size, pop="", delay=0)
                for i in range(batch_size):
                    mem.add_u_instance([feats_pool[i], i % num_classes, 0, float(1.0 - confs_np[i])])

                removed: list[int] = []
                orig_remove = mem.remove_u_instance_by_index

                def tracked_remove(idx):
                    removed.append(int(idx.item() if hasattr(idx, "item") else idx))
                    return orig_remove(idx)

                mem.remove_u_instance_by_index = tracked_remove
                learner.mem = mem
                # Prevent auto-refit from mutating our test (a, b) after selection.
                orig_refit = learner._fit_platt
                learner._fit_platt = lambda: None
                try:
                    learner.active_sample_selection(mem, batch_size)
                finally:
                    learner._fit_platt = orig_refit
                return sorted(removed)

        selected_pre = _execute_selection(False, 1.0, 0.0)
        selected_post = _execute_selection(True, float(platt_a), float(platt_b))

        expected_pre = sorted(int(i) for i in np.argsort(confs_np)[:k])
        p_hats = np.array([_sigmoid(float(platt_a) * _logit(float(c)) + float(platt_b)) for c in confs_np], dtype=np.float64)
        dist_05 = np.abs(p_hats - 0.5)
        h_bs = np.array([_binary_entropy(float(p)) for p in p_hats], dtype=np.float64)
        expected_post = sorted(int(i) for i in np.argsort(dist_05)[:k])

        rank_conf_order = np.argsort(confs_np)
        rank_conf = {int(idx): r + 1 for r, idx in enumerate(rank_conf_order)}
        rank_05_order = np.argsort(dist_05)
        rank_05 = {int(idx): r + 1 for r, idx in enumerate(rank_05_order)}

        selected_pre_set = set(selected_pre)
        selected_post_set = set(selected_post)

        pre_passed = (len(selected_pre) == k) and (selected_pre_set == set(expected_pre))
        post_passed = (len(selected_post) == k) and (selected_post_set == set(expected_post))
        distinct_from_pre = selected_post_set != selected_pre_set

        pre_samples = [
            {
                "idx": int(i),
                "conf": round(float(confs_np[i]), 4),
                "rank_lowest_conf": int(rank_conf[i]),
                "selected": int(i) in selected_pre_set,
            }
            for i in range(batch_size)
        ]
        post_samples = [
            {
                "idx": int(i),
                "conf": round(float(confs_np[i]), 4),
                "p_hat": round(float(p_hats[i]), 4),
                "dist_05": round(float(dist_05[i]), 4),
                "h_b": round(float(h_bs[i]), 4),
                "rank_closest_05": int(rank_05[i]),
                "selected": int(i) in selected_post_set,
                "selected_pre": int(i) in selected_pre_set,
            }
            for i in range(batch_size)
        ]

        return {
            "passed": bool(pre_passed and post_passed and distinct_from_pre),
            "mode": "live_backend",
            "batch_size": batch_size,
            "k": k,
            "seed": int(seed),
            "platt_params": {"a": float(platt_a), "b": float(platt_b)},
            "pre_calibration": {
                "passed": bool(pre_passed),
                "rule": "mc_conf (argmin C(x))",
                "selected_indices": selected_pre,
                "expected_indices": expected_pre,
                "samples": pre_samples,
            },
            "post_calibration": {
                "passed": bool(post_passed),
                "rule": "info_max (argmax h_b(p_hat) = argmin |p_hat - 0.5|)",
                "selected_indices": selected_post,
                "expected_indices": expected_post,
                "overlap_with_pre": len(selected_pre_set & selected_post_set),
                "samples": post_samples,
            },
            "checked_at": datetime.now(timezone.utc).isoformat(),
        }
    finally:
        conf.args = old_args


def run_pre_bn_verification(seed: int = 0) -> dict:
    """Verify predictions are recorded strictly before BatchNorm running stats update."""
    import conf

    bs = 16
    old_args = conf.args
    try:
        args = _make_verify_args(update_every_x=bs, n_active_sample=3, seed=seed, epoch=1)
        args.opt["learning_rate"] = 1e-4
        args.opt["weight_decay"] = 0.0
        # Assign conf.args BEFORE importing learner/utils modules because on CUDA
        # they evaluate conf.args.gpu_idx at module import time.
        conf.args = args

        from learner.bitta import BiTTA
        from models.ResNet import ResNet18

        torch.manual_seed(seed)
        np.random.seed(seed)
        learner = BiTTA(ResNet18, ["gaussian_noise-5"])

        with tempfile.TemporaryDirectory(prefix="bitta_verify_prebn_") as tmp_dir:
            learner.init_json(tmp_dir + "/")

            feats = torch.randn(2 * bs, 3, 32, 32)
            # Strong distribution shift on batch 2 so BN running stats measurably move.
            feats[bs:] = feats[bs:] * 2.5 + 1.5
            cls = torch.randint(0, 10, (2 * bs,), dtype=torch.long)
            dls = torch.zeros(2 * bs, dtype=torch.long)
            learner.target_train_set = (feats, cls, dls)

            # Warm up batch 1 to establish non-trivial running stats.
            for step in range(1, bs + 1):
                learner.train_online(step)

            bn_before_batch2 = _snapshot_bn(learner.net)
            bn_layers_checked = len(bn_before_batch2)

            call_order: list[str] = []
            bn_delta_at_eval_start = 0.0
            bn_delta_at_eval_end = 0.0
            bn_delta_after_pre_select = 0.0

            orig_eval = learner.evaluation_online
            orig_pre_sel = learner.pre_active_sample_selection
            orig_sel = learner.active_sample_selection
            orig_tta = learner.test_time_adaptation

            def wrapped_eval(*a, **kw):
                nonlocal bn_delta_at_eval_start, bn_delta_at_eval_end
                call_order.append("evaluation_online")
                bn_delta_at_eval_start = _bn_l2_diff(bn_before_batch2, _snapshot_bn(learner.net))
                res = orig_eval(*a, **kw)
                bn_delta_at_eval_end = _bn_l2_diff(bn_before_batch2, _snapshot_bn(learner.net))
                return res

            def wrapped_pre_sel(*a, **kw):
                nonlocal bn_delta_after_pre_select
                call_order.append("pre_active_sample_selection")
                res = orig_pre_sel(*a, **kw)
                bn_delta_after_pre_select = _bn_l2_diff(bn_before_batch2, _snapshot_bn(learner.net))
                return res

            def wrapped_sel(*a, **kw):
                call_order.append("active_sample_selection")
                return orig_sel(*a, **kw)

            def wrapped_tta(*a, **kw):
                call_order.append("test_time_adaptation")
                return orig_tta(*a, **kw)

            learner.evaluation_online = wrapped_eval
            learner.pre_active_sample_selection = wrapped_pre_sel
            learner.active_sample_selection = wrapped_sel
            learner.test_time_adaptation = wrapped_tta

            for step in range(bs + 1, 2 * bs + 1):
                learner.train_online(step)

            expected_order = [
                "evaluation_online",
                "pre_active_sample_selection",
                "active_sample_selection",
                "test_time_adaptation",
            ]
            bn_delta_at_eval = max(bn_delta_at_eval_start, bn_delta_at_eval_end)
            order_ok = call_order == expected_order
            eval_before_bn_ok = bn_delta_at_eval == 0.0
            bn_updated_after_eval_ok = bn_delta_after_pre_select > 0.0

            return {
                "passed": bool(order_ok and eval_before_bn_ok and bn_updated_after_eval_ok),
                "mode": "live_backend",
                "seed": int(seed),
                "batch_size": bs,
                "bn_layers_checked": int(bn_layers_checked),
                "call_order": call_order,
                "expected_order": expected_order,
                "order_ok": bool(order_ok),
                "bn_delta_at_eval": float(round(bn_delta_at_eval, 8)),
                "bn_delta_after_pre_select": float(round(bn_delta_after_pre_select, 6)),
                "eval_before_bn_update": bool(eval_before_bn_ok),
                "bn_updated_after_eval": bool(bn_updated_after_eval_ok),
                "checked_at": datetime.now(timezone.utc).isoformat(),
            }
    finally:
        conf.args = old_args
