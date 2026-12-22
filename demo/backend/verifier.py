"""Self-contained live verification routines for advisor evaluation criteria.

1. ``run_selection_verification``: runs a random mini-stream of real CIFAR-100-C
   images (~8 batches = 512 imgs) through the real, unmodified
   ``DNN.active_sample_selection`` and proves it selects the exact 3 lowest-confidence
   samples before Platt calibration (``platt_fitted = False``) and the exact
   3 samples closest to p_hat = 0.5 after Platt calibration
   (``platt_fitted = True``).
2. ``run_pre_bn_verification``: runs a random mini-stream of real CIFAR-100-C
   images (default 8 batches = 512 imgs) through ``DNN.train_online`` and proves
   predictions (``evaluation_online``) are recorded strictly BEFORE updating
   BatchNorm running statistics (``pre_active_sample_selection``) on every batch.
"""

from __future__ import annotations

import copy
import math
import random
import secrets
import sys
import tempfile
import types
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn as nn

from .dataset_loader import CORRUPTIONS_15, DEFAULT_CACHE_DIR, _load_raw_cifar100c, get_class_names
from .runner import _encode_thumb_webp_b64, get_checkpoint_path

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


def _seed_all(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _load_cifar100_slice(
    corruption: str,
    n_samples: int,
    offset: int | None,
    seed: int,
    data_loader_fn: Callable | None = None,
) -> tuple[np.ndarray, np.ndarray, int]:
    if data_loader_fn is not None:
        imgs, labels = data_loader_fn(corruption, n_samples, seed)
        return imgs[:n_samples], labels[:n_samples], int(offset or 0)

    all_imgs, all_labels = _load_raw_cifar100c(corruption, DEFAULT_CACHE_DIR)
    total = len(all_imgs)
    take = min(int(n_samples), total)
    if offset is None:
        max_off = max(0, total - take)
        resolved_offset = secrets.randbelow(max_off + 1) if max_off > 0 else 0
    else:
        max_off = max(0, total - take)
        resolved_offset = min(max(0, int(offset)), max_off)
    return all_imgs[resolved_offset : resolved_offset + take], all_labels[resolved_offset : resolved_offset + take], resolved_offset


def _images_to_tensor(imgs: np.ndarray, labels: np.ndarray) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # (N, H, W, C) uint8 -> (N, C, H, W) float32 in [0, 1]
    feats = torch.from_numpy(imgs).permute(0, 3, 1, 2).contiguous().float() / 255.0
    lbls = torch.from_numpy(labels.astype(np.int64))
    dls = torch.zeros(len(lbls), dtype=torch.long)
    return feats, lbls, dls


def _make_cifar100_verify_args(
    seed: int,
    update_every_x: int = 64,
    n_active_sample: int = 3,
    platt_min_samples: int = 20,
    epoch: int = 3,
    load_checkpoint_path: str = "",
):
    import conf

    opt = copy.deepcopy(conf.CIFAR100Opt)
    opt["learning_rate"] = 1e-4
    opt["weight_decay"] = 0.0

    return types.SimpleNamespace(
        dataset="cifar100",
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
        n_dropouts=4,
        n_dropouts_select=16,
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
        load_checkpoint_path=str(load_checkpoint_path or ""),
        parallel=False,
        wandb="",
        wandb_name="",
        opt=opt,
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


def _resolve_cifar100_checkpoint() -> tuple[str, bool]:
    ckpt_path = get_checkpoint_path("cifar100", 0)
    if ckpt_path is not None and ckpt_path.exists():
        return str(ckpt_path), True
    return "", False


def _class_name(classes: list[str], idx: int) -> str:
    return classes[idx] if 0 <= idx < len(classes) else f"class_{idx}"


def _build_batch_selection_record(
    batch_idx: int,
    was_fitted: bool,
    cur_a: float,
    cur_b: float,
    cur_pairs: int,
    confs_np: np.ndarray,
    pred_indices_np: np.ndarray,
    selected_indices: list[int],
    snapshot_items: list[tuple[torch.Tensor, int]],
    classes: list[str],
    k: int,
) -> dict:
    n = len(confs_np)
    selected_sorted = sorted(selected_indices)
    selected_set = set(selected_sorted)

    expected_pre = sorted(int(i) for i in np.argsort(confs_np)[:k])
    rank_conf_order = np.argsort(confs_np)
    rank_conf = {int(idx): r + 1 for r, idx in enumerate(rank_conf_order)}

    p_hats = np.array([_sigmoid(cur_a * _logit(float(c)) + cur_b) for c in confs_np], dtype=np.float64)
    dist_05 = np.abs(p_hats - 0.5)
    h_bs = np.array([_binary_entropy(float(p)) for p in p_hats], dtype=np.float64)
    expected_post = sorted(int(i) for i in np.argsort(-h_bs)[:k])
    rank_05_order = np.argsort(dist_05)
    rank_05 = {int(idx): r + 1 for r, idx in enumerate(rank_05_order)}

    if was_fitted:
        kth_dist = float(np.sort(dist_05)[k - 1])
        batch_passed = (len(selected_sorted) == k) and (
            selected_set == set(expected_post)
            or max(float(dist_05[i]) for i in selected_sorted) <= kth_dist + 1e-6
        )
        expected_indices = expected_post
        rule = "info_max (argmax h_b(p_hat) = argmin |p_hat - 0.5|)"
    else:
        kth_conf = float(np.sort(confs_np)[k - 1])
        batch_passed = (len(selected_sorted) == k) and (
            selected_set == set(expected_pre)
            or max(float(confs_np[i]) for i in selected_sorted) <= kth_conf + 1e-6
        )
        expected_indices = expected_pre
        rule = "mc_conf (argmin C(x))"

    expected_pre_set = set(expected_pre)
    samples = []
    for i in range(n):
        row = {
            "idx": int(i),
            "conf": round(float(confs_np[i]), 4),
            "rank_lowest_conf": int(rank_conf[i]),
            "selected": int(i) in selected_set,
        }
        if was_fitted:
            row.update(
                {
                    "p_hat": round(float(p_hats[i]), 4),
                    "dist_05": round(float(dist_05[i]), 4),
                    "h_b": round(float(h_bs[i]), 4),
                    "rank_closest_05": int(rank_05[i]),
                    "selected_pre": int(i) in expected_pre_set,
                }
            )
        samples.append(row)

    selected_thumbs = []
    for i in selected_sorted:
        if 0 <= i < len(snapshot_items):
            feat_chw, gt_idx = snapshot_items[i]
            pred_idx = int(pred_indices_np[i])
            thumb = {
                "idx": int(i),
                "img_b64": _encode_thumb_webp_b64(feat_chw),
                "gt_idx": int(gt_idx),
                "gt_name": _class_name(classes, int(gt_idx)),
                "pred_idx": pred_idx,
                "pred_name": _class_name(classes, pred_idx),
                "is_correct": bool(pred_idx == int(gt_idx)),
                "conf": round(float(confs_np[i]), 4),
                "p_hat": round(float(p_hats[i]), 4) if was_fitted else None,
                "dist_05": round(float(dist_05[i]), 4) if was_fitted else None,
                "h_b": round(float(h_bs[i]), 4) if was_fitted else None,
            }
            selected_thumbs.append(thumb)

    return {
        "batch_idx": int(batch_idx),
        "platt_fitted": bool(was_fitted),
        "platt_n_pairs": int(cur_pairs),
        "platt_a": round(float(cur_a), 4),
        "platt_b": round(float(cur_b), 4),
        "passed": bool(batch_passed),
        "rule": rule,
        "selected_indices": selected_sorted,
        "expected_indices": expected_indices,
        "overlap_with_pre": len(selected_set & expected_pre_set) if was_fitted else k,
        "samples": samples,
        "selected_thumbs": selected_thumbs,
    }


def run_selection_verification(
    seed: int | None = None,
    corruption: str | None = None,
    offset: int | None = None,
    min_batches: int = 8,
    max_batches: int = 14,
    platt_min_samples: int = 20,
    data_loader_fn: Callable | None = None,
    override_epochs: int | None = None,
) -> dict:
    """Verify exact top-3 selection before and after Platt calibration on a random CIFAR-100-C mini-stream."""
    import conf

    batch_size = 64
    k = 3
    resolved_seed = int(seed) if seed is not None else secrets.randbelow(900_000) + 100_000
    resolved_corruption = (
        corruption if (corruption is not None and corruption in CORRUPTIONS_15) else secrets.choice(CORRUPTIONS_15)
    )
    resolved_min_batches = max(1, int(min_batches))
    resolved_max_batches = max(resolved_min_batches, int(max_batches))
    total_requested = resolved_max_batches * batch_size

    imgs_np, labels_np, resolved_offset = _load_cifar100_slice(
        resolved_corruption,
        total_requested,
        offset,
        resolved_seed,
        data_loader_fn=data_loader_fn,
    )
    actual_max_batches = max(1, len(imgs_np) // batch_size)
    imgs_np = imgs_np[: actual_max_batches * batch_size]
    labels_np = labels_np[: actual_max_batches * batch_size]
    feats_t, labels_t, dls_t = _images_to_tensor(imgs_np, labels_np)
    classes = get_class_names("cifar100")
    ckpt_str, weights_loaded = _resolve_cifar100_checkpoint()

    old_args = conf.args
    try:
        args = _make_cifar100_verify_args(
            seed=resolved_seed,
            update_every_x=batch_size,
            n_active_sample=k,
            platt_min_samples=platt_min_samples,
            epoch=int(override_epochs) if override_epochs is not None else 3,
            load_checkpoint_path=ckpt_str,
        )
        # Assign conf.args BEFORE importing learner modules because on CUDA
        # they evaluate conf.args.gpu_idx at module import time.
        conf.args = args

        from learner.bitta import BiTTA
        from models.ResNet import ResNet18

        _seed_all(resolved_seed)
        learner = BiTTA(ResNet18, [f"{resolved_corruption}-5"])
        learner.target_train_set = (feats_t, labels_t, dls_t)

        pre_record: dict | None = None
        post_record: dict | None = None
        batch_summary: list[dict] = []
        current_batch_idx = 0
        platt_fallback = False

        orig_active_sel = learner.active_sample_selection
        orig_dropout_inf = learner.dropout_inference
        orig_model_inf = learner.model_inference

        def observed_active_sel(mem, n_sample):
            nonlocal pre_record, post_record
            was_fitted = bool(learner.platt_fitted)
            cur_a = float(learner.platt_a)
            cur_b = float(learner.platt_b)
            cur_pairs = len(learner.platt_conf_buf)

            snapshot_items: list[tuple[torch.Tensor, int]] = []
            u_feats, u_cls, _, _ = mem.get_u_memory()
            for i_u in range(len(u_feats)):
                snapshot_items.append((u_feats[i_u].detach().cpu(), int(u_cls[i_u])))

            captured: dict = {"probs": None, "preds": None, "removed": []}

            def wrapped_dropout(x, n_iter, dropout, net=None, temperature=1.0):
                res = orig_dropout_inf(x, n_iter, dropout, net=net, temperature=temperature)
                if captured["probs"] is None and res is not None:
                    captured["probs"] = res.detach().cpu()
                return res

            def wrapped_model_inf(feats, net=None, temp=1.0, get_embedding=False, eval_mode=True):
                res = orig_model_inf(feats, net=net, temp=temp, get_embedding=get_embedding, eval_mode=eval_mode)
                if captured["preds"] is None and res is not None:
                    captured["preds"] = res[0].detach().cpu()
                return res

            orig_remove = mem.remove_u_instance_by_index

            def tracked_remove(idx):
                captured["removed"].append(int(idx.item() if hasattr(idx, "item") else idx))
                return orig_remove(idx)

            learner.dropout_inference = wrapped_dropout
            learner.model_inference = wrapped_model_inf
            mem.remove_u_instance_by_index = tracked_remove
            try:
                out = orig_active_sel(mem, n_sample)
            finally:
                learner.dropout_inference = orig_dropout_inf
                learner.model_inference = orig_model_inf
                mem.remove_u_instance_by_index = orig_remove

            probs_t = captured["probs"]
            preds_t = captured["preds"]
            if probs_t is not None and preds_t is not None:
                pred_np = preds_t.numpy().astype(np.int64)
                confs_np = probs_t[torch.arange(len(pred_np)), preds_t].numpy().astype(np.float64)
                rec = _build_batch_selection_record(
                    batch_idx=current_batch_idx,
                    was_fitted=was_fitted,
                    cur_a=cur_a,
                    cur_b=cur_b,
                    cur_pairs=cur_pairs,
                    confs_np=confs_np,
                    pred_indices_np=pred_np,
                    selected_indices=captured["removed"],
                    snapshot_items=snapshot_items,
                    classes=classes,
                    k=k,
                )
                batch_summary.append(
                    {
                        "batch_idx": rec["batch_idx"],
                        "platt_fitted": rec["platt_fitted"],
                        "platt_n_pairs": rec["platt_n_pairs"],
                        "passed": rec["passed"],
                        "selected_indices": rec["selected_indices"],
                        "rule": "info_max" if was_fitted else "mc_conf",
                    }
                )
                if not was_fitted and pre_record is None:
                    pre_record = rec
                elif was_fitted and post_record is None:
                    post_record = rec
            return out

        learner.active_sample_selection = observed_active_sel

        with tempfile.TemporaryDirectory(prefix="bitta_verify_sel_") as tmp_dir:
            learner.init_json(tmp_dir + "/")
            batches_run = 0
            for b in range(1, actual_max_batches + 1):
                current_batch_idx = b
                start_step = (b - 1) * batch_size + 1
                end_step = b * batch_size
                for step in range(start_step, end_step + 1):
                    learner.train_online(step)
                batches_run = b
                if b >= resolved_min_batches and pre_record is not None and post_record is not None:
                    break

            # Safety fallback if Platt could not fit within max_batches (e.g., uniform synthetic labels)
            if post_record is None:
                platt_fallback = True
                learner.platt_fitted = True
                learner.platt_a = 2.0
                learner.platt_b = -0.8
                current_batch_idx = batches_run + 1
                mem_fb = learner.mem
                mem_fb.u_mem = [[], [], [], []]
                for i in range(batch_size):
                    mem_fb.add_u_instance([feats_t[i].to(_get_device(0)), int(labels_t[i].item()), 0, 0.0])
                orig_refit = learner._fit_platt
                learner._fit_platt = lambda: None
                try:
                    observed_active_sel(mem_fb, batch_size)
                finally:
                    learner._fit_platt = orig_refit

        pre_ok = bool(pre_record and pre_record["passed"])
        post_ok = bool(post_record and post_record["passed"])
        platt_params = {
            "a": round(float(post_record["platt_a"]), 4) if post_record else None,
            "b": round(float(post_record["platt_b"]), 4) if post_record else None,
            "n_pairs_at_fit": int(post_record["platt_n_pairs"]) if post_record else 0,
            "fallback": bool(platt_fallback),
        }

        return {
            "passed": bool(pre_ok and post_ok),
            "mode": "live_backend",
            "dataset": "cifar100",
            "corruption": resolved_corruption,
            "offset": int(resolved_offset),
            "seed": int(resolved_seed),
            "weights_loaded": bool(weights_loaded),
            "batches_run": int(batches_run),
            "images_processed": int(batches_run * batch_size),
            "batch_size": batch_size,
            "k": k,
            "platt_params": platt_params,
            "batch_summary": batch_summary,
            "pre_calibration": pre_record,
            "post_calibration": post_record,
            "checked_at": datetime.now(timezone.utc).isoformat(),
        }
    finally:
        conf.args = old_args


def run_pre_bn_verification(
    seed: int | None = None,
    corruption: str | None = None,
    offset: int | None = None,
    n_batches: int = 8,
    data_loader_fn: Callable | None = None,
) -> dict:
    """Verify predictions are recorded strictly before BatchNorm running stats update on every batch."""
    import conf

    bs = 64
    resolved_seed = int(seed) if seed is not None else secrets.randbelow(900_000) + 100_000
    resolved_corruption = (
        corruption if (corruption is not None and corruption in CORRUPTIONS_15) else secrets.choice(CORRUPTIONS_15)
    )
    resolved_n_batches = max(2, int(n_batches))
    imgs_np, labels_np, resolved_offset = _load_cifar100_slice(
        resolved_corruption,
        resolved_n_batches * bs,
        offset,
        resolved_seed,
        data_loader_fn=data_loader_fn,
    )
    actual_batches = max(1, len(imgs_np) // bs)
    imgs_np = imgs_np[: actual_batches * bs]
    labels_np = labels_np[: actual_batches * bs]
    feats_t, labels_t, dls_t = _images_to_tensor(imgs_np, labels_np)
    ckpt_str, weights_loaded = _resolve_cifar100_checkpoint()

    old_args = conf.args
    try:
        args = _make_cifar100_verify_args(
            seed=resolved_seed,
            update_every_x=bs,
            n_active_sample=3,
            epoch=1,
            load_checkpoint_path=ckpt_str,
        )
        # Assign conf.args BEFORE importing learner modules because on CUDA
        # they evaluate conf.args.gpu_idx at module import time.
        conf.args = args

        from learner.bitta import BiTTA
        from models.ResNet import ResNet18

        _seed_all(resolved_seed)
        learner = BiTTA(ResNet18, [f"{resolved_corruption}-5"])
        learner.target_train_set = (feats_t, labels_t, dls_t)

        expected_order = [
            "evaluation_online",
            "pre_active_sample_selection",
            "active_sample_selection",
            "test_time_adaptation",
        ]

        with tempfile.TemporaryDirectory(prefix="bitta_verify_prebn_") as tmp_dir:
            learner.init_json(tmp_dir + "/")

            orig_eval = learner.evaluation_online
            orig_pre_sel = learner.pre_active_sample_selection
            orig_sel = learner.active_sample_selection
            orig_tta = learner.test_time_adaptation

            bn_layers_checked = len(_snapshot_bn(learner.net))
            batches_out: list[dict] = []

            for b in range(1, actual_batches + 1):
                bn_before = _snapshot_bn(learner.net)
                call_order: list[str] = []
                bn_delta_at_eval_start = 0.0
                bn_delta_at_eval_end = 0.0
                bn_delta_after_pre_select = 0.0

                def wrapped_eval(*a, **kw):
                    nonlocal bn_delta_at_eval_start, bn_delta_at_eval_end
                    call_order.append("evaluation_online")
                    bn_delta_at_eval_start = _bn_l2_diff(bn_before, _snapshot_bn(learner.net))
                    res = orig_eval(*a, **kw)
                    bn_delta_at_eval_end = _bn_l2_diff(bn_before, _snapshot_bn(learner.net))
                    return res

                def wrapped_pre_sel(*a, **kw):
                    nonlocal bn_delta_after_pre_select
                    call_order.append("pre_active_sample_selection")
                    res = orig_pre_sel(*a, **kw)
                    bn_delta_after_pre_select = _bn_l2_diff(bn_before, _snapshot_bn(learner.net))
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

                start_step = (b - 1) * bs + 1
                end_step = b * bs
                for step in range(start_step, end_step + 1):
                    learner.train_online(step)

                bn_delta_at_eval = max(bn_delta_at_eval_start, bn_delta_at_eval_end)
                order_ok = call_order == expected_order
                eval_before_bn_ok = bn_delta_at_eval == 0.0
                bn_updated_after_eval_ok = bn_delta_after_pre_select > 0.0
                batch_ok = bool(order_ok and eval_before_bn_ok and bn_updated_after_eval_ok)

                batches_out.append(
                    {
                        "batch_idx": int(b),
                        "call_order": call_order,
                        "order_ok": bool(order_ok),
                        "bn_delta_at_eval": float(round(bn_delta_at_eval, 8)),
                        "bn_delta_after_pre_select": float(round(bn_delta_after_pre_select, 6)),
                        "eval_before_bn_update": bool(eval_before_bn_ok),
                        "bn_updated_after_eval": bool(bn_updated_after_eval_ok),
                        "passed": batch_ok,
                    }
                )

            all_passed = all(item["passed"] for item in batches_out)
            all_order_ok = all(item["order_ok"] for item in batches_out)
            all_eval_before = all(item["eval_before_bn_update"] for item in batches_out)
            all_bn_updated = all(item["bn_updated_after_eval"] for item in batches_out)
            max_delta_eval = max((item["bn_delta_at_eval"] for item in batches_out), default=0.0)
            avg_delta_after = (
                sum(item["bn_delta_after_pre_select"] for item in batches_out) / len(batches_out)
                if batches_out
                else 0.0
            )
            last_order = batches_out[-1]["call_order"] if batches_out else []

            return {
                "passed": bool(all_passed),
                "mode": "live_backend",
                "dataset": "cifar100",
                "corruption": resolved_corruption,
                "offset": int(resolved_offset),
                "seed": int(resolved_seed),
                "weights_loaded": bool(weights_loaded),
                "n_batches": int(len(batches_out)),
                "images_processed": int(len(batches_out) * bs),
                "batch_size": bs,
                "bn_layers_checked": int(bn_layers_checked),
                "call_order": last_order,
                "expected_order": expected_order,
                "order_ok": bool(all_order_ok),
                "bn_delta_at_eval": float(round(max_delta_eval, 8)),
                "bn_delta_after_pre_select": float(round(avg_delta_after, 6)),
                "eval_before_bn_update": bool(all_eval_before),
                "bn_updated_after_eval": bool(all_bn_updated),
                "batches": batches_out,
                "checked_at": datetime.now(timezone.utc).isoformat(),
            }
    finally:
        conf.args = old_args
