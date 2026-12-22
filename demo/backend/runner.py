"""Real-time BiTTA-Proposal vs BiTTA (Original) streaming runner for CIFAR-100-C, Tiny-ImageNet-C, and ImageNet-C."""

from __future__ import annotations

import base64
import copy
import io
import random
import sys
import tempfile
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Generator
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .dataset_loader import (
    SUPPORTED_DATASETS,
    get_class_names,
    get_valid_domains,
    load_corruption_samples,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

SUPPORTED_METHODS = ("bitta_proposal", "bitta_baseline")
BATCH_SIZE = 64

_RUN_LOCK = threading.Lock()


def _make_log(level: str, phase: str, message: str, **extra) -> tuple[str, dict]:
    payload = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "level": level,
        "phase": phase,
        "message": message,
        **extra,
    }
    return ("log", payload)


def _seed_rngs(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _encode_thumb_webp_b64(feat_chw: torch.Tensor) -> str:
    """Convert a normalized (3, H, W) tensor in [0, 1] into a data-URI WebP thumbnail."""
    arr = feat_chw.detach().cpu().numpy()
    arr = np.transpose(arr, (1, 2, 0))
    arr = np.clip(arr * 255.0, 0.0, 255.0).round().astype(np.uint8)
    thumb_size = 96 if arr.shape[0] >= 128 else 64
    img = Image.fromarray(arr, mode="RGB").resize((thumb_size, thumb_size), Image.BILINEAR)
    buf = io.BytesIO()
    img.save(buf, format="WEBP", quality=82)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/webp;base64,{b64}"


def get_device_info() -> dict:
    cuda_ok = torch.cuda.is_available()
    gpu_name = torch.cuda.get_device_name(0) if cuda_ok else None
    return {
        "device": f"cuda:0 ({gpu_name})" if cuda_ok else "cpu",
        "cuda_available": cuda_ok,
        "gpu_name": gpu_name,
    }


def get_checkpoint_path(dataset: str, seed: int) -> Path | None:
    if dataset == "cifar100":
        return REPO_ROOT / "pretrained_weights" / "cifar100" / f"cp_last_{seed}.pth.tar"
    if dataset == "tiny_imagenet":
        return REPO_ROOT / "pretrained_weights" / "tiny-imagenet" / f"cp_last_{seed}.pth.tar"
    if dataset == "food101":
        return REPO_ROOT / "pretrained_weights" / "food101" / f"cp_last_{seed}.pth.tar"
    if dataset == "resisc45":
        return REPO_ROOT / "pretrained_weights" / "resisc45" / f"cp_last_{seed}.pth.tar"
    if dataset == "plantdoc":
        return REPO_ROOT / "pretrained_weights" / "plantvillage" / f"cp_last_{seed}.pth.tar"
    if dataset == "pathmnist":
        return REPO_ROOT / "pretrained_weights" / "pathmnist" / f"cp_last_{seed}.pth.tar"
    if dataset == "stanford_cars":
        return REPO_ROOT / "pretrained_weights" / "stanford_cars" / f"cp_last_{seed}.pth.tar"
    if dataset == "imagenet_c":
        return None
    raise ValueError(f"Unsupported dataset: {dataset}")


def _build_method_args(dataset: str, method_id: str, seed: int):
    import conf
    import main as src_main

    if dataset not in SUPPORTED_DATASETS:
        raise ValueError(f"Unsupported dataset: {dataset}")

    ckpt = get_checkpoint_path(dataset, seed)
    if ckpt is not None and not ckpt.exists():
        raise FileNotFoundError(f"Missing pretrained checkpoint for {dataset}: {ckpt}")

    if dataset == "cifar100":
        src_dataset = "cifar100"
        model_name = "resnet18"
        epoch = "3"
        lr = "0.0001"
        dropout_rate = "0.3"
        n_dropouts = "4"
        restoration_factor = "0.0"
        base_opt = copy.deepcopy(conf.CIFAR100Opt)
    elif dataset == "tiny_imagenet":
        src_dataset = "tiny-imagenet"
        model_name = "resnet18_pretrained"
        epoch = "5"
        lr = "0.00005"
        dropout_rate = "0.1"
        n_dropouts = "2"
        restoration_factor = "0.01"
        base_opt = copy.deepcopy(conf.TINYIMAGENET_C)
    elif dataset in ("food101", "resisc45", "plantdoc", "pathmnist", "stanford_cars"):
        src_dataset = "tiny-imagenet"
        model_name = "resnet18_pretrained"
        epoch = "5"
        lr = "0.00005"
        dropout_rate = "0.1"
        n_dropouts = "2"
        restoration_factor = "0.01"
        base_opt = copy.deepcopy(conf.TINYIMAGENET_C)
        base_opt["num_class"] = SUPPORTED_DATASETS[dataset]["num_classes"]
        base_opt["img_size"] = 224
    else:  # imagenet_c
        src_dataset = "imagenet"
        model_name = "resnet18_pretrained"
        epoch = "5"
        lr = "0.00005"
        dropout_rate = "0.1"
        n_dropouts = "2"
        restoration_factor = "0.01"
        base_opt = copy.deepcopy(conf.IMAGENET_R)
        base_opt["name"] = "imagenet"
        base_opt["num_class"] = 1000
        base_opt["classes"] = get_class_names("imagenet_c")

    argv = [
        "main.py",
        "--dataset", src_dataset,
        "--model", model_name,
        "--method", "BiTTA",
        "--tgt", "cont",
        "--seed", str(seed),
        "--online",
        "--update_every_x", str(BATCH_SIZE),
        "--memory_size", str(BATCH_SIZE),
        "--memory_type", "ActivePriorityFIFO",
        "--epoch", epoch,
        "--lr", lr,
        "--weight_decay", "0.0",
        "--n_dropouts", n_dropouts,
        "--dropout_rate", dropout_rate,
        "--use_learned_stats",
        "--bn_momentum", "0.3",
        "--n_active_sample", "3",
        "--restoration_factor", restoration_factor,
    ]
    if ckpt is not None:
        argv.extend(["--load_checkpoint_path", str(ckpt)])

    if method_id == "bitta_proposal":
        argv.extend([
            "--sample_selection", "info_max",
            "--n_dropouts_select", "16",
            "--platt_min_samples", "20",
            "--platt_buffer_size", "300",
            "--platt_refit_every", "1",
        ])
    elif method_id == "bitta_baseline":
        argv.extend([
            "--sample_selection", "mc_conf",
            "--n_dropouts_select", "-1",
        ])
    else:
        raise ValueError(f"Unsupported method_id: {method_id}")

    with patch.object(sys, "argv", argv):
        args = src_main.parse_arguments(argv[1:])

    base_opt["learning_rate"] = args.lr
    args.opt = base_opt
    return args


@dataclass
class _MethodRuntime:
    method_id: str
    args: object
    learner: object
    classes: list[str]
    queried_this_batch: list[dict] = field(default_factory=list)
    total_correct: int = 0
    total_seen: int = 0

    def install_query_hook(self) -> None:
        orig_add_correct = self.learner.mem.add_correct_instance
        orig_add_wrong = self.learner.mem.add_wrong_instance
        runtime = self

        def _record(data, is_correct: bool):
            feat_chw, pred_idx, gt_idx, _ = data
            pred_i = int(pred_idx)
            gt_i = int(gt_idx)
            pred_name = runtime.classes[pred_i] if 0 <= pred_i < len(runtime.classes) else str(pred_i)
            gt_name = runtime.classes[gt_i] if 0 <= gt_i < len(runtime.classes) else str(gt_i)

            conf_val = None
            if len(runtime.learner.platt_conf_buf) > 0:
                conf_val = float(runtime.learner.platt_conf_buf[-1])

            p_hat_val = None
            h_b_val = None
            is_fitted = False
            if runtime.method_id == "bitta_proposal":
                is_fitted = bool(runtime.learner.platt_fitted)
                selection_rule = "info_max" if is_fitted else "mc_conf_warmup"
                if conf_val is not None and is_fitted:
                    c_clamped = min(max(conf_val, 1e-6), 1.0 - 1e-6)
                    z = float(np.log(c_clamped / (1.0 - c_clamped)))
                    logit_cal = float(runtime.learner.platt_a) * z + float(runtime.learner.platt_b)
                    p_hat = 1.0 / (1.0 + float(np.exp(-np.clip(logit_cal, -40.0, 40.0))))
                    p_clamped = min(max(p_hat, 1e-6), 1.0 - 1e-6)
                    h_b = -(p_clamped * float(np.log(p_clamped)) + (1.0 - p_clamped) * float(np.log(1.0 - p_clamped)))
                    p_hat_val = round(p_hat, 4)
                    h_b_val = round(h_b, 4)
            else:
                selection_rule = "mc_conf"

            runtime.queried_this_batch.append(
                {
                    "img_b64": _encode_thumb_webp_b64(feat_chw),
                    "gt_idx": gt_i,
                    "gt_name": gt_name,
                    "pred_idx": pred_i,
                    "pred_name": pred_name,
                    "is_correct": is_correct,
                    "conf": round(conf_val, 4) if conf_val is not None else None,
                    "p_hat": p_hat_val,
                    "h_b": h_b_val,
                    "platt_fitted": is_fitted,
                    "selection_rule": selection_rule,
                }
            )

        def wrapped_add_correct(data):
            _record(data, True)
            return orig_add_correct(data)

        def wrapped_add_wrong(data):
            _record(data, False)
            return orig_add_wrong(data)

        self.learner.mem.add_correct_instance = wrapped_add_correct
        self.learner.mem.add_wrong_instance = wrapped_add_wrong


def stream_live_run(
    corruptions: list[str],
    samples_per_corruption: int = 512,
    methods: list[str] | None = None,
    seed: int = 0,
    reset_per_corruption: bool = False,
    dataset: str = "cifar100",
    data_loader_fn: Callable[[str, int, int], tuple[np.ndarray, np.ndarray]] | None = None,
    stop_event: threading.Event | None = None,
    override_epochs: int | None = None,
) -> Generator[tuple[str, dict], None, None]:
    """Yield ``(event_name, payload_dict)`` SSE tuples for a live stream."""
    if dataset not in SUPPORTED_DATASETS:
        yield ("error", {"message": f"Unsupported dataset: {dataset}"})
        return

    if not corruptions:
        yield ("error", {"message": "At least one corruption must be selected."})
        return

    valid_domains = get_valid_domains(dataset)
    for c in corruptions:
        if c not in valid_domains:
            yield ("error", {"message": f"Unsupported domain '{c}' for dataset '{dataset}'."})
            return

    selected_methods = list(methods) if methods else list(SUPPORTED_METHODS)
    for m in selected_methods:
        if m not in SUPPORTED_METHODS:
            yield ("error", {"message": f"Unsupported method: {m}"})
            return

    n_samples = max(BATCH_SIZE, min(10000, (int(samples_per_corruption) // BATCH_SIZE) * BATCH_SIZE))
    batches_per_corr = n_samples // BATCH_SIZE
    total_batches = batches_per_corr * len(corruptions)
    total_images = total_batches * BATCH_SIZE
    ds_meta = SUPPORTED_DATASETS[dataset]
    if ds_meta.get("continuous_only"):
        reset_per_corruption = False

    if not _RUN_LOCK.acquire(blocking=False):
        yield ("error", {"message": "Another live TTA run is already active on this server. Please stop it or wait."})
        return

    import conf

    tmp_dirs: list[tempfile.TemporaryDirectory] = []
    try:
        setting_label = "Fully TTA" if reset_per_corruption else "Continuous Shift"
        yield _make_log(
            "info",
            "init",
            f"Initializing live run: dataset={ds_meta['name']} | setting={setting_label} | seed={seed} | "
            f"domains={len(corruptions)} | samples/domain={n_samples} | total_batches={total_batches}",
            dataset=dataset,
            seed=int(seed),
            total_batches=total_batches,
        )

        first_args = _build_method_args(dataset, selected_methods[0], seed)
        if override_epochs is not None:
            first_args.epoch = int(override_epochs)
        conf.args = first_args

        import torchvision
        from learner.bitta import BiTTA
        from models import ResNet

        classes = get_class_names(dataset)
        dev_info = get_device_info()
        device_label = dev_info.get("gpu_name") or dev_info.get("device") or "cpu"
        model_cls = torchvision.models.resnet18 if first_args.model == "resnet18_pretrained" else ResNet.ResNet18

        runtimes: dict[str, _MethodRuntime] = {}
        for mid in selected_methods:
            _seed_rngs(seed)
            m_args = first_args if mid == selected_methods[0] else _build_method_args(dataset, mid, seed)
            if override_epochs is not None:
                m_args.epoch = int(override_epochs)
            conf.args = m_args
            ckpt_label = (
                Path(m_args.load_checkpoint_path).name
                if getattr(m_args, "load_checkpoint_path", None)
                else "IMAGENET1K_V1"
            )
            yield _make_log(
                "load",
                "model",
                f"Loading model for {mid} (weights={ckpt_label}, device={device_label})...",
                method=mid,
            )
            m_t0 = time.perf_counter()
            learner = BiTTA(model_cls, corruptions)
            rt = _MethodRuntime(method_id=mid, args=m_args, learner=learner, classes=classes)
            rt.install_query_hook()
            runtimes[mid] = rt
            yield _make_log(
                "ok",
                "model",
                f"Model ready for {mid} ({ckpt_label} on {device_label}) in {time.perf_counter() - m_t0:.2f}s",
                method=mid,
            )

        ds_display_name = (
            f"{ds_meta['name']} (Natural Field Shift)"
            if ds_meta.get("shift_mode") == "natural"
            else f"{ds_meta['name']} (Severity 5)"
        )

        yield (
            "meta",
            {
                **dev_info,
                "dataset": dataset,
                "dataset_name": ds_display_name,
                "num_classes": ds_meta["num_classes"],
                "img_size": ds_meta["img_size"],
                "seed": int(seed),
                "reset_per_corruption": bool(reset_per_corruption),
                "setting": "Fully TTA" if reset_per_corruption else "Continuous Shift",
                "corruptions": corruptions,
                "methods": selected_methods,
                "samples_per_corruption": n_samples,
                "batches_per_corruption": batches_per_corr,
                "total_batches": total_batches,
                "total_images": total_images,
                "batch_size": BATCH_SIZE,
            },
        )

        loader = data_loader_fn or (lambda c, n, s: load_corruption_samples(dataset, c, n, seed=s))
        target_hw = ds_meta["img_size"]
        t_start = time.perf_counter()
        global_batch_idx = 0

        for corr_idx, corr in enumerate(corruptions):
            if stop_event is not None and stop_event.is_set():
                return

            yield _make_log(
                "load",
                "data",
                f"Loading domain {corr_idx + 1}/{len(corruptions)}: {corr} ({n_samples} samples, seed={seed})...",
                corruption=corr,
                corruption_idx=corr_idx,
            )
            d_t0 = time.perf_counter()
            imgs_nhwc, labels_np = loader(corr, n_samples, seed)
            n_samples_curr = min(n_samples, (len(imgs_nhwc) // BATCH_SIZE) * BATCH_SIZE)

            feats_chw = torch.from_numpy(
                np.transpose(imgs_nhwc[:n_samples_curr], (0, 3, 1, 2)).astype(np.float32) / 255.0
            )
            if feats_chw.shape[-2] != target_hw or feats_chw.shape[-1] != target_hw:
                feats_chw = F.interpolate(feats_chw, size=(target_hw, target_hw), mode="bilinear", align_corners=False)

            cls_tensor = torch.from_numpy(labels_np[:n_samples_curr].astype(np.int64))
            domain_tensor = torch.zeros(n_samples_curr, dtype=torch.int64)
            target_set = (feats_chw, cls_tensor, domain_tensor)
            curr_batches = n_samples_curr // BATCH_SIZE

            yield _make_log(
                "ok",
                "data",
                f"Domain {corr} ready: {n_samples_curr} imgs ({curr_batches} batches, {target_hw}x{target_hw}) in {time.perf_counter() - d_t0:.2f}s",
                corruption=corr,
                corruption_idx=corr_idx,
            )

            if reset_per_corruption and corr_idx > 0:
                yield _make_log(
                    "info",
                    "adapt",
                    f"Fully TTA reset: restoring model & Platt buffer before domain {corr}",
                    corruption=corr,
                )

            for mid, rt in runtimes.items():
                conf.args = rt.args
                if reset_per_corruption and corr_idx > 0:
                    rt.learner.reset()
                tmp_dir = tempfile.TemporaryDirectory(prefix=f"bitta_live_{mid}_")
                tmp_dirs.append(tmp_dir)
                rt.learner.init_json(tmp_dir.name + "/")
                rt.learner.occurred_class = [0 for _ in range(rt.args.opt["num_class"])]
                rt.learner.target_train_set = target_set

            domain_correct: dict[str, int] = {mid: 0 for mid in runtimes}
            domain_seen: dict[str, int] = {mid: 0 for mid in runtimes}
            for local_b in range(curr_batches):
                if stop_event is not None and stop_event.is_set():
                    return

                b_t0 = time.perf_counter()
                start_sample = local_b * BATCH_SIZE + 1
                end_sample = (local_b + 1) * BATCH_SIZE

                batch_metrics: dict[str, dict] = {}
                queried_samples: dict[str, list[dict]] = {}

                for mid, rt in runtimes.items():
                    conf.args = rt.args
                    rt.queried_this_batch.clear()

                    for sample_idx in range(start_sample, end_sample + 1):
                        rt.learner.train_online(sample_idx)

                    last_batch_acc = float(rt.learner.json_eval["current_accuracy"][-1])
                    batch_gts = rt.learner.json_eval["gt"][-BATCH_SIZE:]
                    batch_preds = rt.learner.json_eval["pred"][-BATCH_SIZE:]
                    batch_correct = sum(1 for g, p in zip(batch_gts, batch_preds) if g == p)
                    domain_correct[mid] += batch_correct
                    domain_seen[mid] += len(batch_gts)
                    rt.total_correct += batch_correct
                    rt.total_seen += len(batch_gts)
                    cum_acc = (rt.total_correct / rt.total_seen) * 100.0 if rt.total_seen else 0.0

                    ja = rt.learner.json_active
                    n_corr_mem = int(ja["num_correct_mem"][-1]) if ja["num_correct_mem"] else 0
                    n_wrong_mem = int(ja["num_wrong_mem"][-1]) if ja["num_wrong_mem"] else 0

                    if mid == "bitta_proposal":
                        platt_a = float(rt.learner.platt_a)
                        platt_b = float(rt.learner.platt_b)
                        platt_fitted = bool(rt.learner.platt_fitted)
                        platt_n_pairs = len(rt.learner.platt_conf_buf)
                        sel_mean_conf = float(ja["sel_mean_conf"][-1]) if ja["sel_mean_conf"] else None
                    else:
                        platt_a = None
                        platt_b = None
                        platt_fitted = None
                        platt_n_pairs = None
                        sel_mean_conf = None

                    batch_metrics[mid] = {
                        "cum_acc": round(cum_acc, 2),
                        "batch_acc": round(last_batch_acc, 2),
                        "num_correct_mem": n_corr_mem,
                        "num_wrong_mem": n_wrong_mem,
                        "platt_a": round(platt_a, 4) if platt_a is not None else None,
                        "platt_b": round(platt_b, 4) if platt_b is not None else None,
                        "platt_fitted": platt_fitted,
                        "platt_n_pairs": platt_n_pairs,
                        "sel_mean_conf": round(sel_mean_conf, 4) if sel_mean_conf is not None else None,
                    }
                    queried_samples[mid] = list(rt.queried_this_batch)

                b_elapsed_ms = (time.perf_counter() - b_t0) * 1000.0
                total_elapsed_s = time.perf_counter() - t_start
                images_processed = (global_batch_idx + 1) * BATCH_SIZE

                yield (
                    "batch",
                    {
                        "batch_idx": global_batch_idx,
                        "local_batch_idx": local_b,
                        "total_batches": total_batches,
                        "corruption": corr,
                        "corruption_idx": corr_idx,
                        "images_processed": images_processed,
                        "total_images": total_images,
                        "batch_time_ms": round(b_elapsed_ms, 1),
                        "elapsed_s": round(total_elapsed_s, 2),
                        "metrics": batch_metrics,
                        "queried_samples": queried_samples,
                    },
                )

                prop_m = batch_metrics.get("bitta_proposal")
                base_m = batch_metrics.get("bitta_baseline")
                parts = [f"Batch {global_batch_idx + 1}/{total_batches} [{corr}] {b_elapsed_ms:.0f}ms"]
                if prop_m:
                    parts.append(f"Proposal={prop_m['cum_acc']:.2f}%")
                if base_m:
                    parts.append(f"Orig={base_m['cum_acc']:.2f}%")
                if prop_m and base_m:
                    parts.append(f"Δ={prop_m['cum_acc'] - base_m['cum_acc']:+.2f}%")
                if prop_m:
                    p_state = "Active" if prop_m["platt_fitted"] else "Warmup"
                    parts.append(f"Platt={p_state}({prop_m['platt_n_pairs']}/300)")
                yield _make_log("batch", "adapt", " | ".join(parts), corruption=corr, batch_idx=global_batch_idx)
                global_batch_idx += 1

            dom_parts = [f"Finished domain {corr} ({n_samples_curr} imgs)"]
            for mid in ("bitta_proposal", "bitta_baseline"):
                if mid in domain_seen and domain_seen[mid]:
                    d_acc = (domain_correct[mid] / domain_seen[mid]) * 100.0
                    lbl = "Proposal" if mid == "bitta_proposal" else "Orig"
                    dom_parts.append(f"{lbl}={d_acc:.2f}%")
            yield _make_log("ok", "adapt", " | ".join(dom_parts), corruption=corr, corruption_idx=corr_idx)

        total_elapsed = round(time.perf_counter() - t_start, 2)
        final_cum_acc = {
            mid: round((rt.total_correct / rt.total_seen) * 100.0, 2) if rt.total_seen else 0.0
            for mid, rt in runtimes.items()
        }
        yield _make_log(
            "ok",
            "done",
            f"Run completed in {total_elapsed:.2f}s ({global_batch_idx * BATCH_SIZE} imgs) | "
            + " | ".join(f"{'Proposal' if k == 'bitta_proposal' else 'Orig'}={v:.2f}%" for k, v in final_cum_acc.items()),
            elapsed_s=total_elapsed,
        )
        yield (
            "done",
            {
                "total_batches": global_batch_idx,
                "total_images": global_batch_idx * BATCH_SIZE,
                "elapsed_s": total_elapsed,
                "final_cum_acc": final_cum_acc,
            },
        )
    except Exception as exc:
        err_msg = f"{type(exc).__name__}: {exc}"
        yield _make_log("err", "error", err_msg)
        yield ("error", {"message": err_msg})
    finally:
        for d in tmp_dirs:
            d.cleanup()
        _RUN_LOCK.release()
