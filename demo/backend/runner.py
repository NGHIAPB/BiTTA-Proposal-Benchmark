"""Real-time BiTTA-Proposal vs BiTTA (Original) streaming runner for the FastAPI backend."""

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
from pathlib import Path
from typing import Callable, Generator
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

from .dataset_loader import CORRUPTIONS_15, load_cifar100c_corruption

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

SUPPORTED_METHODS = ("bitta_proposal", "bitta_baseline")
BATCH_SIZE = 64

_RUN_LOCK = threading.Lock()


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
    img = Image.fromarray(arr, mode="RGB").resize((64, 64), Image.BILINEAR)
    buf = io.BytesIO()
    img.save(buf, format="WEBP", quality=85)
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


def get_checkpoint_path(seed: int) -> Path:
    return REPO_ROOT / "pretrained_weights" / "cifar100" / f"cp_last_{seed}.pth.tar"


def _build_method_args(method_id: str, seed: int):
    import conf
    import main as src_main

    ckpt = get_checkpoint_path(seed)
    if not ckpt.exists():
        raise FileNotFoundError(f"Missing CIFAR-100 pretrained checkpoint: {ckpt}")

    argv = [
        "main.py",
        "--dataset", "cifar100",
        "--model", "resnet18",
        "--method", "BiTTA",
        "--tgt", "cont",
        "--seed", str(seed),
        "--online",
        "--update_every_x", str(BATCH_SIZE),
        "--memory_size", str(BATCH_SIZE),
        "--memory_type", "ActivePriorityFIFO",
        "--epoch", "3",
        "--lr", "0.0001",
        "--weight_decay", "0.0",
        "--n_dropouts", "4",
        "--dropout_rate", "0.3",
        "--use_learned_stats",
        "--bn_momentum", "0.3",
        "--n_active_sample", "3",
        "--restoration_factor", "0.0",
        "--load_checkpoint_path", str(ckpt),
    ]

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

    opt = copy.deepcopy(conf.CIFAR100Opt)
    opt["learning_rate"] = args.lr
    args.opt = opt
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
            runtime.queried_this_batch.append(
                {
                    "img_b64": _encode_thumb_webp_b64(feat_chw),
                    "gt_idx": gt_i,
                    "gt_name": gt_name,
                    "pred_idx": pred_i,
                    "pred_name": pred_name,
                    "is_correct": is_correct,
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
    data_loader_fn: Callable[[str, int, int], tuple[np.ndarray, np.ndarray]] | None = None,
    stop_event: threading.Event | None = None,
) -> Generator[tuple[str, dict], None, None]:
    """Yield ``(event_name, payload_dict)`` SSE tuples for a live CIFAR-100-C stream."""
    if not corruptions:
        yield ("error", {"message": "At least one corruption must be selected."})
        return

    for c in corruptions:
        if c not in CORRUPTIONS_15:
            yield ("error", {"message": f"Unsupported corruption: {c}"})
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

    if not _RUN_LOCK.acquire(blocking=False):
        yield ("error", {"message": "Another live TTA run is already active on this server. Please stop it or wait."})
        return

    import conf

    tmp_dirs: list[tempfile.TemporaryDirectory] = []
    try:
        # Must set conf.args BEFORE first import of learner.bitta because it reads conf.args.gpu_idx at import time.
        first_args = _build_method_args(selected_methods[0], seed)
        conf.args = first_args

        from learner.bitta import BiTTA
        from models import ResNet

        classes = list(conf.CIFAR100Opt["classes"])
        dev_info = get_device_info()

        runtimes: dict[str, _MethodRuntime] = {}
        for mid in selected_methods:
            _seed_rngs(seed)
            m_args = first_args if mid == selected_methods[0] else _build_method_args(mid, seed)
            conf.args = m_args
            learner = BiTTA(ResNet.ResNet18, corruptions)
            rt = _MethodRuntime(method_id=mid, args=m_args, learner=learner, classes=classes)
            rt.install_query_hook()
            runtimes[mid] = rt

        yield (
            "meta",
            {
                **dev_info,
                "dataset": "CIFAR-100-C (Severity 5)",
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

        loader = data_loader_fn or (lambda c, n, s: load_cifar100c_corruption(c, n, seed=s))
        t_start = time.perf_counter()
        global_batch_idx = 0

        for corr_idx, corr in enumerate(corruptions):
            if stop_event is not None and stop_event.is_set():
                return

            imgs_nhwc, labels_np = loader(corr, n_samples, seed)
            if len(imgs_nhwc) < n_samples:
                n_samples_curr = (len(imgs_nhwc) // BATCH_SIZE) * BATCH_SIZE
            else:
                n_samples_curr = n_samples

            feats_chw = torch.from_numpy(
                np.transpose(imgs_nhwc[:n_samples_curr], (0, 3, 1, 2)).astype(np.float32) / 255.0
            )
            cls_tensor = torch.from_numpy(labels_np[:n_samples_curr].astype(np.int64))
            domain_tensor = torch.zeros(n_samples_curr, dtype=torch.int64)
            target_set = (feats_chw, cls_tensor, domain_tensor)

            for mid, rt in runtimes.items():
                conf.args = rt.args
                if reset_per_corruption and corr_idx > 0:
                    rt.learner.reset()
                tmp_dir = tempfile.TemporaryDirectory(prefix=f"bitta_live_{mid}_")
                tmp_dirs.append(tmp_dir)
                rt.learner.init_json(tmp_dir.name + "/")
                rt.learner.occurred_class = [0 for _ in range(rt.args.opt["num_class"])]
                rt.learner.target_train_set = target_set

            curr_batches = n_samples_curr // BATCH_SIZE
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
                global_batch_idx += 1

        yield (
            "done",
            {
                "total_batches": global_batch_idx,
                "total_images": global_batch_idx * BATCH_SIZE,
                "elapsed_s": round(time.perf_counter() - t_start, 2),
                "final_cum_acc": {
                    mid: round((rt.total_correct / rt.total_seen) * 100.0, 2) if rt.total_seen else 0.0
                    for mid, rt in runtimes.items()
                },
            },
        )
    except Exception as exc:
        yield ("error", {"message": f"{type(exc).__name__}: {exc}"})
    finally:
        for d in tmp_dirs:
            d.cleanup()
        _RUN_LOCK.release()
