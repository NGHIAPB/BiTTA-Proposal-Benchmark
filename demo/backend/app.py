"""FastAPI SSE server for real-time BiTTA-Proposal vs BiTTA (Original) inference."""

from __future__ import annotations

import asyncio
import json
import threading
from typing import Callable

from fastapi import FastAPI, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse

from .dataset_loader import CORRUPTIONS_15, SUPPORTED_DATASETS, get_valid_domains
from .repro_jobs import repro_job_manager
from .runner import _RUN_LOCK, SUPPORTED_METHODS, get_checkpoint_path, get_device_info, stream_live_run
from .verifier import run_pre_bn_verification, run_selection_verification

app = FastAPI(title="BiTTA-Proposal Live GPU Backend", version="1.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Optional test hook for injecting synthetic image tensors in pytest.
TEST_DATA_LOADER_FN: Callable | None = None
TEST_OVERRIDE_EPOCHS: int | None = None


def _format_sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, separators=(',', ':'))}\n\n"


@app.get("/api/health")
def health():
    dev = get_device_info()
    datasets_info = {}
    for ds_id, meta in SUPPORTED_DATASETS.items():
        if meta["requires_checkpoint"]:
            weights = {str(s): bool(get_checkpoint_path(ds_id, s).exists()) for s in (0, 1, 2)}
        else:
            weights = {"0": True, "1": True, "2": True}
        datasets_info[ds_id] = {
            **meta,
            "valid_domains": get_valid_domains(ds_id),
            "weights_available": weights,
        }

    return {
        "status": "ok",
        **dev,
        "weights_available": datasets_info["cifar100"]["weights_available"],
        "datasets": datasets_info,
        "supported_corruptions": CORRUPTIONS_15,
        "supported_methods": list(SUPPORTED_METHODS),
    }


@app.get("/api/live/stream")
async def live_stream(
    request: Request,
    dataset: str = Query(
        default="cifar100",
        description="cifar100 | tiny_imagenet | imagenet_c | food101 | resisc45 | plantdoc | pathmnist | stanford_cars",
    ),
    corruptions: str = Query(
        default="gaussian_noise,shot_noise,defocus_blur,snow",
        description="Comma-separated list of corruption IDs",
    ),
    samples_per_corruption: int = Query(default=512, ge=64, le=10000),
    methods: str = Query(default="bitta_proposal,bitta_baseline"),
    seed: int = Query(default=0, ge=0, le=2),
    reset_per_corruption: bool = Query(default=False),
):
    if dataset not in SUPPORTED_DATASETS:
        return StreamingResponse(
            iter([_format_sse("error", {"message": f"Invalid dataset: {dataset}"})]),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "Connection": "keep-alive", "X-Accel-Buffering": "no"},
        )

    if SUPPORTED_DATASETS[dataset].get("continuous_only"):
        reset_per_corruption = False

    corr_list = [c.strip() for c in corruptions.split(",") if c.strip()]
    method_list = [m.strip() for m in methods.split(",") if m.strip()]

    valid_domains = get_valid_domains(dataset)
    if not corr_list or any(c not in valid_domains for c in corr_list):
        bad = [c for c in corr_list if c not in valid_domains]
        return StreamingResponse(
            iter([_format_sse("error", {"message": f"Invalid domain(s) for {dataset}: {bad or 'empty'}"})]),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "Connection": "keep-alive", "X-Accel-Buffering": "no"},
        )

    if not method_list or any(m not in SUPPORTED_METHODS for m in method_list):
        bad = [m for m in method_list if m not in SUPPORTED_METHODS]
        return StreamingResponse(
            iter([_format_sse("error", {"message": f"Invalid method(s): {bad or 'empty'}"})]),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "Connection": "keep-alive", "X-Accel-Buffering": "no"},
        )

    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[tuple[str, dict] | None] = asyncio.Queue()
    stop_event = threading.Event()

    def _worker():
        try:
            gen = stream_live_run(
                corruptions=corr_list,
                samples_per_corruption=samples_per_corruption,
                methods=method_list,
                seed=seed,
                reset_per_corruption=reset_per_corruption,
                dataset=dataset,
                data_loader_fn=TEST_DATA_LOADER_FN,
                stop_event=stop_event,
                override_epochs=TEST_OVERRIDE_EPOCHS,
            )
            for evt, payload in gen:
                if stop_event.is_set():
                    break
                fut = asyncio.run_coroutine_threadsafe(queue.put((evt, payload)), loop)
                fut.result(timeout=30)
        finally:
            asyncio.run_coroutine_threadsafe(queue.put(None), loop)

    worker_thread = threading.Thread(target=_worker, daemon=True)
    worker_thread.start()

    async def event_generator():
        idle_ticks = 0
        try:
            while True:
                if await request.is_disconnected():
                    stop_event.set()
                    break
                try:
                    item = await asyncio.wait_for(queue.get(), timeout=0.5)
                except asyncio.TimeoutError:
                    idle_ticks += 1
                    if idle_ticks >= 20:
                        idle_ticks = 0
                        yield ": keepalive\n\n"
                    continue
                idle_ticks = 0
                if item is None:
                    break
                evt, payload = item
                yield _format_sse(evt, payload)
        finally:
            stop_event.set()

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.api_route("/api/verify/selection", methods=["POST", "GET"])
def verify_selection(
    seed: int | None = Query(default=None, ge=0, le=999999),
    corruption: str | None = Query(default=None),
    offset: int | None = Query(default=None, ge=0, le=9500),
    min_batches: int = Query(default=8, ge=1, le=16),
    max_batches: int = Query(default=14, ge=1, le=16),
):
    if not _RUN_LOCK.acquire(blocking=False):
        return JSONResponse(
            status_code=409,
            content={"error": "Another live GPU run is active. Stop it before running verification."},
        )
    try:
        return run_selection_verification(
            seed=seed,
            corruption=corruption,
            offset=offset,
            min_batches=min_batches,
            max_batches=max_batches,
            data_loader_fn=TEST_DATA_LOADER_FN,
            override_epochs=TEST_OVERRIDE_EPOCHS,
        )
    except Exception as exc:
        return JSONResponse(status_code=500, content={"error": f"{type(exc).__name__}: {exc}"})
    finally:
        _RUN_LOCK.release()


@app.api_route("/api/verify/pre-bn", methods=["POST", "GET"])
def verify_pre_bn(
    seed: int | None = Query(default=None, ge=0, le=999999),
    corruption: str | None = Query(default=None),
    offset: int | None = Query(default=None, ge=0, le=9500),
    n_batches: int = Query(default=8, ge=2, le=16),
):
    if not _RUN_LOCK.acquire(blocking=False):
        return JSONResponse(
            status_code=409,
            content={"error": "Another live GPU run is active. Stop it before running verification."},
        )
    try:
        return run_pre_bn_verification(
            seed=seed,
            corruption=corruption,
            offset=offset,
            n_batches=n_batches,
            data_loader_fn=TEST_DATA_LOADER_FN,
        )
    except Exception as exc:
        return JSONResponse(status_code=500, content={"error": f"{type(exc).__name__}: {exc}"})
    finally:
        _RUN_LOCK.release()


def _parse_seeds(seeds_str: str) -> list[int]:
    raw = str(seeds_str or "").strip().lower()
    if raw == "all":
        return [0, 1, 2]
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if not parts:
        raise ValueError("seeds cannot be empty.")
    out: list[int] = []
    for p in parts:
        s = int(p)
        if s not in (0, 1, 2):
            raise ValueError(f"Invalid seed: {s}. Allowed: 0, 1, 2, or all.")
        if s not in out:
            out.append(s)
    return out


@app.post("/api/jobs/repro")
def create_repro_job(
    seeds: str = Query(default="0", description="0 | 1 | 2 | all | comma-separated"),
    samples_per_corruption: int = Query(default=9984, ge=64, le=10000),
):
    try:
        seed_list = _parse_seeds(seeds)
    except ValueError as exc:
        return JSONResponse(status_code=400, content={"error": str(exc)})
    try:
        job = repro_job_manager.start_job(
            seeds=seed_list,
            samples_per_corruption=samples_per_corruption,
            data_loader_fn=TEST_DATA_LOADER_FN,
            override_epochs=TEST_OVERRIDE_EPOCHS,
        )
        return job
    except ValueError as exc:
        return JSONResponse(status_code=400, content={"error": str(exc)})
    except RuntimeError as exc:
        return JSONResponse(status_code=409, content={"error": str(exc)})
    except Exception as exc:
        return JSONResponse(status_code=500, content={"error": f"{type(exc).__name__}: {exc}"})


@app.get("/api/jobs/repro/latest")
def get_latest_repro_job():
    try:
        return {"job": repro_job_manager.get_latest_job()}
    except Exception as exc:
        return JSONResponse(status_code=500, content={"error": f"{type(exc).__name__}: {exc}"})


@app.get("/api/jobs/repro/{job_id}")
def get_repro_job(job_id: str):
    try:
        job = repro_job_manager.get_job(job_id)
        if job is None:
            return JSONResponse(status_code=404, content={"error": f"Job not found: {job_id}"})
        return job
    except Exception as exc:
        return JSONResponse(status_code=500, content={"error": f"{type(exc).__name__}: {exc}"})


@app.post("/api/jobs/repro/{job_id}/cancel")
def cancel_repro_job(job_id: str):
    try:
        job = repro_job_manager.cancel_job(job_id)
        if job is None:
            return JSONResponse(status_code=404, content={"error": f"Job not found: {job_id}"})
        return job
    except Exception as exc:
        return JSONResponse(status_code=500, content={"error": f"{type(exc).__name__}: {exc}"})
