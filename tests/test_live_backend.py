"""Tests for the Live GPU FastAPI backend (health & SSE real-time BiTTA stream)."""

import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

import demo.backend.app as backend_app
from demo.backend.runner import get_checkpoint_path


def _parse_sse_events(raw_text: str) -> list[tuple[str, dict]]:
    events = []
    for block in raw_text.strip().split("\n\n"):
        if not block.strip():
            continue
        ev_name = None
        data_lines = []
        for line in block.splitlines():
            if line.startswith("event:"):
                ev_name = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                data_lines.append(line.split(":", 1)[1].strip())
        if ev_name is not None and data_lines:
            events.append((ev_name, json.loads("\n".join(data_lines))))
    return events


def test_health_endpoint():
    client = TestClient(backend_app.app)
    res = client.get("/api/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert "device" in body
    assert isinstance(body["cuda_available"], bool)
    assert isinstance(body["weights_available"], dict)
    assert len(body["supported_corruptions"]) == 15
    assert set(body["supported_methods"]) == {"bitta_proposal", "bitta_baseline"}
    assert set(body["datasets"].keys()) == {
        "cifar100",
        "tiny_imagenet",
        "imagenet_c",
        "food101",
        "resisc45",
        "plantdoc",
        "pathmnist",
        "stanford_cars",
    }
    assert body["datasets"]["imagenet_c"]["num_classes"] == 1000
    assert body["datasets"]["imagenet_c"]["requires_checkpoint"] is False
    assert body["datasets"]["cifar100"]["continuous_only"] is False
    assert body["datasets"]["tiny_imagenet"]["continuous_only"] is False
    assert body["datasets"]["imagenet_c"]["continuous_only"] is False
    for app_ds in ("food101", "resisc45", "plantdoc", "pathmnist", "stanford_cars"):
        assert body["datasets"][app_ds]["continuous_only"] is True
    assert body["datasets"]["plantdoc"]["num_classes"] == 28
    assert body["datasets"]["plantdoc"]["valid_domains"] == ["field_natural"]
    assert body["datasets"]["pathmnist"]["num_classes"] == 9
    assert body["datasets"]["stanford_cars"]["num_classes"] == 196


def test_live_stream_sse_real_bitta():
    ckpt = get_checkpoint_path("cifar100", 0)
    if not ckpt.exists():
        pytest.skip(f"Pretrained CIFAR-100 checkpoint not found: {ckpt}")

    def fake_loader(corruption: str, n_samples: int, seed: int):
        rng = np.random.default_rng(seed + 123)
        imgs = rng.integers(0, 256, size=(n_samples, 32, 32, 3), dtype=np.uint8)
        labels = rng.integers(0, 100, size=(n_samples,), dtype=np.int64)
        return imgs, labels

    backend_app.TEST_DATA_LOADER_FN = fake_loader
    try:
        client = TestClient(backend_app.app)
        with client.stream(
            "GET",
            "/api/live/stream",
            params={
                "dataset": "cifar100",
                "corruptions": "gaussian_noise",
                "samples_per_corruption": 128,
                "methods": "bitta_proposal,bitta_baseline",
                "seed": 0,
                "reset_per_corruption": "false",
            },
        ) as res:
            assert res.status_code == 200
            raw_text = "".join(res.iter_text())
    finally:
        backend_app.TEST_DATA_LOADER_FN = None

    events = _parse_sse_events(raw_text)
    core_events = [e for e in events if e[0] != "log"]
    log_events = [e for e in events if e[0] == "log"]
    assert [e[0] for e in core_events] == ["meta", "batch", "batch", "done"]
    log_phases = {e[1]["phase"] for e in log_events}
    assert {"init", "model", "data", "adapt", "done"}.issubset(log_phases)

    meta = core_events[0][1]
    assert meta["dataset"] == "cifar100"
    assert meta["num_classes"] == 100
    assert meta["total_batches"] == 2
    assert meta["total_images"] == 128
    assert meta["corruptions"] == ["gaussian_noise"]
    assert meta["methods"] == ["bitta_proposal", "bitta_baseline"]

    for expected_idx, (_, batch_payload) in enumerate(core_events[1:3]):
        assert batch_payload["batch_idx"] == expected_idx
        assert batch_payload["corruption"] == "gaussian_noise"
        assert batch_payload["images_processed"] == (expected_idx + 1) * 64
        for mid in ("bitta_proposal", "bitta_baseline"):
            m = batch_payload["metrics"][mid]
            assert 0.0 <= m["cum_acc"] <= 100.0
            assert 0.0 <= m["batch_acc"] <= 100.0
            qs = batch_payload["queried_samples"][mid]
            assert len(qs) == 3
            for q in qs:
                assert q["img_b64"].startswith("data:image/webp;base64,")
                assert isinstance(q["is_correct"], bool)
                assert isinstance(q["gt_name"], str) and q["gt_name"]
                assert isinstance(q["pred_name"], str) and q["pred_name"]

        prop_m = batch_payload["metrics"]["bitta_proposal"]
        assert prop_m["platt_n_pairs"] == (expected_idx + 1) * 3
        assert prop_m["platt_fitted"] is False
        assert batch_payload["metrics"]["bitta_baseline"]["platt_a"] is None

    done = core_events[-1][1]
    assert done["total_batches"] == 2
    assert done["total_images"] == 128
    assert set(done["final_cum_acc"].keys()) == {"bitta_proposal", "bitta_baseline"}


def test_live_stream_sse_imagenet_c_1000_classes():
    def fake_imagenet_loader(corruption: str, n_samples: int, seed: int):
        rng = np.random.default_rng(seed + 456)
        imgs = rng.integers(0, 256, size=(n_samples, 224, 224, 3), dtype=np.uint8)
        labels = rng.integers(0, 1000, size=(n_samples,), dtype=np.int64)
        return imgs, labels

    backend_app.TEST_DATA_LOADER_FN = fake_imagenet_loader
    backend_app.TEST_OVERRIDE_EPOCHS = 1
    try:
        client = TestClient(backend_app.app)
        with client.stream(
            "GET",
            "/api/live/stream",
            params={
                "dataset": "imagenet_c",
                "corruptions": "gaussian_noise",
                "samples_per_corruption": 64,
                "methods": "bitta_proposal,bitta_baseline",
                "seed": 0,
                "reset_per_corruption": "false",
            },
        ) as res:
            assert res.status_code == 200
            raw_text = "".join(res.iter_text())
    finally:
        backend_app.TEST_DATA_LOADER_FN = None
        backend_app.TEST_OVERRIDE_EPOCHS = None

    events = _parse_sse_events(raw_text)
    core_events = [e for e in events if e[0] != "log"]
    log_events = [e for e in events if e[0] == "log"]
    assert [e[0] for e in core_events] == ["meta", "batch", "done"]
    assert {"init", "model", "data", "adapt", "done"}.issubset({e[1]["phase"] for e in log_events})

    meta = core_events[0][1]
    assert meta["dataset"] == "imagenet_c"
    assert meta["num_classes"] == 1000
    assert meta["img_size"] == 224
    assert meta["total_batches"] == 1

    batch_payload = core_events[1][1]
    assert batch_payload["images_processed"] == 64
    for mid in ("bitta_proposal", "bitta_baseline"):
        qs = batch_payload["queried_samples"][mid]
        assert len(qs) == 3
        for q in qs:
            assert q["img_b64"].startswith("data:image/webp;base64,")
            assert 0 <= q["gt_idx"] < 1000
            assert 0 <= q["pred_idx"] < 1000
            assert isinstance(q["gt_name"], str) and len(q["gt_name"]) > 0
            assert isinstance(q["pred_name"], str) and len(q["pred_name"]) > 0
            assert "conf" in q and (q["conf"] is None or (0.0 <= q["conf"] <= 1.0))
            assert q["selection_rule"] in ("mc_conf", "mc_conf_warmup", "info_max")


def test_imagenet_c_parquet_loader_stratified_and_cached(tmp_path, monkeypatch):
    import io

    import pyarrow as pa
    import pyarrow.parquet as pq
    from PIL import Image

    import demo.backend.dataset_loader as dl

    def _make_row_group_table(start_label: int, count: int) -> pa.Table:
        img_structs = []
        labels = []
        for idx in range(count):
            lbl = start_label + idx
            arr = np.full((64, 64, 3), (lbl * 13) % 256, dtype=np.uint8)
            buf = io.BytesIO()
            Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
            img_structs.append({"bytes": buf.getvalue(), "path": f"{lbl}.png"})
            labels.append(lbl)
        image_type = pa.struct([("bytes", pa.binary()), ("path", pa.string())])
        return pa.table(
            {
                "image": pa.array(img_structs, type=image_type),
                "label": pa.array(labels, type=pa.int64()),
            }
        )

    fake_pq = tmp_path / "zoom_blur_s5.parquet"
    t0 = _make_row_group_table(0, 20)
    t1 = _make_row_group_table(20, 20)
    with pq.ParquetWriter(fake_pq, t0.schema) as writer:
        writer.write_table(t0)
        writer.write_table(t1)

    download_calls = {"count": 0}

    def fake_hf_hub_download(**kwargs):
        download_calls["count"] += 1
        assert kwargs["filename"] == "data/zoom_blur/severity_5/data-00000.parquet"
        return str(fake_pq)

    monkeypatch.setattr(dl, "hf_hub_download", fake_hf_hub_download)

    imgs1, lbls1 = dl.load_imagenet_c_corruption("zoom_blur", n_samples=16, seed=0, cache_dir=tmp_path)
    assert imgs1.shape == (16, 224, 224, 3)
    assert imgs1.dtype == np.uint8
    assert lbls1.shape == (16,)
    assert lbls1.dtype == np.int64
    assert np.any(lbls1 < 20) and np.any(lbls1 >= 20)
    assert len(np.unique(lbls1)) == 16
    assert download_calls["count"] == 1

    imgs2, lbls2 = dl.load_imagenet_c_corruption("zoom_blur", n_samples=16, seed=0, cache_dir=tmp_path)
    assert download_calls["count"] == 1
    assert np.array_equal(imgs1, imgs2)
    assert np.array_equal(lbls1, lbls2)


def test_extract_scalar_label_handles_list_and_array():
    from demo.backend.dataset_loader import _extract_scalar_label

    assert _extract_scalar_label(8) == 8
    assert _extract_scalar_label([8]) == 8
    assert _extract_scalar_label(np.array([8])) == 8


def test_verify_selection_and_pre_bn_endpoints():
    from fastapi.testclient import TestClient

    import conf
    import demo.backend.app as app_mod

    def fake_cifar100_loader(corruption: str, n_samples: int, seed: int):
        rng = np.random.default_rng(int(seed))
        imgs = rng.integers(0, 256, size=(n_samples, 32, 32, 3), dtype=np.uint8)
        labels = rng.integers(0, 100, size=(n_samples,), dtype=np.int64)
        return imgs, labels

    old_args = conf.args
    old_loader = app_mod.TEST_DATA_LOADER_FN
    old_epochs = app_mod.TEST_OVERRIDE_EPOCHS
    client = TestClient(app_mod.app)
    try:
        # Simulate fresh GPU backend start where conf.args is still None
        conf.args = None
        app_mod.TEST_DATA_LOADER_FN = fake_cifar100_loader
        app_mod.TEST_OVERRIDE_EPOCHS = 1

        # Selection verification: 2 calls without seed should randomize seed and pass with WebP thumbs
        sel_r1 = client.post("/api/verify/selection?min_batches=1&max_batches=1")
        assert sel_r1.status_code == 200
        j1 = sel_r1.json()
        sel_r2 = client.get("/api/verify/selection?min_batches=1&max_batches=1")
        assert sel_r2.status_code == 200
        j2 = sel_r2.json()

        assert j1["seed"] != j2["seed"]
        for j in (j1, j2):
            assert j["passed"] is True
            assert j["dataset"] == "cifar100"
            assert len(j["pre_calibration"]["samples"]) == 64
            assert len(j["post_calibration"]["samples"]) == 64
            assert len(j["pre_calibration"]["selected_thumbs"]) == 3
            assert len(j["post_calibration"]["selected_thumbs"]) == 3
            for thumb in j["pre_calibration"]["selected_thumbs"] + j["post_calibration"]["selected_thumbs"]:
                assert thumb["img_b64"].startswith("data:image/webp;base64,")

        # Pre-BN verification: 2 calls without seed should randomize seed and pass on every batch
        bn_r1 = client.post("/api/verify/pre-bn?n_batches=2")
        assert bn_r1.status_code == 200
        b1 = bn_r1.json()
        bn_r2 = client.get("/api/verify/pre-bn?n_batches=2")
        assert bn_r2.status_code == 200
        b2 = bn_r2.json()

        assert b1["seed"] != b2["seed"]
        for b in (b1, b2):
            assert b["passed"] is True
            assert len(b["batches"]) == 2
            for item in b["batches"]:
                assert item["bn_delta_at_eval"] == 0.0
                assert item["bn_delta_after_pre_select"] > 0.0
    finally:
        app_mod.TEST_DATA_LOADER_FN = old_loader
        app_mod.TEST_OVERRIDE_EPOCHS = old_epochs
        conf.args = old_args


def test_corruptions_all_15_valid():
    from demo.backend.corruptions import apply_corruption
    from demo.backend.dataset_loader import CORRUPTIONS_15

    rng = np.random.default_rng(0)
    sample = rng.integers(0, 256, size=(224, 224, 3), dtype=np.uint8)
    for c in CORRUPTIONS_15:
        out = apply_corruption(sample, c, np.random.default_rng(42))
        assert out.shape == (224, 224, 3)
        assert out.dtype == np.uint8


def test_live_stream_sse_plantdoc_natural_shift(tmp_path, monkeypatch):
    import sys
    from pathlib import Path

    import torch
    import torch.nn as nn

    repo_root = Path(__file__).resolve().parents[1]
    src_dir = repo_root / "src"
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))

    from models.ResNet import ResNetDropout18
    import demo.backend.runner as runner_mod

    net = ResNetDropout18()
    net.fc = nn.Linear(net.fc.in_features, 28)
    ckpt_path = tmp_path / "cp_last_0.pth.tar"
    torch.save({k: v.detach().cpu() for k, v in net.state_dict().items()}, ckpt_path)

    orig_get_ckpt = runner_mod.get_checkpoint_path

    def fake_get_ckpt(dataset: str, seed: int):
        if dataset == "plantdoc":
            return ckpt_path
        return orig_get_ckpt(dataset, seed)

    def fake_plantdoc_loader(corruption: str, n_samples: int, seed: int):
        assert corruption == "field_natural"
        rng = np.random.default_rng(seed + 789)
        imgs = rng.integers(0, 256, size=(n_samples, 224, 224, 3), dtype=np.uint8)
        labels = rng.integers(0, 28, size=(n_samples,), dtype=np.int64)
        return imgs, labels

    monkeypatch.setattr(runner_mod, "get_checkpoint_path", fake_get_ckpt)
    backend_app.TEST_DATA_LOADER_FN = fake_plantdoc_loader
    backend_app.TEST_OVERRIDE_EPOCHS = 1
    try:
        client = TestClient(backend_app.app)
        with client.stream(
            "GET",
            "/api/live/stream",
            params={
                "dataset": "plantdoc",
                "corruptions": "field_natural",
                "samples_per_corruption": 64,
                "methods": "bitta_proposal,bitta_baseline",
                "seed": 0,
                "reset_per_corruption": "true",
            },
        ) as res:
            assert res.status_code == 200
            raw_text = "".join(res.iter_text())
    finally:
        backend_app.TEST_DATA_LOADER_FN = None
        backend_app.TEST_OVERRIDE_EPOCHS = None

    events = _parse_sse_events(raw_text)
    core_events = [e for e in events if e[0] != "log"]
    log_events = [e for e in events if e[0] == "log"]
    assert [e[0] for e in core_events] == ["meta", "batch", "done"]
    assert {"init", "model", "data", "adapt", "done"}.issubset({e[1]["phase"] for e in log_events})
    meta = core_events[0][1]
    assert meta["dataset"] == "plantdoc"
    assert meta["num_classes"] == 28
    assert meta["reset_per_corruption"] is False
    assert meta["setting"] == "Continuous Shift"
    assert meta["corruptions"] == ["field_natural"]
    batch_payload = core_events[1][1]
    assert batch_payload["corruption"] == "field_natural"
    for mid in ("bitta_proposal", "bitta_baseline"):
        qs = batch_payload["queried_samples"][mid]
        assert len(qs) == 3
        for q in qs:
            assert 0 <= q["gt_idx"] < 28
            assert isinstance(q["gt_name"], str) and len(q["gt_name"]) > 0


def test_stream_live_run_emits_structured_log_phases():
    import demo.backend.runner as runner_mod

    # Fast synthetic error-free check on invalid inputs -> no crash; full phase check uses real runner with fake loader
    def fake_loader(corruption: str, n_samples: int, seed: int):
        rng = np.random.default_rng(seed + 11)
        imgs = rng.integers(0, 256, size=(n_samples, 224, 224, 3), dtype=np.uint8)
        labels = rng.integers(0, 1000, size=(n_samples,), dtype=np.int64)
        return imgs, labels

    events = list(
        runner_mod.stream_live_run(
            corruptions=["gaussian_noise"],
            samples_per_corruption=64,
            methods=("bitta_proposal", "bitta_baseline"),
            seed=0,
            reset_per_corruption=False,
            dataset="imagenet_c",
            data_loader_fn=fake_loader,
            override_epochs=1,
        )
    )
    log_events = [payload for ev, payload in events if ev == "log"]
    assert len(log_events) >= 6
    phases = {entry["phase"] for entry in log_events}
    assert {"init", "model", "data", "adapt", "done"}.issubset(phases)
    for entry in log_events:
        assert "ts" in entry and entry["ts"]
        assert entry["level"] in {"info", "load", "batch", "ok", "err"}
        assert isinstance(entry["message"], str) and entry["message"]


def test_repro_background_job_lifecycle_persistence_and_cancel(tmp_path, monkeypatch):
    import time

    from fastapi.testclient import TestClient

    import demo.backend.app as app_mod
    from demo.backend.repro_jobs import repro_job_manager

    monkeypatch.setenv("BITTA_JOBS_DIR", str(tmp_path))

    def fake_stream_live_run(**kwargs):
        yield ("batch", {
            "corruption": "gaussian_noise",
            "images_processed": 64,
            "total_images": 960,
            "metrics": {
                "bitta_baseline": {"cum_acc": 62.5},
                "bitta_proposal": {"cum_acc": 64.0},
            },
        })
        time.sleep(0.05)
        yield ("done", {
            "elapsed_s": 0.1,
            "total_images": 960,
            "final_cum_acc": {"bitta_baseline": 62.71, "bitta_proposal": 64.16},
        })

    monkeypatch.setattr("demo.backend.repro_jobs.stream_live_run", fake_stream_live_run)

    with repro_job_manager._lock:
        repro_job_manager._jobs_cache.clear()
        repro_job_manager._active_job_id = None
        repro_job_manager._stop_events.clear()

    client = TestClient(app_mod.app)
    res = client.post("/api/jobs/repro?seeds=0&samples_per_corruption=64")
    assert res.status_code == 200
    job = res.json()
    job_id = job["job_id"]
    assert job["status"] == "running"

    # Poll until completed
    final_job = None
    for _ in range(50):
        poll = client.get(f"/api/jobs/repro/{job_id}")
        assert poll.status_code == 200
        final_job = poll.json()
        if final_job["status"] == "completed":
            break
        time.sleep(0.05)

    assert final_job is not None and final_job["status"] == "completed"
    assert len(final_job["seed_results"]) == 1
    assert final_job["seed_results"][0]["baseline"] == 62.71
    assert final_job["seed_results"][0]["proposal"] == 64.16

    # Persisted on disk & survives cache clear
    job_file = tmp_path / f"{job_id}.json"
    assert job_file.exists()
    with repro_job_manager._lock:
        repro_job_manager._jobs_cache.clear()
    latest = client.get("/api/jobs/repro/latest")
    assert latest.status_code == 200
    assert latest.json()["job"]["job_id"] == job_id
    assert latest.json()["job"]["status"] == "completed"

    # Verify stale "running" job on disk is normalized to "interrupted"
    stale_id = "repro_stale_test"
    stale_file = tmp_path / f"{stale_id}.json"
    stale_file.write_text(
        '{"job_id":"repro_stale_test","status":"running","seeds":[0],"seed_results":[],"updated_at":"2026-12-24T00:00:00+00:00"}',
        encoding="utf-8",
    )
    stale = client.get(f"/api/jobs/repro/{stale_id}")
    assert stale.status_code == 200
    assert stale.json()["status"] == "interrupted"

    # Unknown job returns 404
    assert client.get("/api/jobs/repro/does_not_exist").status_code == 404
