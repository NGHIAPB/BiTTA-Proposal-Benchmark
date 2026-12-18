"""Tests for the Live GPU FastAPI backend (health & SSE real-time BiTTA stream)."""

import json
from pathlib import Path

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


def test_live_stream_sse_real_bitta():
    ckpt = get_checkpoint_path(0)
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
    event_names = [e[0] for e in events]
    assert event_names == ["meta", "batch", "batch", "done"]

    meta = events[0][1]
    assert meta["total_batches"] == 2
    assert meta["total_images"] == 128
    assert meta["corruptions"] == ["gaussian_noise"]
    assert meta["methods"] == ["bitta_proposal", "bitta_baseline"]

    for expected_idx, (_, batch_payload) in enumerate(events[1:3]):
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

    done = events[-1][1]
    assert done["total_batches"] == 2
    assert done["total_images"] == 128
    assert set(done["final_cum_acc"].keys()) == {"bitta_proposal", "bitta_baseline"}
