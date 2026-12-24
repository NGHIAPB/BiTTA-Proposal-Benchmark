"""Persistent background job manager for Criterion 2B (CIFAR-100-C Continuous reproduction).

Jobs run in a detached daemon thread independent of any HTTP/SSE connection so
temporary network drops, browser reloads, or closing the web UI do not abort a
multi-hour 3-seed run. State is atomically persisted as JSON under
``BITTA_JOBS_DIR`` (Google Drive on Colab, ``demo/backend/jobs/`` locally).
"""

from __future__ import annotations

import copy
import json
import os
import secrets
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from .dataset_loader import CORRUPTIONS_15
from .runner import _RUN_LOCK, stream_live_run


def get_jobs_dir() -> Path:
    env_dir = os.environ.get("BITTA_JOBS_DIR", "").strip()
    if env_dir:
        return Path(env_dir)
    return Path(__file__).resolve().parent / "jobs"


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _atomic_write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp_path, path)


def _compute_multi_seed_mean(seed_results: list[dict]) -> dict | None:
    if len(seed_results) < 2:
        return None
    base_vals = [float(r["baseline"]) for r in seed_results if r.get("baseline") is not None]
    prop_vals = [float(r["proposal"]) for r in seed_results if r.get("proposal") is not None]
    return {
        "baseline": round(sum(base_vals) / len(base_vals), 2) if base_vals else None,
        "proposal": round(sum(prop_vals) / len(prop_vals), 2) if prop_vals else None,
    }


class ReproJobManager:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._active_job_id: str | None = None
        self._stop_events: dict[str, threading.Event] = {}
        self._jobs_cache: dict[str, dict] = {}

    def _job_path(self, job_id: str) -> Path:
        safe_id = "".join(ch for ch in str(job_id) if ch.isalnum() or ch in ("_", "-"))
        return get_jobs_dir() / f"{safe_id}.json"

    def _normalize_stale_locked(self, data: dict) -> dict:
        jid = data.get("job_id")
        if data.get("status") == "running" and jid not in self._stop_events:
            data = copy.deepcopy(data)
            data["status"] = "interrupted"
            data["error"] = "Backend đã khởi động lại trong khi job đang chạy."
            data["updated_at"] = _now_iso()
            if data.get("finished_at") is None:
                data["finished_at"] = data["updated_at"]
            try:
                _atomic_write_json(self._job_path(str(jid)), data)
            except Exception:
                pass
        return data

    def _save_locked(self, data: dict) -> None:
        data["updated_at"] = _now_iso()
        self._jobs_cache[data["job_id"]] = copy.deepcopy(data)
        try:
            _atomic_write_json(self._job_path(data["job_id"]), data)
        except Exception:
            # Keep in-memory state intact even if Drive mount has a transient hiccup.
            pass

    def _load_from_disk_locked(self, job_id: str) -> dict | None:
        path = self._job_path(job_id)
        if not path.exists():
            return None
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return None
        if not isinstance(raw, dict) or raw.get("job_id") != job_id:
            return None
        norm = self._normalize_stale_locked(raw)
        self._jobs_cache[job_id] = copy.deepcopy(norm)
        return norm

    def _list_disk_jobs_locked(self) -> list[dict]:
        jobs_dir = get_jobs_dir()
        if not jobs_dir.exists():
            return []
        items: list[dict] = []
        for path in sorted(jobs_dir.glob("repro_*.json"), reverse=True):
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                continue
            if not isinstance(raw, dict) or not raw.get("job_id"):
                continue
            jid = raw["job_id"]
            if jid in self._jobs_cache:
                items.append(copy.deepcopy(self._jobs_cache[jid]))
            else:
                norm = self._normalize_stale_locked(raw)
                self._jobs_cache[jid] = copy.deepcopy(norm)
                items.append(norm)
        return items

    def get_job(self, job_id: str) -> dict | None:
        with self._lock:
            cached = self._jobs_cache.get(job_id)
            if cached is not None:
                return copy.deepcopy(self._normalize_stale_locked(cached))
            loaded = self._load_from_disk_locked(job_id)
            return copy.deepcopy(loaded) if loaded is not None else None

    def get_latest_job(self) -> dict | None:
        with self._lock:
            if self._active_job_id and self._active_job_id in self._jobs_cache:
                return copy.deepcopy(self._jobs_cache[self._active_job_id])

            candidates: dict[str, dict] = {}
            for jid, data in self._jobs_cache.items():
                candidates[jid] = self._normalize_stale_locked(data)
            for data in self._list_disk_jobs_locked():
                candidates[data["job_id"]] = data

            if not candidates:
                return None

            running = [j for j in candidates.values() if j.get("status") == "running"]
            if running:
                running.sort(key=lambda j: j.get("updated_at") or "", reverse=True)
                return copy.deepcopy(running[0])

            all_jobs = sorted(
                candidates.values(),
                key=lambda j: (j.get("updated_at") or "", j.get("started_at") or ""),
                reverse=True,
            )
            return copy.deepcopy(all_jobs[0])

    def cancel_job(self, job_id: str) -> dict | None:
        with self._lock:
            ev = self._stop_events.get(job_id)
            job = self._jobs_cache.get(job_id) or self._load_from_disk_locked(job_id)
            if job is None:
                return None
            if ev is not None:
                ev.set()
                if job.get("status") == "running":
                    job = copy.deepcopy(job)
                    job["status"] = "cancelled"
                    job["finished_at"] = _now_iso()
                    self._save_locked(job)
            return copy.deepcopy(job)

    def start_job(
        self,
        seeds: list[int],
        samples_per_corruption: int,
        data_loader_fn: Callable | None = None,
        override_epochs: int | None = None,
    ) -> dict:
        unique_seeds: list[int] = []
        for s in seeds:
            si = int(s)
            if si not in (0, 1, 2):
                raise ValueError(f"Invalid seed: {si}. Allowed values are 0, 1, 2.")
            if si not in unique_seeds:
                unique_seeds.append(si)
        if not unique_seeds:
            raise ValueError("At least one seed is required.")

        samples = int(samples_per_corruption)
        if samples < 64 or samples > 10000:
            raise ValueError("samples_per_corruption must be between 64 and 10000.")

        with self._lock:
            if self._active_job_id and self._active_job_id in self._stop_events:
                raise RuntimeError("Another background reproduction job is already running.")
            if _RUN_LOCK.locked():
                raise RuntimeError("Another live GPU run is active. Stop it before starting a background job.")

            stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
            job_id = f"repro_{stamp}_{secrets.token_hex(3)}"
            stop_event = threading.Event()
            now = _now_iso()

            job_data = {
                "job_id": job_id,
                "status": "running",
                "dataset": "cifar100",
                "setting": "Continuous Shift",
                "seeds": unique_seeds,
                "samples_per_corruption": samples,
                "corruptions": list(CORRUPTIONS_15),
                "started_at": now,
                "updated_at": now,
                "finished_at": None,
                "error": None,
                "progress": {
                    "seed": unique_seeds[0],
                    "seed_idx": 1,
                    "total_seeds": len(unique_seeds),
                    "processed_images": 0,
                    "total_images": len(CORRUPTIONS_15) * samples,
                    "corruption": CORRUPTIONS_15[0],
                    "baseline": None,
                    "proposal": None,
                },
                "seed_results": [],
                "multi_seed_mean": None,
            }

            self._active_job_id = job_id
            self._stop_events[job_id] = stop_event
            self._save_locked(job_data)

        def _worker() -> None:
            try:
                for seed_idx, seed_val in enumerate(unique_seeds, start=1):
                    if stop_event.is_set():
                        with self._lock:
                            cur = copy.deepcopy(self._jobs_cache[job_id])
                            cur["status"] = "cancelled"
                            cur["finished_at"] = _now_iso()
                            self._save_locked(cur)
                        return

                    with self._lock:
                        cur = copy.deepcopy(self._jobs_cache[job_id])
                        cur["progress"] = {
                            "seed": seed_val,
                            "seed_idx": seed_idx,
                            "total_seeds": len(unique_seeds),
                            "processed_images": 0,
                            "total_images": len(CORRUPTIONS_15) * samples,
                            "corruption": CORRUPTIONS_15[0],
                            "baseline": None,
                            "proposal": None,
                        }
                        self._save_locked(cur)

                    latest_base: float | None = None
                    latest_prop: float | None = None

                    gen = stream_live_run(
                        corruptions=list(CORRUPTIONS_15),
                        samples_per_corruption=samples,
                        methods=["bitta_proposal", "bitta_baseline"],
                        seed=seed_val,
                        reset_per_corruption=False,
                        dataset="cifar100",
                        data_loader_fn=data_loader_fn,
                        stop_event=stop_event,
                        override_epochs=override_epochs,
                    )
                    for evt, payload in gen:
                        if stop_event.is_set():
                            break
                        if evt == "batch":
                            metrics = payload.get("metrics") or {}
                            p_acc = (metrics.get("bitta_proposal") or {}).get("cum_acc")
                            b_acc = (metrics.get("bitta_baseline") or {}).get("cum_acc")
                            if p_acc is not None:
                                latest_prop = float(p_acc)
                            if b_acc is not None:
                                latest_base = float(b_acc)
                            with self._lock:
                                cur = copy.deepcopy(self._jobs_cache[job_id])
                                cur["progress"] = {
                                    "seed": seed_val,
                                    "seed_idx": seed_idx,
                                    "total_seeds": len(unique_seeds),
                                    "processed_images": int(payload.get("images_processed") or 0),
                                    "total_images": int(payload.get("total_images") or (len(CORRUPTIONS_15) * samples)),
                                    "corruption": str(payload.get("corruption") or ""),
                                    "baseline": round(latest_base, 2) if latest_base is not None else None,
                                    "proposal": round(latest_prop, 2) if latest_prop is not None else None,
                                }
                                self._save_locked(cur)
                        elif evt == "done":
                            final_acc = payload.get("final_cum_acc") or {}
                            b_final = final_acc.get("bitta_baseline")
                            p_final = final_acc.get("bitta_proposal")
                            entry = {
                                "seed": seed_val,
                                "baseline": float(b_final) if b_final is not None else latest_base,
                                "proposal": float(p_final) if p_final is not None else latest_prop,
                                "elapsed_s": payload.get("elapsed_s"),
                                "samples_per_corruption": samples,
                                "total_images": int(payload.get("total_images") or (len(CORRUPTIONS_15) * samples)),
                            }
                            with self._lock:
                                cur = copy.deepcopy(self._jobs_cache[job_id])
                                results = [r for r in cur["seed_results"] if r.get("seed") != seed_val]
                                results.append(entry)
                                results.sort(key=lambda r: int(r["seed"]))
                                cur["seed_results"] = results
                                cur["multi_seed_mean"] = _compute_multi_seed_mean(results)
                                self._save_locked(cur)
                        elif evt == "error":
                            with self._lock:
                                cur = copy.deepcopy(self._jobs_cache[job_id])
                                cur["status"] = "failed"
                                cur["error"] = str(payload.get("message") or "Unknown error during live reproduction.")
                                cur["finished_at"] = _now_iso()
                                self._save_locked(cur)
                            return

                    if stop_event.is_set():
                        with self._lock:
                            cur = copy.deepcopy(self._jobs_cache[job_id])
                            cur["status"] = "cancelled"
                            cur["finished_at"] = _now_iso()
                            self._save_locked(cur)
                        return

                with self._lock:
                    cur = copy.deepcopy(self._jobs_cache[job_id])
                    if cur.get("status") == "running":
                        cur["status"] = "completed"
                        cur["finished_at"] = _now_iso()
                        self._save_locked(cur)
            except Exception as exc:
                with self._lock:
                    cur = copy.deepcopy(self._jobs_cache.get(job_id) or {"job_id": job_id})
                    cur["status"] = "failed"
                    cur["error"] = f"{type(exc).__name__}: {exc}"
                    cur["finished_at"] = _now_iso()
                    self._save_locked(cur)
            finally:
                with self._lock:
                    self._stop_events.pop(job_id, None)
                    if self._active_job_id == job_id:
                        self._active_job_id = None

        thread = threading.Thread(target=_worker, name=f"repro-job-{job_id}", daemon=True)
        thread.start()
        return copy.deepcopy(job_data)


repro_job_manager = ReproJobManager()
