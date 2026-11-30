"""Background single-writer book ingestion job queue and Windows thermal plan control."""

from __future__ import annotations

import os
import re
import subprocess
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from rag_manager.config import THERMAL_PROFILES, get_thermal_profile
from rag_manager.connectors.books import RenderImageMode
from rag_manager.ingest.pipeline import IngestCancelledError, ingest_book_file
from rag_manager.service import RagService

KNOWN_POWER_PLANS: dict[str, tuple[str, str]] = {
    "cool": ("a155d885-af23-4c03-8cc7-c8e5ed705b1b", "RAG Cool Embedding (<4 GHz)"),
    "balanced": ("804b15c3-df30-489b-b92f-1a5c1d8b33cb", "RAG Balanced Embedding (<4 GHz)"),
    "atlas": ("11111111-1111-1111-1111-111111111111", "Atlas Power Scheme"),
}

_GUID_RE = re.compile(
    r"([0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12})"
)


def get_power_plan_status() -> dict[str, Any]:
    """Query active Windows power scheme without raising on non-Windows hosts."""
    if os.name != "nt":
        return {"supported": False, "active_guid": None, "active_name": None, "preset": None}
    try:
        out = subprocess.check_output(
            ["powercfg", "/getactivescheme"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=3.0,
        )
        m = _GUID_RE.search(out)
        guid = m.group(1).lower() if m else None
        name_match = re.search(r"\((.+)\)\s*$", out.strip())
        name = name_match.group(1) if name_match else None
        preset = next((k for k, (g, _) in KNOWN_POWER_PLANS.items() if g == guid), None)
        return {
            "supported": True,
            "active_guid": guid,
            "active_name": name,
            "preset": preset,
            "available_presets": {
                k: {"guid": g, "name": label} for k, (g, label) in KNOWN_POWER_PLANS.items()
            },
        }
    except Exception as exc:
        return {
            "supported": False,
            "active_guid": None,
            "active_name": None,
            "preset": None,
            "error": str(exc),
        }


def set_power_plan(preset: str) -> dict[str, Any]:
    """Switch active Windows power scheme strictly to a known whitelisted preset."""
    key = preset.strip().lower()
    if key not in KNOWN_POWER_PLANS:
        raise ValueError(
            f"Unknown power preset '{preset}' (expected: {', '.join(KNOWN_POWER_PLANS)})"
        )
    if os.name != "nt":
        raise RuntimeError("Windows power scheme switching is only supported on Windows")
    guid, _ = KNOWN_POWER_PLANS[key]
    subprocess.check_call(
        ["powercfg", "/setactive", guid],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        timeout=3.0,
    )
    return get_power_plan_status()


@dataclass(slots=True)
class IngestJob:
    """Tracked background embedding task inside IngestJobManager."""

    job_id: str
    file_path: Path
    title: str
    profile: str
    render_images: RenderImageMode
    max_image_pages: int | None
    force: bool
    backfill_images: bool = False
    status: str = "queued"
    current_chunk: int = 0
    total_chunks: int = 0
    current_modality: str = ""
    created_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())
    started_at: float | None = None
    finished_at: float | None = None
    elapsed_seconds: float = 0.0
    eta_seconds: float | None = None
    error: str | None = None
    result: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize job status for JSON API / Web UI polling."""
        return {
            "job_id": self.job_id,
            "file_path": str(self.file_path),
            "title": self.title,
            "profile": self.profile,
            "render_images": self.render_images,
            "max_image_pages": self.max_image_pages,
            "status": self.status,
            "current_chunk": self.current_chunk,
            "total_chunks": self.total_chunks,
            "current_modality": self.current_modality,
            "elapsed_seconds": round(self.elapsed_seconds, 1),
            "eta_seconds": round(self.eta_seconds, 1) if self.eta_seconds is not None else None,
            "error": self.error,
            "result": self.result,
        }


class IngestJobManager:
    """Single-worker queue executing book embeddings sequentially with pause/cancel."""

    def __init__(self, service: RagService) -> None:
        self.service = service
        self._lock = threading.RLock()
        self._cond = threading.Condition(self._lock)
        self._seq: int = 0
        self._queue: deque[IngestJob] = deque()
        self._jobs: dict[str, IngestJob] = {}
        self._history: deque[IngestJob] = deque(maxlen=40)
        self._active: IngestJob | None = None
        self._pause_event = threading.Event()
        self._cancel_event = threading.Event()
        self._wake_event = threading.Event()
        self._stop_worker = threading.Event()
        self._worker: threading.Thread | None = None

    def _notify_listeners(self) -> None:
        with self._lock:
            self._seq += 1
            self._cond.notify_all()

    def current_seq(self) -> int:
        """Return monotonically increasing state sequence number for live SSE updates."""
        with self._lock:
            return self._seq

    def wait_for_update(self, last_seq: int, timeout: float = 15.0) -> tuple[int, dict[str, Any]]:
        """Block until job state changes beyond last_seq or timeout expires."""
        with self._lock:
            if self._seq == last_seq and not self._stop_worker.is_set():
                self._cond.wait_for(
                    lambda: self._seq != last_seq or self._stop_worker.is_set(),
                    timeout=timeout,
                )
            return self._seq, self.status()

    def start(self) -> None:
        """Start the background queue worker thread."""
        with self._lock:
            if self._worker is not None and self._worker.is_alive():
                return
            self._stop_worker.clear()
            self._worker = threading.Thread(
                target=self._run_loop, name="rag-ingest-worker", daemon=True
            )
            self._worker.start()

    def stop(self) -> None:
        """Signal worker shutdown and cancel any active job."""
        with self._lock:
            self._stop_worker.set()
            self._cancel_event.set()
            self._pause_event.clear()
            self._wake_event.set()
            self._seq += 1
            self._cond.notify_all()
        if self._worker is not None and self._worker.is_alive():
            self._worker.join(timeout=2.0)

    def enqueue(
        self,
        file_paths: list[Path],
        *,
        profile: str = "cool",
        render_images: RenderImageMode = "auto",
        max_image_pages: int | None = None,
        force: bool = False,
        backfill_images: bool = False,
    ) -> list[dict[str, Any]]:
        """Validate and append one or more books onto the sequential embedding queue."""
        prof = get_thermal_profile(profile)
        created: list[dict[str, Any]] = []
        with self._lock:
            self.start()
            for raw_path in file_paths:
                resolved = raw_path.resolve()
                if not resolved.is_file():
                    raise FileNotFoundError(f"Book file not found: {resolved}")
                job = IngestJob(
                    job_id=f"job_{uuid.uuid4().hex[:10]}",
                    file_path=resolved,
                    title=resolved.stem.rsplit(" - ", 1)[0].strip(),
                    profile=prof.name,
                    render_images=render_images,
                    max_image_pages=max_image_pages,
                    force=force,
                    backfill_images=backfill_images,
                )
                self._queue.append(job)
                self._jobs[job.job_id] = job
                created.append(job.to_dict())
            self._wake_event.set()
            self._notify_listeners()
        return created

    def pause(self) -> dict[str, Any]:
        """Pause processing after the current micro-batch finishes."""
        with self._lock:
            self._pause_event.set()
            if self._active is not None and self._active.status == "running":
                self._active.status = "paused"
            self._notify_listeners()
            return self.status()

    def resume(self) -> dict[str, Any]:
        """Resume a paused embedding queue."""
        with self._lock:
            self._pause_event.clear()
            if self._active is not None and self._active.status == "paused":
                self._active.status = "running"
            self._wake_event.set()
            self._notify_listeners()
            return self.status()

    def cancel_current(self) -> dict[str, Any]:
        """Cancel the currently active job cleanly without writing partial chunks."""
        with self._lock:
            if self._active is not None:
                self._cancel_event.set()
                self._pause_event.clear()
            self._notify_listeners()
            return self.status()

    def clear_queue(self) -> dict[str, Any]:
        """Remove all queued (not yet started) jobs."""
        with self._lock:
            while self._queue:
                item = self._queue.popleft()
                item.status = "cancelled"
                self._history.appendleft(item)
            self._notify_listeners()
            return self.status()

    def status(self) -> dict[str, Any]:
        """Return active job, pending queue, and recent completed/cancelled jobs."""
        with self._lock:
            if self._active is not None and self._active.started_at is not None:
                self._active.elapsed_seconds = time.perf_counter() - self._active.started_at
            return {
                "ok": True,
                "paused": self._pause_event.is_set(),
                "active": self._active.to_dict() if self._active is not None else None,
                "queued": [j.to_dict() for j in self._queue],
                "history": [j.to_dict() for j in self._history],
                "profiles": {k: v.to_dict() for k, v in THERMAL_PROFILES.items()},
            }

    def _run_loop(self) -> None:
        while not self._stop_worker.is_set():
            job: IngestJob | None = None
            with self._lock:
                if self._queue and not self._pause_event.is_set():
                    job = self._queue.popleft()
                    self._active = job
                    self._cancel_event.clear()
                    job.status = "running"
                    job.started_at = time.perf_counter()
                    self._notify_listeners()

            if job is None:
                self._wake_event.wait(timeout=0.5)
                self._wake_event.clear()
                continue

            self._execute_job(job)

    def _execute_job(self, job: IngestJob) -> None:
        def on_progress(done: int, total: int, modality: str) -> None:
            with self._lock:
                job.current_chunk = done
                job.total_chunks = total
                job.current_modality = modality
                if job.started_at is not None:
                    elapsed = time.perf_counter() - job.started_at
                    job.elapsed_seconds = elapsed
                    if done >= 4 and total > done:
                        rate = elapsed / done
                        job.eta_seconds = max(0.0, rate * (total - done))
                    else:
                        job.eta_seconds = None
                if self._pause_event.is_set() and job.status == "running":
                    job.status = "paused"
                elif not self._pause_event.is_set() and job.status == "paused":
                    job.status = "running"
                self._notify_listeners()

        try:
            with self.service._write_lock:
                res = ingest_book_file(
                    job.file_path,
                    store=self.service.store,
                    embedder=self.service.embedder,
                    cache_dir=self.service.config.cache_dir,
                    render_images=job.render_images,
                    max_image_pages=job.max_image_pages,
                    profile=job.profile,
                    force=job.force,
                    backfill_images=job.backfill_images,
                    progress_cb=on_progress,
                    pause_event=self._pause_event,
                    cancel_event=self._cancel_event,
                )
            with self._lock:
                job.status = "completed"
                job.current_chunk = job.total_chunks or res.total_chunks
                job.total_chunks = job.total_chunks or res.total_chunks
                job.eta_seconds = 0.0
                job.result = res.to_dict()
        except IngestCancelledError:
            with self._lock:
                job.status = "cancelled"
                job.error = "Cancelled by user"
        except Exception as exc:
            with self._lock:
                job.status = "failed"
                job.error = str(exc)
        finally:
            with self._lock:
                if job.started_at is not None:
                    job.elapsed_seconds = time.perf_counter() - job.started_at
                job.finished_at = time.perf_counter()
                self._history.appendleft(job)
                self._active = None
                self._cancel_event.clear()
                self._notify_listeners()
