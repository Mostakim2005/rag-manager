"""Opt-out Server Manager dependency auto-wake helpers for RAG Manager."""

from __future__ import annotations

import contextlib
import os
import shutil
import subprocess
import time

import httpx

from rag_manager.config import load_ecosystem_secrets

DEFAULT_SERVER_MANAGER_URL = "http://127.0.0.1:8790"
DEFAULT_IDLE_TIMEOUT_SECONDS = 900.0


def get_idle_timeout_seconds() -> float:
    """Return idle auto-sleep timeout in seconds (0 disables; off by default in pytest)."""
    raw = os.environ.get("RAG_MANAGER_IDLE_TIMEOUT_SECONDS", "").strip()
    if raw:
        try:
            return max(0.0, float(raw))
        except ValueError:
            return DEFAULT_IDLE_TIMEOUT_SECONDS
    if os.environ.get("PYTEST_CURRENT_TEST"):
        return 0.0
    return DEFAULT_IDLE_TIMEOUT_SECONDS


def is_auto_wake_enabled() -> bool:
    """Return True unless disabled by env or running inside pytest."""
    raw = os.environ.get("RAG_MANAGER_AUTO_WAKE", "").strip().lower()
    if raw in {"0", "false", "no", "off"}:
        return False
    if raw in {"1", "true", "yes", "on"}:
        return True
    return not bool(os.environ.get("PYTEST_CURRENT_TEST"))


def _probe_ok(probe_url: str, client: httpx.Client | None = None) -> bool:
    try:
        if client is not None:
            resp = client.get(probe_url, timeout=0.6)
        else:
            resp = httpx.get(probe_url, timeout=0.6)
        return resp.status_code < 500
    except httpx.HTTPError:
        return False


def ensure_service_via_server_manager(
    service_id: str,
    probe_url: str,
    *,
    server_manager_url: str = DEFAULT_SERVER_MANAGER_URL,
    timeout_seconds: float = 12.0,
    poll_interval: float = 0.3,
    token: str | None = None,
    http_client: httpx.Client | None = None,
) -> bool:
    """Ensure a local ecosystem service is running via Server Manager (:8790) or CLI fallback."""
    if _probe_ok(probe_url, http_client):
        return True

    sm_url = server_manager_url.rstrip("/")
    resolved_token = (
        token if token is not None else load_ecosystem_secrets().get("serverManager", "")
    )
    headers = {"Authorization": f"Bearer {resolved_token}"} if resolved_token else {}

    started_via_http = False
    try:
        start_url = f"{sm_url}/api/v1/services/{service_id}/start"
        if http_client is not None:
            resp = http_client.post(start_url, headers=headers, timeout=3.0)
        else:
            resp = httpx.post(start_url, headers=headers, timeout=3.0)
        started_via_http = 200 <= resp.status_code < 300
    except httpx.HTTPError:
        started_via_http = False

    if not started_via_http and http_client is None:
        exe = shutil.which("server-manager")
        if exe:
            with contextlib.suppress(OSError, subprocess.SubprocessError):
                subprocess.run(
                    [exe, "start", service_id, "--json"],
                    capture_output=True,
                    text=True,
                    timeout=5.0,
                    check=False,
                )

    deadline = time.monotonic() + max(0.2, timeout_seconds)
    while time.monotonic() < deadline:
        if _probe_ok(probe_url, http_client):
            return True
        time.sleep(max(0.05, poll_interval))
    return _probe_ok(probe_url, http_client)


def ensure_ollama_running(
    base_url: str = "http://127.0.0.1:11434",
    *,
    server_manager_url: str = DEFAULT_SERVER_MANAGER_URL,
    timeout_seconds: float = 12.0,
) -> bool:
    """Ensure local Ollama (reg-ollama) is reachable before failing embed requests."""
    probe_url = f"{base_url.rstrip('/')}/api/tags"
    return ensure_service_via_server_manager(
        "reg-ollama",
        probe_url,
        server_manager_url=server_manager_url,
        timeout_seconds=timeout_seconds,
    )


def stop_service_via_server_manager(
    service_id: str,
    *,
    server_manager_url: str = DEFAULT_SERVER_MANAGER_URL,
    token: str | None = None,
    http_client: httpx.Client | None = None,
) -> bool:
    """Best-effort stop of a local service via Server Manager (:8790) or CLI fallback."""
    sm_url = server_manager_url.rstrip("/")
    resolved_token = (
        token if token is not None else load_ecosystem_secrets().get("serverManager", "")
    )
    headers = {"Authorization": f"Bearer {resolved_token}"} if resolved_token else {}

    try:
        stop_url = f"{sm_url}/api/v1/services/{service_id}/stop"
        if http_client is not None:
            resp = http_client.post(stop_url, headers=headers, timeout=3.0)
        else:
            resp = httpx.post(stop_url, headers=headers, timeout=3.0)
        if 200 <= resp.status_code < 300:
            return True
    except httpx.HTTPError:
        pass

    if http_client is None:
        exe = shutil.which("server-manager")
        if exe:
            with contextlib.suppress(OSError, subprocess.SubprocessError):
                proc = subprocess.run(
                    [exe, "stop", service_id, "--json"],
                    capture_output=True,
                    text=True,
                    timeout=5.0,
                    check=False,
                )
                return proc.returncode == 0
    return False
