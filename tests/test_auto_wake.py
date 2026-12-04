"""Tests for Server Manager dependency auto-wake and Ollama embedder retry."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from rag_manager.auto_wake import (
    ensure_service_via_server_manager,
    get_idle_timeout_seconds,
    is_auto_wake_enabled,
    stop_service_via_server_manager,
)
from rag_manager.config import RagConfig
from rag_manager.db import IndexStore
from rag_manager.embedder import OllamaMultimodalClient, OllamaUnavailableError
from rag_manager.server import create_app
from rag_manager.service import RagService


def test_auto_wake_disabled_by_default_under_pytest(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("RAG_MANAGER_AUTO_WAKE", raising=False)
    assert is_auto_wake_enabled() is False

    monkeypatch.setenv("RAG_MANAGER_AUTO_WAKE", "1")
    assert is_auto_wake_enabled() is True

    monkeypatch.setenv("RAG_MANAGER_AUTO_WAKE", "0")
    assert is_auto_wake_enabled() is False


def test_ensure_service_via_server_manager_starts_and_polls() -> None:
    state = {"running": False, "start_calls": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            if state["running"]:
                return httpx.Response(200, json={"models": []})
            raise httpx.ConnectError("offline", request=request)
        if request.url.path == "/api/v1/services/reg-ollama/start":
            assert request.headers.get("authorization") == "Bearer test-sm-tok"
            state["start_calls"] += 1
            state["running"] = True
            return httpx.Response(200, json={"status": {"state": "running"}})
        return httpx.Response(404)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        ok = ensure_service_via_server_manager(
            "reg-ollama",
            "http://127.0.0.1:11434/api/tags",
            server_manager_url="http://127.0.0.1:8790",
            timeout_seconds=1.0,
            poll_interval=0.01,
            token="test-sm-tok",
            http_client=client,
        )

    assert ok is True
    assert state["start_calls"] == 1


def test_embedder_auto_wakes_and_retries_once() -> None:
    state = {"online": False, "woke": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/embed":
            if not state["online"]:
                raise httpx.ConnectError("connection refused", request=request)
            payload = json.loads(request.content.decode("utf-8"))
            assert payload["model"] == "embeddinggemma-2:440m"
            return httpx.Response(200, json={"embeddings": [[0.25, 0.75]]})
        return httpx.Response(404)

    def wake() -> bool:
        state["woke"] += 1
        state["online"] = True
        return True

    http_client = httpx.Client(
        base_url="http://127.0.0.1:11434",
        transport=httpx.MockTransport(handler),
    )
    embedder = OllamaMultimodalClient(delay_ms=0, client=http_client, wake_callback=wake)
    vec = embedder.embed_text("hello circuit", is_query=True)
    assert vec == [0.25, 0.75]
    assert state["woke"] == 1


def test_embedder_respects_wake_cooldown_on_failure() -> None:
    calls = {"woke": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    def wake() -> bool:
        calls["woke"] += 1
        return False

    http_client = httpx.Client(
        base_url="http://127.0.0.1:11434",
        transport=httpx.MockTransport(handler),
    )
    embedder = OllamaMultimodalClient(delay_ms=0, client=http_client, wake_callback=wake)

    with pytest.raises(OllamaUnavailableError):
        embedder.embed_text("first")
    with pytest.raises(OllamaUnavailableError):
        embedder.embed_text("second")
    assert calls["woke"] == 1


def test_embedder_retries_once_on_read_error_socket_reset() -> None:
    attempts = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise httpx.ReadError("WinError 10054 connection reset", request=request)
        return httpx.Response(200, json={"embeddings": [[0.5, 0.5]]})

    http_client = httpx.Client(
        base_url="http://127.0.0.1:11434",
        transport=httpx.MockTransport(handler),
    )
    embedder = OllamaMultimodalClient(delay_ms=0, client=http_client, auto_wake=False)
    assert embedder.embed_text("reset recovery") == [0.5, 0.5]
    assert attempts["n"] == 2


def test_idle_timeout_and_stop_service_via_server_manager(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("RAG_MANAGER_IDLE_TIMEOUT_SECONDS", raising=False)
    assert get_idle_timeout_seconds() == 0.0

    monkeypatch.setenv("RAG_MANAGER_IDLE_TIMEOUT_SECONDS", "120")
    assert get_idle_timeout_seconds() == 120.0

    stopped: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v1/services/reg-ollama/stop":
            stopped.append(request.headers.get("authorization", ""))
            return httpx.Response(200, json={"status": {"state": "stopped"}})
        return httpx.Response(404)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        ok = stop_service_via_server_manager(
            "reg-ollama",
            server_manager_url="http://127.0.0.1:8790",
            token="sm-tok",
            http_client=client,
        )
    assert ok is True
    assert stopped == ["Bearer sm-tok"]

    cfg = RagConfig(
        project_root=tmp_path,
        db_path=tmp_path / "idle.sqlite3",
        cache_dir=tmp_path / "cache",
    )
    svc = RagService(
        cfg,
        store=IndexStore(cfg.db_path),
        embedder=OllamaMultimodalClient(delay_ms=0, auto_wake=False),
    )
    triggered = threading.Event()
    app = create_app(
        svc,
        api_token="idle-tok",
        expected_port=27130,
        idle_timeout_seconds=0.1,
        on_idle_shutdown=triggered.set,
    )
    with TestClient(app, base_url="http://127.0.0.1:27130") as test_client:
        assert test_client.get("/health").status_code == 200
        deadline = time.monotonic() + 2.0
        while not triggered.is_set() and time.monotonic() < deadline:
            time.sleep(0.02)
    assert triggered.is_set()
    svc.close()
