"""Tests for loopback HTTP server, Origin/Host/Bearer security, /mcp, and Obsidian export."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from rag_manager.config import RagConfig
from rag_manager.db import IndexStore
from rag_manager.embedder import OllamaMultimodalClient
from rag_manager.server import create_app, is_allowed_host, run_server
from rag_manager.service import RagService


def _fake_ollama_transport() -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "embeddinggemma-2:440m"}]})
        if request.url.path == "/api/embed":
            payload = json.loads(request.content.decode("utf-8"))
            inp = payload.get("input", "")
            items = inp if isinstance(inp, list) else [inp]
            vecs: list[list[float]] = []
            for item in items:
                text = item.get("text", "") if isinstance(item, dict) else str(item)
                vec = np.zeros(8, dtype=np.float32)
                if "working memory" in text.lower() or "cognitive" in text.lower():
                    vec[0] = 1.0
                else:
                    vec[1] = 1.0
                vecs.append(vec.tolist())
            return httpx.Response(200, json={"embeddings": vecs})
        return httpx.Response(404)

    return httpx.MockTransport(handler)


def _write_sample_epub(path: Path) -> None:
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr(
            "META-INF/container.xml",
            """<?xml version="1.0"?>
            <container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">
              <rootfiles>
                <rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/>
              </rootfiles>
            </container>""",
        )
        zf.writestr(
            "OEBPS/content.opf",
            """<?xml version="1.0" encoding="utf-8"?>
            <package xmlns="http://www.idpf.org/2007/opf" version="2.0">
              <manifest>
                <item id="ch1" href="ch1.xhtml" media-type="application/xhtml+xml"/>
              </manifest>
              <spine><itemref idref="ch1"/></spine>
            </package>""",
        )
        zf.writestr(
            "OEBPS/ch1.xhtml",
            "<html><body><h1>Ch 1</h1><p>Working memory and cognitive load.</p></body></html>",
        )


def _make_test_service(tmp_path: Path) -> RagService:
    vault = tmp_path / "Nihon"
    vault.mkdir()
    cfg = RagConfig(
        project_root=tmp_path,
        db_path=tmp_path / "server.sqlite3",
        cache_dir=tmp_path / "cache",
        obsidian_vault_path=vault,
    )
    client = httpx.Client(base_url="http://127.0.0.1:11434", transport=_fake_ollama_transport())
    return RagService(
        cfg,
        store=IndexStore(cfg.db_path),
        embedder=OllamaMultimodalClient(delay_ms=0, image_delay_ms=0, client=client),
    )


def test_is_allowed_host_validation() -> None:
    assert is_allowed_host("127.0.0.1:27130", expected_port=27130)
    assert is_allowed_host("localhost:27130", expected_port=27130)
    assert is_allowed_host("[::1]:27130", expected_port=27130)
    assert not is_allowed_host("evil.example:27130", expected_port=27130)
    assert not is_allowed_host("127.0.0.1:9999", expected_port=27130)
    assert not is_allowed_host(None, expected_port=27130)


def test_run_server_refuses_non_loopback_host() -> None:
    with pytest.raises(ValueError, match="non-loopback"):
        run_server(host="0.0.0.0", port=27130)


def test_server_auth_origin_host_and_rest_flow(tmp_path: Path) -> None:
    svc = _make_test_service(tmp_path)
    epub_path = tmp_path / "Cognitive Load Theory - John Sweller.epub"
    _write_sample_epub(epub_path)

    app = create_app(svc, api_token="test-secret-token", expected_port=27130)
    with TestClient(app, base_url="http://127.0.0.1:27130") as client:
        # /health passes without Bearer when Host is valid and Origin is absent
        r_health = client.get("/health")
        assert r_health.status_code == 200
        assert r_health.json()["ok"] is True

        # Browser Origin header must always be rejected (403)
        r_origin = client.get("/health", headers={"Origin": "http://localhost:3000"})
        assert r_origin.status_code == 403

        # DNS-rebinding Host header must be rejected (403)
        r_host = client.get("/health", headers={"Host": "attacker.local:27130"})
        assert r_host.status_code == 403

        # /v1/* without Bearer token must return 401
        r_unauth = client.get("/v1/stats")
        assert r_unauth.status_code == 401

        auth_headers = {"Authorization": "Bearer test-secret-token"}
        r_prof = client.get("/v1/profiles", headers=auth_headers)
        assert r_prof.status_code == 200
        assert set(r_prof.json()["profiles"]) == {"cool", "balanced"}

        r_ingest = client.post(
            "/v1/ingest/book",
            headers=auth_headers,
            json={"file_path": str(epub_path), "profile": "balanced"},
        )
        assert r_ingest.status_code == 200
        assert r_ingest.json()["result"]["thermal_profile"] == "balanced"
        xref_id = r_ingest.json()["result"]["xref_id"]

        r_search = client.post(
            "/v1/search",
            headers=auth_headers,
            json={"query": "working memory", "top_k": 3},
        )
        assert r_search.status_code == 200
        assert r_search.json()["count"] == 1

        # X-Local-Token fallback also works on /v1/xref
        r_xref = client.get(f"/v1/xref/{xref_id}", headers={"X-Local-Token": "test-secret-token"})
        assert r_xref.status_code == 200
        assert len(r_xref.json()["artifacts"]) == 1

        # Obsidian note export creates a new note without clobbering and indexes xref edge
        export_res = svc.export_obsidian_reading_note(xref_id)
        assert export_res["ok"] is True
        note_path = Path(export_res["note_path"])
        assert note_path.is_file()
        assert xref_id in note_path.read_text(encoding="utf-8")

        with pytest.raises(FileExistsError):
            svc.export_obsidian_reading_note(xref_id, overwrite=False)

        r_xref_after = client.get(f"/v1/xref/{xref_id}", headers=auth_headers)
        assert len(r_xref_after.json()["edges"]) == 1

        # Live event delete removes note from index
        r_del = client.post(
            "/v1/ingest/event",
            headers=auth_headers,
            json={"source_app": "obsidian", "file_path": str(note_path), "event_type": "deleted"},
        )
        assert r_del.status_code == 200
        assert r_del.json()["status"] == "deleted"


def test_mcp_streamable_http_tools_list_and_call(tmp_path: Path) -> None:
    svc = _make_test_service(tmp_path)
    epub_path = tmp_path / "Cognitive Load Theory - John Sweller.epub"
    _write_sample_epub(epub_path)
    svc.ingest_book(epub_path)

    app = create_app(svc, api_token="test-secret-token", expected_port=27130)
    mcp_headers = {
        "Authorization": "Bearer test-secret-token",
        "Accept": "application/json, text/event-stream",
    }
    with TestClient(app, base_url="http://127.0.0.1:27130") as client:
        # Unauthenticated /mcp must fail 401
        r_noauth = client.post(
            "/mcp",
            headers={"Accept": "application/json, text/event-stream"},
            json={"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
        )
        assert r_noauth.status_code == 401

        r_init = client.post(
            "/mcp",
            headers=mcp_headers,
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-03-26",
                    "capabilities": {},
                    "clientInfo": {"name": "pytest", "version": "0.1"},
                },
            },
        )
        assert r_init.status_code == 200
        init_data = r_init.json()
        assert init_data["result"]["serverInfo"]["name"] == "rag-manager"

        r_tools = client.post(
            "/mcp",
            headers=mcp_headers,
            json={"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
        )
        assert r_tools.status_code == 200
        tool_names = {t["name"] for t in r_tools.json()["result"]["tools"]}
        assert {
            "rag_health",
            "rag_stats",
            "rag_search",
            "rag_ingest_book",
            "rag_resolve_xref",
        } <= tool_names

        r_call = client.post(
            "/mcp",
            headers=mcp_headers,
            json={
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "rag_search",
                    "arguments": {"query": "working memory", "top_k": 2},
                },
            },
        )
        assert r_call.status_code == 200
        content_text = r_call.json()["result"]["content"][0]["text"]
        parsed = json.loads(content_text)
        assert parsed["ok"] is True
        assert parsed["count"] == 1
