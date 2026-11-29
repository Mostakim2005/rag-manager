"""Tests for Web UI routes, in-memory vector cache, Alexandria catalog join, and job queue."""

from __future__ import annotations

import json
import re
import time
import zipfile
from pathlib import Path

import httpx
import numpy as np
import pypdfium2 as pdfium
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from rag_manager.catalog import BookCatalogService
from rag_manager.config import RagConfig
from rag_manager.db import IndexStore
from rag_manager.embedder import OllamaMultimodalClient
from rag_manager.jobs import IngestJobManager, set_power_plan
from rag_manager.server import create_app
from rag_manager.service import RagService


def _fake_transport() -> httpx.MockTransport:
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
                if "circuit" in text.lower() or "diagram" in text.lower():
                    vec[0] = 1.0
                else:
                    vec[1] = 1.0
                vecs.append(vec.tolist())
            return httpx.Response(200, json={"embeddings": vecs})
        return httpx.Response(404)

    return httpx.MockTransport(handler)


def _write_epub(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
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
        zf.writestr("OEBPS/ch1.xhtml", f"<html><body><h1>Ch 1</h1><p>{text}</p></body></html>")


def _write_pdf(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (400, 500), color="white")
    draw = ImageDraw.Draw(img)
    draw.rectangle((40, 40, 360, 220), outline="black", width=3)
    tmp_pdf = path.with_suffix(".tmp.pdf")
    img.save(tmp_pdf, format="PDF")
    doc = pdfium.PdfDocument(str(tmp_pdf))
    doc.save(str(path))
    doc.close()
    tmp_pdf.unlink(missing_ok=True)


def _setup_env(tmp_path: Path) -> tuple[RagService, Path, Path]:
    books_root = tmp_path / "Books"
    catalogs = books_root / "catalogs"
    catalogs.mkdir(parents=True)
    vault = tmp_path / "Nihon"
    vault.mkdir()

    b1 = books_root / "Learning" / "Make It Stick - Brown.epub"
    _write_epub(b1, "Spaced retrieval practice strengthens long-term memory.")
    b2 = books_root / "EE" / "Circuit Basics - Solis.pdf"
    _write_pdf(b2)

    catalog_data = [
        {
            "domain": "Learning",
            "subfolder": "Learning",
            "format": "EPUB",
            "size_bytes": b1.stat().st_size,
            "size_str": "1.0 KB",
            "title": "Make It Stick",
            "author": "Brown",
            "path": str(b1),
            "relative_path": "Learning/Make It Stick - Brown.epub",
        },
        {
            "domain": "Electrical Engineering",
            "subfolder": "EE",
            "format": "PDF",
            "size_bytes": b2.stat().st_size,
            "size_str": "2.0 KB",
            "title": "Circuit Basics",
            "author": "Solis",
            "path": str(b2),
            "relative_path": "EE/Circuit Basics - Solis.pdf",
        },
    ]
    (catalogs / "catalog_index.json").write_text(json.dumps(catalog_data), encoding="utf-8")

    cfg = RagConfig(
        project_root=tmp_path,
        db_path=tmp_path / "rag.sqlite3",
        cache_dir=tmp_path / "cache",
        books_root=books_root,
        obsidian_vault_path=vault,
    )
    client = httpx.Client(base_url="http://127.0.0.1:11434", transport=_fake_transport())
    svc = RagService(
        cfg,
        store=IndexStore(cfg.db_path),
        embedder=OllamaMultimodalClient(delay_ms=0, image_delay_ms=0, client=client),
    )
    return svc, b1, b2


def test_vector_cache_populates_and_invalidates_on_write(tmp_path: Path) -> None:
    svc, b1, _ = _setup_env(tmp_path)
    svc.ingest_book(b1)
    assert svc.store._vector_cache == {}

    res1 = svc.search("spaced retrieval", top_k=2)
    assert res1["count"] == 1
    assert 8 in svc.store._vector_cache

    res2 = svc.search("spaced retrieval", top_k=2)
    assert res2["count"] == 1
    assert svc.store.db_size_bytes() > 0

    svc.ingest_book(b1, force=True)
    assert svc.store._vector_cache == {}


def test_catalog_join_tracks_embedded_unembedded_and_modified(tmp_path: Path) -> None:
    svc, b1, _ = _setup_env(tmp_path)
    cat = BookCatalogService(svc.config.books_root, svc.store)

    before = cat.query()
    assert before["summary"]["total_books"] == 2
    assert before["summary"]["not_embedded"] == 2

    svc.ingest_book(b1)
    after = cat.query(status="embedded")
    assert after["summary"]["embedded"] == 1
    assert after["summary"]["not_embedded"] == 1
    assert after["books"][0]["title"] == "Make It Stick"

    # Simulate catalog size change -> detected as modified
    cat_file = svc.config.books_root / "catalogs" / "catalog_index.json"  # type: ignore[operator]
    entries = json.loads(cat_file.read_text(encoding="utf-8"))
    entries[0]["size_bytes"] += 500
    cat_file.write_text(json.dumps(entries), encoding="utf-8")
    mod = cat.query(status="modified")
    assert mod["summary"]["modified"] == 1


def test_job_manager_enqueues_and_completes_sequentially(tmp_path: Path) -> None:
    svc, b1, b2 = _setup_env(tmp_path)
    mgr = IngestJobManager(svc)
    try:
        enq = mgr.enqueue([b1, b2], profile="cool", render_images="auto", max_image_pages=1)
        assert len(enq) == 2

        for _ in range(80):
            st = mgr.status()
            if st["active"] is None and not st["queued"]:
                break
            time.sleep(0.05)

        final_st = mgr.status()
        assert len(final_st["history"]) == 2
        assert all(j["status"] == "completed" for j in final_st["history"])
    finally:
        mgr.stop()

    with pytest.raises(ValueError, match="Unknown power preset"):
        set_power_plan("invalid_mode")


def test_webui_routes_ui_token_and_page_image_assets(tmp_path: Path) -> None:
    svc, b1, b2 = _setup_env(tmp_path)
    svc.ingest_book(b2, render_images="auto", max_image_pages=1)
    hits = svc.search("Circuit Basics", modality="page_image", fts_only=True)["hits"]
    assert len(hits) == 1
    img_chunk_id = hits[0]["chunk_id"]
    book_xref_id = hits[0]["xref_id"]

    app = create_app(svc, api_token="persistent-token", expected_port=27130)
    with TestClient(app, base_url="http://127.0.0.1:27130") as client:
        r_html = client.get("/")
        assert r_html.status_code == 200
        assert r_html.headers.get("cache-control") == "no-store"
        m = re.search(r'name="rag-ui-token"\s+content="([^"]+)"', r_html.text)
        assert m is not None
        ui_token = m.group(1)

        assert client.get("/static/app.js").status_code == 200
        assert client.get("/static/app.css").status_code == 200
        assert client.get("/static/logo.svg").status_code == 200
        assert client.get("/static/%2e%2e/%2e%2e/config.py").status_code in (403, 404)
        assert client.get("/static/../../config.py").status_code in (401, 403, 404)

        # Same-origin UI fetch with ui_token works on /v1/*
        ui_headers = {
            "Authorization": f"Bearer {ui_token}",
            "Origin": "http://127.0.0.1:27130",
        }
        r_cat = client.get("/v1/catalog", headers=ui_headers)
        assert r_cat.status_code == 200
        assert r_cat.json()["summary"]["total_books"] == 2

        # External Origin must still be rejected 403 even with valid token
        assert (
            client.get(
                "/v1/catalog",
                headers={
                    "Authorization": f"Bearer {ui_token}",
                    "Origin": "http://localhost:3000",
                },
            ).status_code
            == 403
        )

        # ui_token must NEVER unlock /mcp (persistent token only)
        assert (
            client.post(
                "/mcp",
                headers={
                    "Authorization": f"Bearer {ui_token}",
                    "Accept": "application/json, text/event-stream",
                },
                json={"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}},
            ).status_code
            == 401
        )

        # Cached PNG image serves cleanly via query token for <img> tags
        r_img = client.get(f"/v1/assets/page-image/{img_chunk_id}?token={ui_token}")
        assert r_img.status_code == 200
        assert r_img.headers.get("content-type") == "image/png"

        # One-click Obsidian hub export over REST
        r_exp = client.post(f"/v1/xref/{book_xref_id}/export-note", headers=ui_headers)
        assert r_exp.status_code == 200
        assert Path(r_exp.json()["note_path"]).is_file()

        # Enqueue job via REST & poll status
        r_enq = client.post(
            "/v1/jobs/enqueue",
            headers=ui_headers,
            json={"file_paths": [str(b1)], "profile": "cool"},
        )
        assert r_enq.status_code == 200
        for _ in range(60):
            r_jobs = client.get("/v1/jobs", headers=ui_headers)
            if r_jobs.json()["active"] is None and not r_jobs.json()["queued"]:
                break
            time.sleep(0.05)
        assert (
            client.get("/v1/catalog?status=embedded", headers=ui_headers).json()["summary"][
                "embedded"
            ]
            == 2
        )


def test_pipeline_honors_inter_batch_delay(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    svc, _, _ = _setup_env(tmp_path)
    long_epub = svc.config.books_root / "Learning" / "Long Batch Book - Doe.epub"  # type: ignore[operator]
    long_text = " ".join(f"concept{i} memory circuit voltage analysis theorem." for i in range(450))
    _write_epub(long_epub, long_text)

    sleeps: list[float] = []
    monkeypatch.setattr("rag_manager.ingest.pipeline.time.sleep", lambda s: sleeps.append(s))

    res = svc.ingest_book(long_epub, profile="balanced")
    assert res.text_chunks > 8
    assert sleeps.count(0.125) == (res.text_chunks - 1) // 8
