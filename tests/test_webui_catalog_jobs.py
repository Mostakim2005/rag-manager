"""Tests for Web UI routes, in-memory vector cache, Alexandria catalog join, and job queue."""

from __future__ import annotations

import io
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

from rag_manager.catalog import BookCatalogService, compute_alexandria_cover_id
from rag_manager.config import RagConfig
from rag_manager.connectors.books import _PdfPageSignals, _select_pdf_visual_pages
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

    res_cool = svc.ingest_book(long_epub, profile="cool")
    assert res_cool.text_chunks > 4
    assert sleeps.count(0.025) == (res_cool.text_chunks - 1) // 4

    sleeps.clear()
    res_bal = svc.ingest_book(long_epub, profile="balanced", force=True)
    assert res_bal.text_chunks == res_cool.text_chunks
    assert sleeps == []


def _png_bytes(size: tuple[int, int], color: str) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color=color).save(buf, format="PNG")
    return buf.getvalue()


def _write_rich_epub(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    logo = _png_bytes((120, 80), "blue")
    cap_sym = _png_bytes((100, 40), "red")
    diag = _png_bytes((320, 220), "green")
    tiny = _png_bytes((16, 16), "black")
    banner = _png_bytes((400, 24), "gray")
    cover = _png_bytes((240, 340), "purple")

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
              <metadata xmlns:dc="http://purl.org/dc/elements/1.1/">
                <meta name="cover" content="cov-img"/>
              </metadata>
              <manifest>
                <item id="cov-img" href="images/cover.png" media-type="image/png"/>
                <item id="c1" href="ch1.xhtml" media-type="application/xhtml+xml"/>
                <item id="c2" href="ch2.xhtml" media-type="application/xhtml+xml"/>
                <item id="c3" href="ch3.xhtml" media-type="application/xhtml+xml"/>
                <item id="c4" href="ch4.xhtml" media-type="application/xhtml+xml"/>
                <item id="c5" href="ch5.xhtml" media-type="application/xhtml+xml"/>
              </manifest>
              <spine>
                <itemref idref="c1"/><itemref idref="c2"/><itemref idref="c3"/>
                <itemref idref="c4"/><itemref idref="c5"/>
              </spine>
            </package>""",
        )
        zf.writestr("OEBPS/images/cover.png", cover)
        zf.writestr("OEBPS/images/logo.png", logo)
        zf.writestr("OEBPS/images/cap.png", cap_sym)
        zf.writestr("OEBPS/images/diag.png", diag)
        zf.writestr("OEBPS/images/tiny.png", tiny)
        zf.writestr("OEBPS/images/banner.png", banner)
        zf.writestr(
            "OEBPS/ch1.xhtml",
            "<html><body><h1>Ch 1</h1><img src='images/logo.png' alt='image'/>"
            "<img src='images/cap.png'/><p>Capacitor symbol diagram</p></body></html>",
        )
        zf.writestr(
            "OEBPS/ch2.xhtml",
            "<html><body><h1>Ch 2</h1><img src='images/logo.png'/>"
            "<figure><img src='images/diag.png'/>"
            "<figcaption>Diode curve chart</figcaption></figure></body></html>",
        )
        zf.writestr(
            "OEBPS/ch3.xhtml",
            "<html><body><h1>Ch 3</h1><img src='images/logo.png'/><img src='images/tiny.png'/>"
            "<p>Bullet ornament chapter.</p></body></html>",
        )
        zf.writestr(
            "OEBPS/ch4.xhtml",
            "<html><body><h1>Ch 4</h1><img src='images/logo.png'/><img src='images/banner.png'/>"
            "<p>Horizontal rule separator.</p></body></html>",
        )
        zf.writestr(
            "OEBPS/ch5.xhtml", "<html><body><h1>Ch 5</h1><p>Summary chapter.</p></body></html>"
        )


def test_book_covers_reuse_database_manager_and_lazy_pdf_cache(tmp_path: Path) -> None:
    svc, _, b2 = _setup_env(tmp_path)
    books_root = svc.config.books_root
    assert books_root is not None

    rich_epub = books_root / "Learning" / "Circuit Guide - Jane Doe.epub"
    _write_rich_epub(rich_epub)

    # Update catalog_index.json with subfolder "." case & rich EPUB entry
    cat_file = books_root / "catalogs" / "catalog_index.json"
    entries = json.loads(cat_file.read_text(encoding="utf-8"))
    entries[0]["subfolder"] = "."
    rich_entry = {
        "domain": "Learning",
        "subfolder": ".",
        "format": "EPUB",
        "size_bytes": rich_epub.stat().st_size,
        "size_str": "5.0 KB",
        "title": "Circuit Guide",
        "author": "Jane Doe",
        "path": str(rich_epub),
        "relative_path": "Learning/Circuit Guide - Jane Doe.epub",
    }
    entries.append(rich_entry)
    cat_file.write_text(json.dumps(entries), encoding="utf-8")

    # Configure mock Database Manager local_library.json with pre-indexed EPUB cover offset
    dm_dir = tmp_path / "DatabaseManager"
    loc_file = dm_dir / "data" / "book" / "local_library.json"
    loc_file.parent.mkdir(parents=True, exist_ok=True)
    rich_id = compute_alexandria_cover_id(rich_entry)
    loc_file.write_text(
        json.dumps(
            {
                "entries": {
                    rich_id: {
                        "local_path": str(rich_epub),
                        "epub_cover_member": "OEBPS/images/cover.png",
                    }
                },
                "domain_covers": {},
            }
        ),
        encoding="utf-8",
    )
    svc.config.database_manager_dir = dm_dir

    app = create_app(svc, api_token="persistent-token", expected_port=27130)
    with TestClient(app, base_url="http://127.0.0.1:27130") as client:
        r_html = client.get("/")
        m = re.search(r'name="rag-ui-token"\s+content="([^"]+)"', r_html.text)
        assert m is not None
        ui_token = m.group(1)
        ui_headers = {"Authorization": f"Bearer {ui_token}", "Origin": "http://127.0.0.1:27130"}

        # Stray "." subfolder must be omitted cleanly
        cat_items = client.get("/v1/catalog", headers=ui_headers).json()["books"]
        assert all(item["subfolder"] != "." for item in cat_items)

        # EPUB cover served cleanly out of zip via Database Manager offset
        r_ep = client.get(f"/v1/assets/book-cover?path={rich_epub}&token={ui_token}")
        assert r_ep.status_code == 200
        assert r_ep.headers.get("content-type", "").startswith("image/png")

        # PDF cover lazily generated into E:\Books\catalogs\covers\<alex_id>.jpg
        r_pdf = client.get(f"/v1/assets/book-cover?path={b2}&token={ui_token}")
        assert r_pdf.status_code == 200
        assert r_pdf.headers.get("content-type") == "image/jpeg"
        saved_covers = list((books_root / "catalogs" / "covers").glob("alex-*.jpg"))
        assert len(saved_covers) == 1

        # Path traversal outside books_root must fail
        outside = tmp_path / "secret.pdf"
        outside.write_bytes(b"secret")
        assert (
            client.get(f"/v1/assets/book-cover?path={outside}&token={ui_token}").status_code == 404
        )

        # Live SSE jobs stream emits initial state cleanly
        with client.stream("GET", f"/v1/jobs/stream?token={ui_token}") as stream_resp:
            assert stream_resp.status_code == 200
            first_data = ""
            for line in stream_resp.iter_lines():
                if line.startswith("data: "):
                    first_data = line[6:]
                    break
            assert first_data
            snap = json.loads(first_data)
            assert "paused" in snap and "queued" in snap and "history" in snap


def test_epub_figure_extraction_dedup_and_backfill_reuses_text_vectors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    svc, _, _ = _setup_env(tmp_path)
    books_root = svc.config.books_root
    assert books_root is not None
    rich_epub = books_root / "Learning" / "Circuit Guide - Jane Doe.epub"
    _write_rich_epub(rich_epub)

    # First pass text-only
    r1 = svc.ingest_book(rich_epub, render_images="none")
    assert r1.text_chunks >= 5
    assert r1.image_chunks == 0

    # Spy on embedder calls during backfill_images=True: text vectors must be 100% reused
    text_calls: list[int] = []
    orig_embed_texts = svc.embedder.embed_texts

    def spy_texts(texts: list[str], **kwargs: object) -> list[list[float]]:
        text_calls.append(len(texts))
        return orig_embed_texts(texts, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(svc.embedder, "embed_texts", spy_texts)
    r2 = svc.ingest_book(
        rich_epub, render_images="auto", max_image_pages=None, backfill_images=True
    )
    assert text_calls == []
    # Repeated logo (>=3 chapters), tiny (16x16), and thin rule (400x24) filtered;
    # Capacitor symbol (100x40) and Diode chart (320x220) kept.
    assert r2.image_chunks == 2


def test_pdf_repeating_border_false_positive_filter() -> None:
    candidates: list[_PdfPageSignals] = []
    # 12 prose pages sharing repeating 58 border paths (like Six Easy Pieces), plus 1 watermark
    for p in range(1, 15):
        if p == 4:
            # Blank divider page (0 chars, 0 paths, 0 images) -> must be skipped
            candidates.append(_PdfPageSignals(p, "", 0, [], 0, 0, False))
        elif p == 7:
            # Diagram page with explicit caption & extra vector drawing objects
            candidates.append(
                _PdfPageSignals(p, "Figure 1-4 Schematic\nVoltage...", 650, [], 129, 4, True)
            )
        elif p == 10:
            # Embedded unique bitmap figure
            candidates.append(
                _PdfPageSignals(p, "As shown below.", 400, [(320, 240)], 58, 1, False)
            )
        else:
            # Prose page mentioning Figure, repeating watermark (180, 40) and 58 border paths
            candidates.append(
                _PdfPageSignals(
                    p, "See Figure 1-4 for details. " * 20, 560, [(180, 40)], 58, 1, False
                )
            )

    selected = _select_pdf_visual_pages(
        candidates,
        render_images="auto",
        total_processed=len(candidates),
        has_text_chunks=True,
    )
    assert [p for p, _ in selected] == [7, 10]
