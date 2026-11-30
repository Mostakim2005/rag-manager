"""Unit and integration tests for RAG Manager core storage, embedding, and book ingestion."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import httpx
import numpy as np
import pypdfium2 as pdfium
import pytest
from PIL import Image, ImageDraw
from typer.testing import CliRunner

from rag_manager.cli import app
from rag_manager.config import (
    get_thermal_profile,
    load_ecosystem_registry,
    load_ecosystem_secrets,
)
from rag_manager.connectors.books import chunk_text, parse_book_filename
from rag_manager.db import IndexStore
from rag_manager.embedder import OllamaMultimodalClient
from rag_manager.ingest.pipeline import ingest_book_file


def _make_fake_ollama_transport() -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(
                200,
                json={"models": [{"name": "embeddinggemma-2:440m"}]},
            )
        if request.url.path == "/api/embed":
            payload = json.loads(request.content.decode("utf-8"))
            inp = payload.get("input", "")
            items = inp if isinstance(inp, list) else [inp]
            vecs: list[list[float]] = []
            for item in items:
                text = item.get("text", "") if isinstance(item, dict) else str(item)
                has_img = isinstance(item, dict) and "image" in item
                vec = np.zeros(8, dtype=np.float32)
                lowered = text.lower()
                if "kirchhoff" in lowered or "voltage" in lowered:
                    vec[0] = 1.0
                if "capacitor" in lowered or "time constant" in lowered:
                    vec[1] = 1.0
                if "working memory" in lowered or "cognitive" in lowered:
                    vec[2] = 1.0
                if has_img:
                    vec[3] = 0.8
                if float(np.linalg.norm(vec)) == 0.0:
                    vec[4] = 1.0
                vecs.append(vec.tolist())
            return httpx.Response(200, json={"embeddings": vecs})
        return httpx.Response(404)

    return httpx.MockTransport(handler)


def _create_sample_epub(path: Path) -> None:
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
              <spine toc="ncx">
                <itemref idref="ch1"/>
              </spine>
            </package>""",
        )
        zf.writestr(
            "OEBPS/ch1.xhtml",
            """<html><body>
            <h1>Chapter 1: Working Memory</h1>
            <p>Cognitive load theory models intrinsic, extraneous, and germane load
            when processing novel information in working memory.</p>
            </body></html>""",
        )


def _create_sample_pdf(path: Path) -> None:
    # Create a 1-page PDF with an embedded figure image via Pillow + pypdfium2.
    img = Image.new("RGB", (600, 800), color="white")
    draw = ImageDraw.Draw(img)
    draw.rectangle((100, 100, 500, 300), outline="black", width=3)
    img_pdf = path.with_suffix(".tmp.pdf")
    img.save(img_pdf, format="PDF")
    doc = pdfium.PdfDocument(str(img_pdf))
    doc.save(str(path))
    doc.close()
    img_pdf.unlink(missing_ok=True)


def test_registry_and_secrets_loading(tmp_path: Path) -> None:
    reg_file = tmp_path / "ecosystem-registry.json"
    reg_file.write_text(
        json.dumps({"services": {"ollama": {"url": "http://127.0.0.1:11434"}}}), "utf-8"
    )
    sec_file = tmp_path / "ecosystem-secrets.json"
    sec_file.write_text(json.dumps({"tokens": {"ragManager": "tok_test_123"}}), "utf-8")

    assert (
        load_ecosystem_registry(reg_file)["services"]["ollama"]["url"] == "http://127.0.0.1:11434"
    )
    assert load_ecosystem_secrets(sec_file)["ragManager"] == "tok_test_123"


def test_embedder_forwards_num_thread_option() -> None:
    seen: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/embed":
            seen.append(json.loads(request.content.decode("utf-8")))
            return httpx.Response(200, json={"embeddings": [[1.0, 0.0]]})
        return httpx.Response(404)

    client = httpx.Client(base_url="http://127.0.0.1:11434", transport=httpx.MockTransport(handler))
    embedder = OllamaMultimodalClient(num_thread=2, delay_ms=0, image_delay_ms=0, client=client)
    vec = embedder.embed_text("hello")
    assert len(vec) == 2
    assert seen[0]["options"] == {"num_thread": 2}


def test_embedder_applies_thermal_cooldown_delays(monkeypatch: pytest.MonkeyPatch) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr("rag_manager.embedder.time.sleep", lambda s: sleeps.append(s))

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/embed":
            inp = json.loads(request.content.decode("utf-8")).get("input")
            count = len(inp) if isinstance(inp, list) else 1
            return httpx.Response(200, json={"embeddings": [[1.0, 0.0]] * count})
        return httpx.Response(404)

    client = httpx.Client(base_url="http://127.0.0.1:11434", transport=httpx.MockTransport(handler))
    embedder = OllamaMultimodalClient(
        num_thread=2, delay_ms=650, image_delay_ms=1500, client=client
    )
    vecs = embedder.embed_texts(["a", "b", "c", "d", "e"], batch_size=4)
    assert len(vecs) == 5
    embedder.embed_image(b"pngbytes", caption_text="diagram")
    assert sleeps == [0.65, 1.5]


def test_thermal_profiles_and_per_call_override(monkeypatch: pytest.MonkeyPatch) -> None:
    cool = get_thermal_profile("cool")
    balanced = get_thermal_profile("balanced")
    assert cool.batch_size == 4 and cool.delay_ms == 25 and cool.image_delay_ms == 0
    assert balanced.batch_size == 8 and balanced.delay_ms == 0 and balanced.image_delay_ms == 0
    with pytest.raises(ValueError, match="Unknown thermal profile"):
        get_thermal_profile("turbo")

    sleeps: list[float] = []
    monkeypatch.setattr("rag_manager.embedder.time.sleep", lambda s: sleeps.append(s))

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/embed":
            inp = json.loads(request.content.decode("utf-8")).get("input")
            count = len(inp) if isinstance(inp, list) else 1
            return httpx.Response(200, json={"embeddings": [[1.0, 0.0]] * count})
        return httpx.Response(404)

    client = httpx.Client(base_url="http://127.0.0.1:11434", transport=httpx.MockTransport(handler))
    embedder = OllamaMultimodalClient(num_thread=6, delay_ms=25, image_delay_ms=0, client=client)
    # 10 items with cool batch=4 takes 3 batches -> 2 sleeps of 25ms
    vecs = embedder.embed_texts(
        [f"t{i}" for i in range(10)],
        batch_size=cool.batch_size,
        delay_ms=cool.delay_ms,
    )
    assert len(vecs) == 10
    assert sleeps == [0.025, 0.025]


def test_parse_filename_and_chunking() -> None:
    title, author = parse_book_filename(Path("Circuit Analysis Demystified - David McMahon.pdf"))
    assert title == "Circuit Analysis Demystified"
    assert author == "David McMahon"

    text = " ".join(f"word{i}" for i in range(400))
    chunks = chunk_text(text, max_chars=300, overlap=50)
    assert len(chunks) > 1
    assert all(len(c) <= 300 for c in chunks)


def test_ingest_epub_incremental_and_hybrid_search(tmp_path: Path) -> None:
    epub_path = tmp_path / "Cognitive Load Theory - John Sweller.epub"
    _create_sample_epub(epub_path)

    db_path = tmp_path / "index.sqlite3"
    store = IndexStore(db_path)
    client = httpx.Client(
        base_url="http://127.0.0.1:11434", transport=_make_fake_ollama_transport()
    )
    embedder = OllamaMultimodalClient(client=client)

    res1 = ingest_book_file(epub_path, store=store, embedder=embedder, cache_dir=tmp_path / "cache")
    assert res1.status == "indexed"
    assert res1.text_chunks >= 1

    # Second run without changes must skip via SHA-256 content hash
    res2 = ingest_book_file(epub_path, store=store, embedder=embedder, cache_dir=tmp_path / "cache")
    assert res2.status == "skipped_unchanged"

    q_vec = embedder.embed_text("working memory cognitive load", is_query=True)
    hits = store.hybrid_search_rrf("working memory", q_vec, top_k=3)
    assert len(hits) == 1
    assert "Cognitive Load Theory" in hits[0].title
    assert hits[0].fts_rank == 1
    assert hits[0].vector_rank == 1

    # Verify read-only SQLite connection works cleanly alongside WAL
    stats = store.stats()
    assert stats["artifacts"] == 1
    assert stats["chunks"] >= 1


def test_ingest_pdf_renders_page_image(tmp_path: Path) -> None:
    pdf_path = tmp_path / "Circuit Analysis Demystified - David McMahon.pdf"
    _create_sample_pdf(pdf_path)

    db_path = tmp_path / "pdf_index.sqlite3"
    store = IndexStore(db_path)
    client = httpx.Client(
        base_url="http://127.0.0.1:11434", transport=_make_fake_ollama_transport()
    )
    embedder = OllamaMultimodalClient(client=client)

    res = ingest_book_file(
        pdf_path,
        store=store,
        embedder=embedder,
        cache_dir=tmp_path / "cache",
        render_images="auto",
    )
    assert res.status == "indexed"
    assert res.text_chunks == 0
    assert res.image_chunks == 1
    rendered = list((tmp_path / "cache" / "book_pages").rglob("page_0001.png"))
    assert len(rendered) == 1


def test_cli_stats_and_fts_search_json(tmp_path: Path) -> None:
    epub_path = tmp_path / "Sample Book - Author Name.epub"
    _create_sample_epub(epub_path)
    db_path = tmp_path / "cli.sqlite3"
    store = IndexStore(db_path)
    client = httpx.Client(
        base_url="http://127.0.0.1:11434", transport=_make_fake_ollama_transport()
    )
    embedder = OllamaMultimodalClient(client=client)
    ingest_book_file(epub_path, store=store, embedder=embedder, cache_dir=tmp_path / "cache")

    runner = CliRunner()
    res_stats = runner.invoke(app, ["stats", "--json", "--db", str(db_path)])
    assert res_stats.exit_code == 0
    stats_payload = json.loads(res_stats.stdout)
    assert stats_payload["ok"] is True
    assert stats_payload["database"]["artifacts"] == 1

    res_search = runner.invoke(
        app,
        ["search", "working memory", "--fts-only", "--json", "--db", str(db_path)],
    )
    assert res_search.exit_code == 0
    search_payload = json.loads(res_search.stdout)
    assert search_payload["ok"] is True
    assert search_payload["count"] == 1
