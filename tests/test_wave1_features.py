"""Unit and integration tests for Wave 1 lean RAG features."""

from __future__ import annotations

import json
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pypdfium2 as pdfium
import pytest
from PIL import Image, ImageDraw
from typer.testing import CliRunner

from rag_manager.cli import app as cli_app
from rag_manager.config import RagConfig, find_liteparse_binary
from rag_manager.connectors.books import extract_pdf_book
from rag_manager.connectors.notes import extract_text_artifact
from rag_manager.connectors.pentagram import extract_frontmatter_edges, extract_svg_artifact
from rag_manager.db import IndexStore
from rag_manager.embedder import OllamaMultimodalClient
from rag_manager.service import RagService
from rag_manager.xref import (
    ArtifactPayload,
    ChunkInput,
    make_deeptutor_xref_id,
    normalize_deeptutor_uri,
    parse_deeptutor_uri,
    resolve_deeptutor_reference,
)


def _mock_embedder(dim: int = 8) -> OllamaMultimodalClient:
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
                vec = np.zeros(dim, dtype=np.float32)
                low = text.lower()
                if "thevenin" in low or "circuit" in low or "voltage" in low:
                    vec[0] = 1.0
                if "capacitor" in low or "diode" in low or "diagram" in low:
                    vec[1] = 1.0
                if "scanned" in low or "ocr" in low or "faraday" in low:
                    vec[2] = 1.0
                if float(np.linalg.norm(vec)) == 0.0:
                    vec[3] = 1.0
                vecs.append(vec.tolist())
            return httpx.Response(200, json={"embeddings": vecs})
        return httpx.Response(404)

    return OllamaMultimodalClient(
        delay_ms=0,
        image_delay_ms=0,
        client=httpx.Client(
            base_url="http://127.0.0.1:11434",
            transport=httpx.MockTransport(handler),
        ),
    )


def _make_blank_scanned_pdf(path: Path) -> None:
    img = Image.new("RGB", (400, 500), color="white")
    draw = ImageDraw.Draw(img)
    draw.rectangle((40, 40, 360, 220), outline="black", width=3)
    tmp_pdf = path.with_suffix(".tmp.pdf")
    img.save(tmp_pdf, format="PDF")
    doc = pdfium.PdfDocument(str(tmp_pdf))
    doc.save(str(path))
    doc.close()
    tmp_pdf.unlink(missing_ok=True)


def _make_epub_with_image(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img_buf = __import__("io").BytesIO()
    Image.new("RGB", (240, 180), color="green").save(img_buf, format="PNG")
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr(
            "META-INF/container.xml",
            '<?xml version="1.0"?><container version="1.0" '
            'xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
            '<rootfiles><rootfile full-path="OEBPS/content.opf" '
            'media-type="application/oebps-package+xml"/></rootfiles></container>',
        )
        zf.writestr(
            "OEBPS/content.opf",
            '<?xml version="1.0" encoding="utf-8"?>'
            '<package xmlns="http://www.idpf.org/2007/opf" version="2.0">'
            '<manifest><item id="c1" href="ch1.xhtml" media-type="application/xhtml+xml"/>'
            '<item id="i1" href="diag.png" media-type="image/png"/></manifest>'
            '<spine><itemref idref="c1"/></spine></package>',
        )
        zf.writestr(
            "OEBPS/ch1.xhtml",
            "<html><body><h1>Ch 1: Thevenin</h1>"
            "<p>Thevenin equivalent voltage source and series resistance.</p>"
            "<figure><img src='diag.png'/>"
            "<figcaption>Thevenin circuit diagram</figcaption></figure>"
            "</body></html>",
        )
        zf.writestr("OEBPS/diag.png", img_buf.getvalue())


def test_svg_extraction_xxe_guard_and_vault_sync(tmp_path: Path) -> None:
    vault = tmp_path / "Nihon"
    diag_dir = vault / "Diagrams"
    diag_dir.mkdir(parents=True)

    svg_file = diag_dir / "Thevenin Flow.svg"
    svg_file.write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" '
        'content="&lt;mxfile&gt;&lt;diagram name=&quot;Page-1&quot;&gt;&lt;mxGraphModel&gt;'
        "&lt;root&gt;&lt;mxCell id=&quot;2&quot; value=&quot;Load Resistor R_L&quot;/&gt;"
        '&lt;/root&gt;&lt;/mxGraphModel&gt;&lt;/diagram&gt;&lt;/mxfile&gt;">'
        "<title>Thevenin Equivalent Flow</title>"
        "<desc>Step-by-step circuit reduction</desc>"
        "<metadata>xref_id: xref_svg_thevenin\nbook_xref_id: xref_book_elec\n</metadata>"
        '<g aria-label="Voc Open-Circuit Voltage">'
        "<text><tspan>Short Independent</tspan> <tspan>Sources</tspan></text>"
        "</g>"
        '<foreignObject><div xmlns="http://www.w3.org/1999/xhtml">'
        "Rth Equivalent Resistance</div></foreignObject>"
        "</svg>",
        encoding="utf-8",
    )

    payload = extract_svg_artifact(svg_file)
    assert payload.source_app == "mermaid-manager"
    assert payload.source_uri.startswith("mermaid-manager://open?file=")
    assert payload.xref_id == "xref_svg_thevenin"
    assert payload.title == "Thevenin Equivalent Flow"
    body = payload.chunks[0].text_content
    assert "Load Resistor R_L" in body
    assert "Short Independent Sources" in body
    assert "Rth Equivalent Resistance" in body
    assert "Voc Open-Circuit Voltage" in body

    xxe_svg = tmp_path / "evil.svg"
    xxe_svg.write_text(
        '<?xml version="1.0"?>'
        '<!DOCTYPE svg [<!ENTITY xxe SYSTEM "file:///etc/passwd">]>'
        '<svg xmlns="http://www.w3.org/2000/svg"><text>&xxe;</text></svg>',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="XXE guard"):
        extract_svg_artifact(xxe_svg)

    cfg = RagConfig(
        project_root=tmp_path,
        db_path=tmp_path / "svg.sqlite3",
        cache_dir=tmp_path / "cache",
        obsidian_vault_path=vault,
    )
    svc = RagService(cfg, embedder=_mock_embedder())
    try:
        res = svc.sync_vault(fts_only=True)
        assert res["scanned"] == 1 and res["indexed"] == 1 and res["errors"] == 0
        xref_res = svc.resolve_xref("xref_svg_thevenin")
        assert len(xref_res["artifacts"]) == 1
        assert xref_res["artifacts"][0]["source_app"] == "mermaid-manager"
        assert any(e["to_xref_id"] == "xref_book_elec" for e in xref_res["edges"])
    finally:
        svc.close()


def test_deeptutor_uri_normalization_edges_and_resolution(tmp_path: Path) -> None:
    assert parse_deeptutor_uri("deeptutor://session/sess_em_42") == ("session", "sess_em_42")
    assert parse_deeptutor_uri("deeptutor://note/note-kirchhoff") == ("note", "note-kirchhoff")
    assert parse_deeptutor_uri("deeptutor://quiz/quiz_01") == ("quiz", "quiz_01")
    assert parse_deeptutor_uri("obsidian://open?vault=Nihon") is None

    assert normalize_deeptutor_uri("sess_42") == "deeptutor://session/sess_42"
    assert normalize_deeptutor_uri("deeptutor://quiz/q-1") == "deeptutor://quiz/q-1"
    with pytest.raises(ValueError, match="Unsupported DeepTutor URI"):
        normalize_deeptutor_uri("deeptutor://invalid/foo")

    assert make_deeptutor_xref_id("deeptutor://session/sess_em_42") == "xref_deeptutor_sess-em-42"
    assert make_deeptutor_xref_id("deeptutor://note/n1") == "xref_deeptutor_note_n1"
    ref = resolve_deeptutor_reference("deeptutor://quiz/q1")
    assert ref == {
        "kind": "quiz",
        "id": "q1",
        "uri": "deeptutor://quiz/q1",
        "xref_id": "xref_deeptutor_quiz_q1",
    }

    edges = extract_frontmatter_edges(
        {
            "deeptutor_session_id": "deeptutor://session/sess_em_42",
            "deeptutor_uri": ["deeptutor://note/n-ohm", "deeptutor://quiz/q-ohm"],
            "xref_links": ["deeptutor://quiz/q-extra"],
        }
    )
    assert ("xref_deeptutor_sess-em-42", "links_deeptutor_session") in edges
    assert ("xref_deeptutor_note_n-ohm", "links_deeptutor_note") in edges
    assert ("xref_deeptutor_quiz_q-ohm", "links_deeptutor_quiz") in edges
    assert ("xref_deeptutor_quiz_q-extra", "links_deeptutor_quiz") in edges

    note_file = tmp_path / "dt_session.md"
    note_file.write_text(
        "---\n"
        'title: "DeepTutor EM Session"\n'
        'source_uri: "deeptutor://session/sess_em_42"\n'
        "---\n\nSession summary on Gauss Law.\n",
        encoding="utf-8",
    )
    dt_payload = extract_text_artifact(note_file, source_app="deeptutor")
    assert dt_payload.source_uri == "deeptutor://session/sess_em_42"
    assert dt_payload.xref_id == "xref_deeptutor_sess-em-42"

    cfg = RagConfig(
        project_root=tmp_path,
        db_path=tmp_path / "dt.sqlite3",
        cache_dir=tmp_path / "cache",
    )
    svc = RagService(cfg, embedder=_mock_embedder())
    try:
        svc.ingest_event(source_app="deeptutor", file_path=note_file, fts_only=True)
        resolved = svc.resolve_xref("deeptutor://session/sess_em_42")
        assert resolved["xref_id"] == "xref_deeptutor_sess-em-42"
        assert len(resolved["artifacts"]) == 1
        assert resolved["deeptutor"]["uri"] == "deeptutor://session/sess_em_42"
    finally:
        svc.close()


def test_cli_main_entrypoint_order_and_backfill_images_flag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "rag_manager.cli", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    for cmd_name in ("kg-status", "kg-verify", "kg-wizard", "islamic", "kiwix", "ingest-book"):
        assert cmd_name in proc.stdout

    epub = tmp_path / "Thevenin Basics - Author.epub"
    _make_epub_with_image(epub)
    db_file = tmp_path / "cli_backfill.sqlite3"

    # Point CLI to our mock embedder + isolated cache dir
    monkeypatch.setenv("RAG_MANAGER_CACHE_DIR", str(tmp_path / "cache"))
    embedder = _mock_embedder()
    text_calls: list[int] = []
    orig_embed_texts = embedder.embed_texts

    def spy_texts(texts: list[str], **kwargs: Any) -> list[list[float]]:
        text_calls.append(len(texts))
        return orig_embed_texts(texts, **kwargs)

    monkeypatch.setattr(embedder, "embed_texts", spy_texts)
    monkeypatch.setattr(
        "rag_manager.cli._build_service",
        lambda db_path, config=None: RagService(
            RagConfig(
                project_root=tmp_path,
                db_path=db_path or db_file,
                cache_dir=tmp_path / "cache",
            ),
            store=IndexStore(db_path or db_file),
            embedder=embedder,
        ),
    )

    runner = CliRunner()
    r1 = runner.invoke(
        cli_app,
        ["ingest-book", str(epub), "--images", "none", "--json", "--db", str(db_file)],
    )
    assert r1.exit_code == 0, r1.output
    d1 = json.loads(r1.stdout)["result"]
    assert d1["text_chunks"] >= 1 and d1["image_chunks"] == 0

    text_calls.clear()
    r2 = runner.invoke(
        cli_app,
        [
            "ingest-book",
            str(epub),
            "--images",
            "auto",
            "--backfill-images",
            "--json",
            "--db",
            str(db_file),
        ],
    )
    assert r2.exit_code == 0, r2.output
    d2 = json.loads(r2.stdout)["result"]
    assert d2["image_chunks"] == 1
    assert text_calls == []


def test_vector_backend_ram_vs_ssd_mmap_parity_and_auto_switch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RAG_MANAGER_VECTOR_BACKEND", "ssd")
    monkeypatch.setenv("RAG_MANAGER_VECTOR_SSD_THRESHOLD", "4")
    env_cfg = RagConfig.from_environment(tmp_path)
    assert env_cfg.vector_backend == "ssd"
    assert env_cfg.vector_ssd_threshold_chunks == 4

    db_path = tmp_path / "vectors.sqlite3"
    ram_store = IndexStore(db_path, vector_backend="ram")

    # Seed 2 artifacts across different clusters/domains
    p1 = ArtifactPayload(
        xref_id="xref_ac_1",
        source_app="books",
        source_uri="file:///ac1.epub",
        title="Circuit Analysis",
        author="Author A",
        file_path=tmp_path / "Books" / "Electrical Engineering" / "Circuit Analysis.epub",
        content_hash="h1",
        chunks=[
            ChunkInput(0, "text", "Thevenin voltage source and resistor network."),
            ChunkInput(1, "text", "Capacitor transient RC time constant."),
        ],
        metadata={"domain": "Electrical Engineering", "cluster": "academic"},
    )
    p2 = ArtifactPayload(
        xref_id="xref_gen_1",
        source_app="books",
        source_uri="file:///gen1.epub",
        title="Fiscal Policy",
        author="Author B",
        file_path=tmp_path / "Books" / "Money" / "Fiscal Policy.epub",
        content_hash="h2",
        chunks=[
            ChunkInput(0, "text", "Thevenin metaphor in monetary policy debates."),
        ],
        metadata={"domain": "Money", "cluster": "general"},
    )
    ram_store.upsert_artifact(
        p1,
        embeddings=[[0.95, 0.2, 0.1, 0.0], [0.1, 0.98, 0.1, 0.0]],
        embedding_model="embeddinggemma-2:440m",
    )
    ram_store.upsert_artifact(
        p2,
        embeddings=[[0.99, 0.0, 0.0, 0.1]],
        embedding_model="embeddinggemma-2:440m",
    )

    q_vec = [1.0, 0.0, 0.0, 0.0]
    ram_hits = ram_store.hybrid_search_rrf(
        "thevenin",
        q_vec,
        top_k=3,
        clusters=("academic",),
        include_fts=False,
    )
    assert len(ram_hits) == 2
    assert all(h.cluster == "academic" for h in ram_hits)

    # Auto mode with threshold=2 has 3 chunks (>2) -> switches to SSD float16 mmap slab
    auto_ssd_store = IndexStore(db_path, vector_backend="auto", vector_ssd_threshold_chunks=2)
    assert auto_ssd_store.vector_backend_status()["effective"] == "ssd"
    ssd_hits = auto_ssd_store.hybrid_search_rrf(
        "thevenin",
        q_vec,
        top_k=3,
        clusters=("academic",),
        include_fts=False,
    )
    assert [h.chunk_id for h in ssd_hits] == [h.chunk_id for h in ram_hits]
    for r_hit, s_hit in zip(ram_hits, ssd_hits, strict=True):
        assert r_hit.cosine_similarity is not None and s_hit.cosine_similarity is not None
        assert abs(r_hit.cosine_similarity - s_hit.cosine_similarity) < 2e-3

    slab_file = db_path.parent / "vectors.vectors_4.f16"
    meta_file = db_path.parent / "vectors.vectors_4.meta.json"
    assert slab_file.is_file() and meta_file.is_file()

    # Re-opening store reuses slab cleanly; DB writes rebuild without WinError 32
    reopened = IndexStore(db_path, vector_backend="ssd")
    reopened_hits = reopened.hybrid_search_rrf("thevenin", q_vec, top_k=3, include_fts=False)
    assert len(reopened_hits) == 3

    assert reopened.delete_artifact_by_source("file:///gen1.epub") is True
    after_del = reopened.hybrid_search_rrf("thevenin", q_vec, top_k=3, include_fts=False)
    assert len(after_del) == 2


def test_opt_in_scanned_pdf_ocr_via_liteparse_and_select_books(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scanned_pdf = tmp_path / "Scanned Circuits - Author.pdf"
    _make_blank_scanned_pdf(scanned_pdf)

    # Registry lookup for lit.exe
    fake_lit = tmp_path / "lit.exe"
    fake_lit.write_bytes(b"MZ")
    reg_path = tmp_path / "ecosystem-registry.json"
    reg_path.write_text(
        json.dumps({"toolchains": {"liteparse": str(fake_lit)}}),
        encoding="utf-8",
    )
    monkeypatch.setenv("LOCAL_ECOSYSTEM_REGISTRY", str(reg_path))
    assert find_liteparse_binary() == fake_lit

    # Default ocr_scanned=False must NOT invoke lit.exe
    invoked: list[list[str]] = []

    def fail_if_called(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("lit.exe should not run when ocr_scanned=False")

    monkeypatch.setattr("rag_manager.connectors.books.subprocess.run", fail_if_called)
    no_ocr_payload = extract_pdf_book(
        scanned_pdf,
        cache_dir=tmp_path / "cache",
        render_images="none",
        ocr_scanned=False,
    )
    assert no_ocr_payload.chunks == []
    assert no_ocr_payload.metadata["ocr_used"] is False

    # Opt-in ocr_scanned=True runs lit.exe and extracts OCR text chunks
    def fake_lit_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        invoked.append(cmd)
        out_idx = cmd.index("-o") + 1
        Path(cmd[out_idx]).write_text(
            json.dumps(
                {
                    "total_pages": 1,
                    "pages": [
                        {
                            "page": 1,
                            "text": "Faraday law of electromagnetic induction from scanned PDF.",
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr("rag_manager.connectors.books.subprocess.run", fake_lit_run)
    cfg = RagConfig(
        project_root=tmp_path,
        db_path=tmp_path / "ocr.sqlite3",
        cache_dir=tmp_path / "cache",
    )
    svc = RagService(cfg, embedder=_mock_embedder())
    try:
        res = svc.ingest_book(
            scanned_pdf,
            render_images="none",
            ocr_scanned=True,
        )
        assert res.status == "indexed"
        assert res.text_chunks == 1
        assert len(invoked) == 1 and str(fake_lit) == invoked[0][0]
        hits = svc.search("Faraday induction", top_k=2)["hits"]
        assert len(hits) == 1 and "scanned PDF" in hits[0]["text_content"]
    finally:
        svc.close()

    # Verify scripts/select_books.py --include-scanned keeps scanned PDFs when opted in
    import importlib.util

    sb_path = Path(__file__).resolve().parents[1] / "scripts" / "select_books.py"
    spec = importlib.util.spec_from_file_location("select_books", sb_path)
    assert spec is not None and spec.loader is not None
    sb = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sb)

    books_root = tmp_path / "Books"
    ee_dir = books_root / "Electrical Engineering" / "Circuits"
    ee_dir.mkdir(parents=True)
    big_scan = ee_dir / "Scanned Textbook - Smith.pdf"
    # Create a 12-page blank scanned PDF to satisfy min_pages=12
    img = Image.new("RGB", (300, 400), color="white")
    tmp_p = tmp_path / "page.pdf"
    img.save(tmp_p, format="PDF", save_all=True, append_images=[img] * 11)
    doc = pdfium.PdfDocument(str(tmp_p))
    doc.save(str(big_scan))
    doc.close()
    (books_root / "catalogs").mkdir(parents=True, exist_ok=True)
    (books_root / "catalogs" / "catalog_index.json").write_text(
        json.dumps(
            [
                {
                    "domain": "Electrical Engineering",
                    "subfolder": "Circuits",
                    "format": "PDF",
                    "size_bytes": big_scan.stat().st_size,
                    "title": "Scanned Textbook",
                    "author": "Smith",
                    "path": str(big_scan),
                }
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("RAG_MANAGER_DB_PATH", str(tmp_path / "sel.sqlite3"))
    without_scanned = sb.select_candidates(
        track="all", cluster="academic", limit=5, books_root=books_root, include_scanned=False
    )
    assert without_scanned["selected_count"] == 0
    with_scanned = sb.select_candidates(
        track="all", cluster="academic", limit=5, books_root=books_root, include_scanned=True
    )
    assert with_scanned["selected_count"] == 1
    assert with_scanned["selected"][0]["ocr_recommended"] is True
