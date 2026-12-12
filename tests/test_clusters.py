"""Tests for 3-cluster isolation, schema migration/backfill, search modes, and book selection."""

from __future__ import annotations

import importlib.util
import json
import sqlite3
import zipfile
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from rag_manager.catalog import BookCatalogService
from rag_manager.cli import app
from rag_manager.clusters import (
    classify_book_cluster,
    infer_artifact_classification,
    parse_cluster_filter,
)
from rag_manager.config import RagConfig
from rag_manager.db import (
    ConceptEdgeRecord,
    ConceptMentionRecord,
    ConceptRecord,
    IndexStore,
    SummaryNodeRecord,
)
from rag_manager.embedder import OllamaMultimodalClient
from rag_manager.kg_pipeline import KgPipelineManager
from rag_manager.server import create_app
from rag_manager.service import RagService
from rag_manager.xref import ArtifactPayload, ChunkInput


def _load_select_candidates() -> Any:
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "select_books.py"
    spec = importlib.util.spec_from_file_location("select_books", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.select_candidates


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
                if "equilibrium" in text.lower():
                    vec[0] = 1.0
                else:
                    vec[1] = 1.0
                vecs.append(vec.tolist())
            return httpx.Response(200, json={"embeddings": vecs})
        return httpx.Response(404)

    return httpx.MockTransport(handler)


def _write_epub(path: Path, body: str) -> None:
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
            <package xmlns="http://www.idpf.org/opf" version="2.0">
              <manifest>
                <item id="ch1" href="ch1.xhtml" media-type="application/xhtml+xml"/>
              </manifest>
              <spine><itemref idref="ch1"/></spine>
            </package>""",
        )
        zf.writestr("OEBPS/ch1.xhtml", f"<html><body><h1>Intro</h1><p>{body}</p></body></html>")


def test_cluster_classification_and_parsing(tmp_path: Path) -> None:
    assert classify_book_cluster(domain="Electrical Engineering", title="Circuits") == "academic"
    assert classify_book_cluster(domain="English", title="Academic Writing") == "academic"
    assert classify_book_cluster(domain="Health", subfolder="HSC Biology") == "academic"
    assert (
        classify_book_cluster(
            domain="General Knowledge", subfolder="Earth and Environmental Science"
        )
        == "academic"
    )
    assert classify_book_cluster(domain="Thinking", title="Systems Thinking") == "cognition"
    assert classify_book_cluster(domain="Improving Myself", title="Atomic Habits") == "cognition"
    assert classify_book_cluster(domain="Politics", title="Geopolitics") == "general"
    assert classify_book_cluster(domain="Money", title="Personal Finance") == "general"
    assert classify_book_cluster(domain="Islam", title="Seerah") == "islamic"

    # A Very Short Introduction routes per subject
    assert (
        classify_book_cluster(
            domain="A Very Short Introduction", title="Quantum Theory: A Very Short Introduction"
        )
        == "academic"
    )
    assert (
        classify_book_cluster(
            domain="A Very Short Introduction", title="Logic: A Very Short Introduction"
        )
        == "cognition"
    )
    assert (
        classify_book_cluster(
            domain="A Very Short Introduction", title="Diplomacy: A Very Short Introduction"
        )
        == "general"
    )

    # Pentagram note classification
    dom, _sub, clus = infer_artifact_classification(
        file_path=tmp_path / "vault" / "EE" / "KVL.md",
        source_app="obsidian",
        title="Kirchhoff Voltage Law",
        metadata={"frontmatter": {"tags": ["circuits", "ee"]}},
    )
    assert dom == "pentagram:obsidian"
    assert clus == "academic"

    assert parse_cluster_filter(None) is None
    assert parse_cluster_filter("all") is None
    assert parse_cluster_filter("stem,mind") == ("academic", "cognition")
    with pytest.raises(ValueError, match="Unknown cluster"):
        parse_cluster_filter("bogus_cluster")


def test_cluster_isolation_across_hybrid_graph_associative_and_summary(tmp_path: Path) -> None:
    books_root = tmp_path / "Books"
    db_path = tmp_path / "rag.sqlite3"
    cfg = RagConfig(
        project_root=tmp_path,
        db_path=db_path,
        cache_dir=tmp_path / "cache",
        books_root=books_root,
    )
    client = httpx.Client(transport=_fake_transport(), base_url="http://127.0.0.1:11434")
    embedder = OllamaMultimodalClient(client=client)
    store = IndexStore(db_path)
    svc = RagService(cfg, store=store, embedder=embedder)

    try:
        items = [
            ("Physics", "Physics Equilibrium.epub", "Thermal equilibrium and potential energy."),
            ("Thinking", "Mental Equilibrium.epub", "Cognitive equilibrium in mental models."),
            ("Politics", "Market Equilibrium.epub", "Economic equilibrium in global politics."),
        ]
        aids: dict[str, str] = {}
        for dom, fname, txt in items:
            fp = books_root / dom / fname
            fp.parent.mkdir(parents=True, exist_ok=True)
            fp.write_text(txt, encoding="utf-8")
            payload = ArtifactPayload(
                xref_id=f"xref_{dom.lower()}",
                source_app="books",
                source_uri=fp.as_uri(),
                title=fp.stem,
                author="Tester",
                file_path=fp,
                content_hash=f"hash_{dom.lower()}",
                chunks=[
                    ChunkInput(chunk_index=0, modality="text", text_content=txt, page_number=1)
                ],
                metadata={"format": "EPUB"},
            )
            aid = store.upsert_artifact(
                payload,
                embeddings=[[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]],
                embedding_model="embeddinggemma-2:440m",
            )
            aids[dom] = aid

        # Seed concepts, cross-cluster edges, and RAPTOR summaries for retrieval tests
        store.apply_graph_extraction(
            concepts=[
                ConceptRecord("c_stem", "Thermal Equilibrium", "concept"),
                ConceptRecord("c_cog", "Cognitive Equilibrium", "concept"),
                ConceptRecord("c_pol", "Political Equilibrium", "concept"),
            ],
            edges=[
                ConceptEdgeRecord("c_stem", "c_cog", "ANALOGY_OF", 0.8),
                ConceptEdgeRecord("c_cog", "c_pol", "CONTRASTS_WITH", 0.7),
            ],
            mentions=[
                ConceptMentionRecord(
                    "c_stem", f"{aids['Physics']}_c00000", aids["Physics"], "xref_physics"
                ),
                ConceptMentionRecord(
                    "c_cog", f"{aids['Thinking']}_c00000", aids["Thinking"], "xref_thinking"
                ),
                ConceptMentionRecord(
                    "c_pol", f"{aids['Politics']}_c00000", aids["Politics"], "xref_politics"
                ),
            ],
            states=[],
        )
        blob = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32).tobytes()
        store.upsert_summary_nodes(
            [
                SummaryNodeRecord(
                    "s_stem",
                    aids["Physics"],
                    0,
                    "STEM Eq",
                    "Thermal equilibrium summary",
                    embedding_blob=blob,
                ),
                SummaryNodeRecord(
                    "s_cog",
                    aids["Thinking"],
                    0,
                    "Cog Eq",
                    "Cognitive equilibrium summary",
                    embedding_blob=blob,
                ),
                SummaryNodeRecord(
                    "s_pol",
                    aids["Politics"],
                    0,
                    "Pol Eq",
                    "Political equilibrium summary",
                    embedding_blob=blob,
                ),
            ]
        )

        # 1. Isolated academic query blocks cognition and general in every mode
        for mode in ("hybrid", "graph", "associative", "summary"):
            res = svc.search("equilibrium", cluster="academic", mode=mode, top_k=10)
            assert res["cluster"] == "academic"
            assert {h["cluster"] for h in res["hits"]} == {"academic"}
            assert {h["domain"] for h in res["hits"]} == {"Physics"}
            if mode == "associative":
                assert {c["name"] for c in res["associative_concepts"]} == {"Thermal Equilibrium"}
            if mode == "summary":
                assert {s["summary_id"] for s in res["summaries"]} == {"s_stem"}

        # 2. Combined academic,cognition allows bridges while excluding Politics
        res_pair = svc.search(
            "equilibrium", cluster="academic,cognition", mode="associative", top_k=10
        )
        assert {h["cluster"] for h in res_pair["hits"]} == {"academic", "cognition"}
        assert "Politics" not in {h["domain"] for h in res_pair["hits"]}

        # 3. Default / 'all' preserves full cross-cluster recall
        res_all = svc.search("equilibrium", mode="hybrid", top_k=10)
        assert res_all["cluster"] == "all"
        assert {h["cluster"] for h in res_all["hits"]} == {"academic", "cognition", "general"}

        # 4. REST API + DeepTutor collection compatibility + Catalog cluster filtering
        app_http = create_app(svc, api_token="tok_cluster")
        tclient = TestClient(app_http, base_url="http://127.0.0.1:27130")
        headers = {"Authorization": "Bearer tok_cluster"}
        r_acad = tclient.post(
            "/retrieve",
            json={"query": "equilibrium", "collection": "academic", "top_k": 10},
            headers=headers,
        )
        assert r_acad.status_code == 200
        assert {h["cluster"] for h in r_acad.json()["hits"]} == {"academic"}

        r_legacy = tclient.post(
            "/retrieve",
            json={"query": "equilibrium", "collection": "DE-all", "top_k": 10},
            headers=headers,
        )
        assert r_legacy.status_code == 200
        assert len(r_legacy.json()["hits"]) == 3
        # 5. KgPipelineManager.list_books exposes domain and cluster metadata
        listed = {b["title"]: b for b in KgPipelineManager(svc).list_books()}
        assert listed["Physics Equilibrium"]["domain"] == "Physics"
        assert listed["Physics Equilibrium"]["cluster"] == "academic"
        assert listed["Mental Equilibrium"]["cluster"] == "cognition"
        assert listed["Market Equilibrium"]["cluster"] == "general"
    finally:
        svc.close()


def test_legacy_db_migration_and_cli_backfill(tmp_path: Path) -> None:
    db_path = tmp_path / "legacy.sqlite3"
    books_root = tmp_path / "Books"
    book_fp = books_root / "Physics" / "Basic Physics" / "Waves - Author.epub"
    book_fp.parent.mkdir(parents=True, exist_ok=True)
    book_fp.write_text("dummy", encoding="utf-8")

    # Create a pre-cluster SQLite database missing domain/subfolder/cluster columns
    con = sqlite3.connect(db_path)
    con.executescript(
        """
        CREATE TABLE artifacts (
            artifact_id TEXT PRIMARY KEY,
            xref_id TEXT NOT NULL,
            source_app TEXT NOT NULL,
            source_uri TEXT NOT NULL UNIQUE,
            title TEXT NOT NULL,
            author TEXT NOT NULL,
            file_path TEXT NOT NULL,
            content_hash TEXT NOT NULL,
            metadata_json TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        CREATE TABLE chunks (
            chunk_id TEXT PRIMARY KEY,
            artifact_id TEXT NOT NULL,
            chunk_index INTEGER NOT NULL,
            modality TEXT NOT NULL,
            page_number INTEGER,
            chapter TEXT,
            text_content TEXT NOT NULL,
            image_path TEXT,
            embedding_model TEXT NOT NULL,
            embedding_dim INTEGER NOT NULL,
            embedding_blob BLOB NOT NULL,
            created_at TEXT NOT NULL
        );
        CREATE VIRTUAL TABLE chunks_fts USING fts5(
            chunk_id UNINDEXED, artifact_id UNINDEXED, title, chapter, text_content
        );
        """
    )
    con.execute(
        "INSERT INTO artifacts VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            "art_1",
            "xref_1",
            "books",
            book_fp.as_uri(),
            "Waves",
            "Author",
            str(book_fp),
            "h1",
            json.dumps({"format": "EPUB"}),
            "2026-01-01T00:00:00Z",
        ),
    )
    blob = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32).tobytes()
    con.execute(
        "INSERT INTO chunks VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            "art_1_c00000",
            "art_1",
            0,
            "text",
            1,
            "Ch1",
            "wave interference",
            None,
            "m",
            4,
            blob,
            "2026-01-01",
        ),
    )
    con.execute(
        "INSERT INTO chunks_fts VALUES (?, ?, ?, ?, ?)",
        ("art_1_c00000", "art_1", "Waves", "Ch1", "wave interference"),
    )
    con.commit()
    con.close()

    runner = CliRunner()
    res = runner.invoke(app, ["cluster-backfill", "--db", str(db_path), "--json"])
    assert res.exit_code == 0, res.output
    data = json.loads(res.output)
    assert data["updated"] == 1
    assert data["clusters"] == {"academic": 1}

    search_res = runner.invoke(
        app,
        ["search", "wave", "--cluster", "academic", "--fts-only", "--db", str(db_path), "--json"],
    )
    assert search_res.exit_code == 0, search_res.output
    hits = json.loads(search_res.output)["hits"]
    assert len(hits) == 1
    assert hits[0]["domain"] == "Physics"
    assert hits[0]["cluster"] == "academic"


def test_select_books_explicit_domain_and_forex_filter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    books_root = tmp_path / "Books"
    (books_root / "catalogs").mkdir(parents=True, exist_ok=True)
    pol_epub = books_root / "Politics" / "Statecraft - Author A.epub"
    money_epub = books_root / "Money" / "Index Funds - Author B.epub"
    forex_pdf = books_root / "Money" / "Forex" / "FX Chart Cheat Sheet - Author C.epub"
    think_epub = books_root / "Thinking" / "Clear Thinking - Author D.epub"

    body = "Detailed conceptual explanation of systems and structure. " * 20
    for p in (pol_epub, money_epub, forex_pdf, think_epub):
        _write_epub(p, body)

    entries = [
        {
            "title": "Statecraft",
            "domain": "Politics",
            "subfolder": ".",
            "format": "EPUB",
            "size_bytes": 20000,
            "path": str(pol_epub),
        },
        {
            "title": "Index Funds",
            "domain": "Money",
            "subfolder": ".",
            "format": "EPUB",
            "size_bytes": 20000,
            "path": str(money_epub),
        },
        {
            "title": "FX Chart Cheat Sheet",
            "domain": "Money",
            "subfolder": "Forex",
            "format": "EPUB",
            "size_bytes": 20000,
            "path": str(forex_pdf),
        },
        {
            "title": "Clear Thinking",
            "domain": "Thinking",
            "subfolder": ".",
            "format": "EPUB",
            "size_bytes": 20000,
            "path": str(think_epub),
        },
    ]
    (books_root / "catalogs" / "catalog_index.json").write_text(
        json.dumps(entries), encoding="utf-8"
    )

    monkeypatch.setenv("RAG_MANAGER_DB_PATH", str(tmp_path / "rag.sqlite3"))

    select_candidates = _load_select_candidates()

    # Explicit --domain Politics must NOT drop Politics even with default track='all'
    pol_res = select_candidates(track="all", domain="Politics", limit=5, books_root=books_root)
    assert pol_res["selected_count"] == 1
    assert pol_res["selected"][0]["domain"] == "Politics"
    assert pol_res["selected"][0]["cluster"] == "general"

    # Money/Forex must be rejected unless allow_noisy_subfolders=True
    money_res = select_candidates(track="all", domain="Money", limit=5, books_root=books_root)
    assert money_res["selected_count"] == 1
    assert money_res["selected"][0]["title"] == "Index Funds"
    assert money_res["rejection_counts"].get("non_conceptual_subfolder") == 1

    # --cluster cognition selects only Thinking
    cog_res = select_candidates(cluster="cognition", limit=5, books_root=books_root)
    assert [b["title"] for b in cog_res["selected"]] == ["Clear Thinking"]

    # CatalogService exposes clusters metadata cleanly
    store = IndexStore(tmp_path / "rag.sqlite3")
    cat = BookCatalogService(books_root, store)
    q_cog = cat.query(cluster="cognition")
    assert q_cog["total_matched"] == 1
    assert q_cog["books"][0]["cluster"] == "cognition"


def test_repo_doc_isolation_backfill_and_ingest_event_stage1(tmp_path: Path) -> None:
    doc_file = tmp_path / "PRODUCT.md"
    doc_file.write_text(
        "# Product Intent\n\n## Deterministic Verifier\nConnects `EE STEM Lab` and `SymPy`.\n",
        encoding="utf-8",
    )
    cfg = RagConfig(
        project_root=tmp_path,
        db_path=tmp_path / "docs.sqlite3",
        cache_dir=tmp_path / "cache",
        books_root=tmp_path / "Books",
        obsidian_vault_path=tmp_path / "Nihon",
    )
    embedder = OllamaMultimodalClient(
        delay_ms=0,
        image_delay_ms=0,
        client=httpx.Client(base_url="http://127.0.0.1:11434", transport=_fake_transport()),
    )
    svc = RagService(cfg, store=IndexStore(cfg.db_path), embedder=embedder)
    try:
        res = svc.ingest_event(
            source_app="obsidian",
            file_path=doc_file,
            xref_id="doc:ee-stem-lab:docs/PRODUCT.md",
            fts_only=True,
        )
        assert res["status"] == "indexed"

        # Verify repo-docs domain isolation and Stage 1 structural concept extraction
        with svc.store.connect(read_only=True) as conn:
            row = conn.execute(
                "SELECT domain, subfolder, cluster FROM artifacts WHERE xref_id = ?",
                ("doc:ee-stem-lab:docs/PRODUCT.md",),
            ).fetchone()
            assert row is not None
            assert row["domain"] == "repo-docs:ee-stem-lab"
            assert row["subfolder"] == "ee-stem-lab"
            assert row["cluster"] == "general"

        # Simulate legacy pentagram:obsidian tag in metadata_json and ensure backfill fixes it
        with svc.store.connect(read_only=False) as conn:
            conn.execute(
                "UPDATE artifacts SET domain='pentagram:obsidian', "
                'metadata_json=\'{"domain":"pentagram:obsidian"}\' '
                "WHERE xref_id='doc:ee-stem-lab:docs/PRODUCT.md'"
            )
            conn.commit()

        bf = svc.store.backfill_artifact_clusters(books_root=cfg.books_root)
        assert bf["updated"] == 1
        with svc.store.connect(read_only=True) as conn:
            fixed = conn.execute(
                "SELECT domain, cluster FROM artifacts WHERE xref_id = ?",
                ("doc:ee-stem-lab:docs/PRODUCT.md",),
            ).fetchone()
            assert fixed["domain"] == "repo-docs:ee-stem-lab"
            assert fixed["cluster"] == "general"

        gstats = svc.graph_stats()["graph"]
        assert gstats["concepts"] >= 1
        assert gstats["extracted_chunks"] >= 1
    finally:
        svc.close()
