"""Tests for Islamic cluster routing, dataset downloader, curated importer, and FTS5 lookup."""

from __future__ import annotations

import hashlib
import io
import json
import sqlite3
import zipfile
from pathlib import Path

import httpx
import numpy as np
import pytest
from typer.testing import CliRunner

from rag_manager.cli import app
from rag_manager.clusters import (
    classify_book_cluster,
    describe_clusters,
    infer_artifact_classification,
    parse_cluster_filter,
)
from rag_manager.config import RagConfig
from rag_manager.db import IndexStore
from rag_manager.embedder import OllamaMultimodalClient
from rag_manager.islamic.catalog import build_external_mcp_bundle, describe_islamic_packs
from rag_manager.islamic.downloader import download_islamic_packs
from rag_manager.islamic.importer import ingest_curated_islamic
from rag_manager.islamic.lookup import islamic_lookup, remote_islamic_search
from rag_manager.mcp_server import create_mcp_server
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
                txt = item.get("text", "") if isinstance(item, dict) else str(item)
                vec = np.zeros(8, dtype=np.float32)
                if "mercy" in txt.lower() or "rahman" in txt.lower():
                    vec[0] = 1.0
                elif "niyyah" in txt.lower() or "intention" in txt.lower():
                    vec[1] = 1.0
                else:
                    vec[2] = 1.0
                vecs.append(vec.tolist())
            return httpx.Response(200, json={"embeddings": vecs})
        return httpx.Response(404)

    return httpx.MockTransport(handler)


def _make_sqlite_zip(db_name: str, sql_script: str) -> tuple[bytes, str]:
    tmp_db = Path(db_name)
    if tmp_db.exists():
        tmp_db.unlink()
    conn = sqlite3.connect(":memory:")
    conn.executescript(sql_script)
    raw_bytes = conn.serialize()
    conn.close()

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(db_name, raw_bytes)
    zip_bytes = buf.getvalue()
    sha = hashlib.sha256(raw_bytes).hexdigest()
    return zip_bytes, sha


def test_islamic_cluster_classification_and_aliases(tmp_path: Path) -> None:
    for dom in ("Islam", "Quran", "Tafsir", "Hadith", "Dua", "Fiqh", "Arabic Lexicon", "Seerah"):
        assert classify_book_cluster(domain=dom, title="Sample") == "islamic"

    assert (
        classify_book_cluster(domain="A Very Short Introduction", title="Islamic History: VSI")
        == "islamic"
    )
    assert parse_cluster_filter("islam,deen") == ("islamic",)
    assert parse_cluster_filter("islamic,general") == ("islamic", "general")

    _dom, _sub, clus = infer_artifact_classification(
        file_path=tmp_path / "vault" / "Tafsir Notes.md",
        source_app="obsidian",
        title="Surah Al-Fatihah",
        metadata={"frontmatter": {"tags": ["quran", "tafsir"]}},
    )
    assert clus == "islamic"
    assert any(c["id"] == "islamic" for c in describe_clusters())


def test_downloader_importer_lookup_and_mcp_bundle(tmp_path: Path) -> None:
    hadith_zip, hadith_sha = _make_sqlite_zip(
        "eng-bukhari.sqlite",
        """
        CREATE TABLE hadiths (id INTEGER PRIMARY KEY, narrator TEXT, text TEXT);
        INSERT INTO hadiths VALUES (1, 'Umar', 'Actions are judged by intentions (niyyah).');
        CREATE VIRTUAL TABLE hadiths_fts USING fts5(
            narrator, text, content='hadiths', content_rowid='id'
        );
        INSERT INTO hadiths_fts(rowid, narrator, text)
            VALUES (1, 'Umar', 'Actions are judged by intentions (niyyah).');
        """,
    )
    lex_conn = sqlite3.connect(tmp_path / "hw_src.sqlite")
    lex_conn.executescript(
        """
        CREATE TABLE entries (id INTEGER PRIMARY KEY, root TEXT, word TEXT, definition TEXT);
        INSERT INTO entries VALUES (1, 'رحم', 'رحمة', 'mercy, compassion, grace');
        """
    )
    lex_bytes = lex_conn.serialize()
    lex_conn.close()

    def dl_handler(request: httpx.Request) -> httpx.Response:
        u = str(request.url)
        if u.endswith("ara-quranuthmanienc.json"):
            return httpx.Response(
                200,
                json={
                    "quran": [
                        {"chapter": 1, "verse": 1, "text": "بِسْمِ اللَّهِ الرَّحْمَٰنِ الرَّحِيمِ"},
                        {"chapter": 1, "verse": 2, "text": "الْحَمْدُ لِلَّهِ رَبِّ الْعَالَمِينَ"},
                    ]
                },
            )
        if u.endswith("eng-ummmuhammad.json"):
            return httpx.Response(
                200,
                json={
                    "quran": [
                        {
                            "chapter": 1,
                            "verse": 1,
                            "text": (
                                "In the name of Allah, the Entirely Merciful, "
                                "the Especially Merciful."
                            ),
                        },
                        {
                            "chapter": 1,
                            "verse": 2,
                            "text": "All praise is due to Allah, Lord of the worlds.",
                        },
                    ]
                },
            )
        if u.endswith("ben-muhiuddinkhan.json"):
            return httpx.Response(
                200,
                json={
                    "quran": [
                        {"chapter": 1, "verse": 1, "text": "শুরু করছি আল্লাহর নামে যিনি পরম করুণাময়।"},
                        {
                            "chapter": 1,
                            "verse": 2,
                            "text": "যাবতীয় প্রশংসা আল্লাহ তা'আলার যিনি সকল সৃষ্টি জগতের পালনকর্তা।",
                        },
                    ]
                },
            )
        if "/tafsir/en-tafisr-ibn-kathir/1.json" in u:
            return httpx.Response(
                200,
                json={
                    "ayahs": [
                        {
                            "ayah": 1,
                            "surah": 1,
                            "text": "Ar-Rahman and Ar-Rahim derive from mercy (rahmah).",
                        }
                    ]
                },
            )
        if "/tafsir/bn-tafseer-ibn-e-kaseer/1.json" in u:
            return httpx.Response(
                200,
                json={
                    "ayahs": [
                        {"ayah": 1, "surah": 1, "text": "রহমান ও রহীম উভয়ই দয়া ও করুণার অর্থ বহন করে।"}
                    ]
                },
            )
        if u.endswith("nawawi40.json"):
            return httpx.Response(
                200,
                json={
                    "metadata": {
                        "english": {"title": "Forty Hadith Nawawi", "author": "Imam Nawawi"}
                    },
                    "chapters": [{"id": 1, "english": "Intentions"}],
                    "hadiths": [
                        {
                            "idInBook": 1,
                            "chapterId": 1,
                            "arabic": "إنما الأعمال بالنيات",
                            "english": {
                                "narrator": "Umar ibn al-Khattab:",
                                "text": "Actions are judged by intentions (niyyah).",
                            },
                        }
                    ],
                },
            )
        if u.endswith("riyad_assalihin.json"):
            return httpx.Response(
                200,
                json={
                    "metadata": {"english": {"title": "Riyad as-Salihin", "author": "Imam Nawawi"}},
                    "chapters": [],
                    "hadiths": [],
                },
            )
        if u.endswith("all_info.json"):
            return httpx.Response(
                200,
                json={
                    "eng": [
                        {
                            "book": "eng-bukhari",
                            "zip_path": "eng/eng-bukhari.sqlite.zip",
                            "checksum": hadith_sha,
                        }
                    ]
                },
            )
        if u.endswith("eng-bukhari.sqlite.zip"):
            return httpx.Response(200, content=hadith_zip)
        if u.endswith("bukhari.json") or u.endswith("muslim.json"):
            return httpx.Response(200, json={"hadiths": []})
        if u.endswith("hanswehr.sqlite"):
            return httpx.Response(200, content=lex_bytes)
        if u.endswith("lanelexicon.sqlite") or u.endswith("arabicdictionary.sqlite"):
            return httpx.Response(200, content=lex_bytes)
        if u.endswith("quran-morphology.txt"):
            return httpx.Response(200, text="1:1:1\tبِسْمِ\tN\tROOT:سمو\n")
        if u.endswith("Combined%20Result.sql"):
            return httpx.Response(200, text="-- bangla word by word sql\n")
        if u.endswith("hisn.json") or u.endswith("husn_en.json"):
            return httpx.Response(
                200, json=[{"title": "Morning Azkar", "text": "SubhanAllah wa bihamdihi"}]
            )
        if u.endswith("hisnul.xml"):
            return httpx.Response(200, text="<hisn><dua>Morning</dua></hisn>")
        if u.endswith("seerah.json"):
            return httpx.Response(200, json=[{"year": "622 CE", "event": "Hijrah to Madinah"}])
        if "islamhouse" in u and "get-categories-tree" in u:
            return httpx.Response(200, json=[{"id": 10, "title": "Islamic Politics and Fiqh"}])
        if "islamhouse" in u and "get-category-items" in u:
            return httpx.Response(
                200, json={"data": [{"id": 99, "title": "Siyasa Shariah Overview"}]}
            )
        if "hadeethenc" in u and "categories/list" in u:
            return httpx.Response(200, json=[{"id": "1", "title": "Fiqh & Worship"}])
        if "hadeethenc" in u and "hadeeths/list" in u:
            return httpx.Response(
                200, json={"data": [{"id": "55", "title": "Hadith on Governance"}]}
            )
        return httpx.Response(404)

    datasets_root = tmp_path / "_datasets"
    dl_client = httpx.Client(transport=httpx.MockTransport(dl_handler))
    manifest = download_islamic_packs(
        dest_root=datasets_root,
        languages=("ar", "en", "bn"),
        tafsir_surahs=(1,),
        client=dl_client,
    )
    dl_client.close()
    assert (datasets_root / "manifest.json").is_file()
    assert (datasets_root / "external_dbs").is_dir()
    assert manifest["packs"]["quran"]["downloaded"] == 3
    assert manifest["packs"]["hadith_full"]["errors"] == []

    # Curated importer must refuse non-curated packs like hadith_full
    db_path = tmp_path / "rag.sqlite3"
    cfg = RagConfig(project_root=tmp_path, db_path=db_path, cache_dir=tmp_path / "cache")
    emb_client = httpx.Client(transport=_fake_ollama_transport(), base_url="http://127.0.0.1:11434")
    embedder = OllamaMultimodalClient(client=emb_client)
    store = IndexStore(db_path)
    svc = RagService(cfg, store=store, embedder=embedder)

    try:
        with pytest.raises(ValueError, match="strictly allows only"):
            ingest_curated_islamic(
                store=store,
                embedder=embedder,
                datasets_root=datasets_root,
                include=("hadith_full",),
            )

        res = ingest_curated_islamic(
            store=store,
            embedder=embedder,
            datasets_root=datasets_root,
            include=("quran", "tafsir", "hadith_core"),
        )
        assert res["artifacts_indexed"] == 4  # 1 surah + 2 tafsir editions + nawawi40
        assert res["artifacts_skipped"] == 0

        # Idempotent re-run skips unchanged artifacts
        res2 = ingest_curated_islamic(
            store=store,
            embedder=embedder,
            datasets_root=datasets_root,
            include=("quran", "tafsir", "hadith_core"),
        )
        assert res2["artifacts_indexed"] == 0
        assert res2["artifacts_skipped"] == 4

        # Cluster-scoped retrieval finds Quran/Tafsir under islamic and blocks general
        hit_isl = svc.search("Merciful", cluster="islamic", top_k=5)
        assert hit_isl["count"] >= 1
        assert {h["cluster"] for h in hit_isl["hits"]} == {"islamic"}
        hit_bn = svc.search("করুণাময়", cluster="islamic", fts_only=True, top_k=5)
        assert hit_bn["count"] >= 1
        hit_gen = svc.search("Merciful", cluster="general", top_k=5)
        assert hit_gen["count"] == 0

        # Offline FTS5 / lexicon / dua / seerah / starter lookup
        assert (
            islamic_lookup("niyyah", scope="hadith", lang="en", datasets_root=datasets_root)[
                "count"
            ]
            == 1
        )
        assert (
            islamic_lookup("rahmah", scope="tafsir", lang="en", datasets_root=datasets_root)[
                "count"
            ]
            == 1
        )
        assert islamic_lookup("mercy", scope="lexicon", datasets_root=datasets_root)["count"] >= 1
        assert (
            islamic_lookup("Morning Azkar", scope="dua", datasets_root=datasets_root)["count"] >= 1
        )
        assert islamic_lookup("Madinah", scope="seerah", datasets_root=datasets_root)["count"] == 1
        assert islamic_lookup("Siyasa", scope="starter", datasets_root=datasets_root)["count"] >= 1

        # MCP server registers rag_islamic_lookup
        mcp = create_mcp_server(svc)
        assert mcp is not None
    finally:
        svc.close()

    # CLI commands + MCP bundle
    runner = CliRunner()
    packs_res = runner.invoke(app, ["islamic", "packs", "--json"])
    assert packs_res.exit_code == 0
    assert len(describe_islamic_packs()) == 7

    lkp_res = runner.invoke(
        app,
        [
            "islamic",
            "lookup",
            "Madinah",
            "--scope",
            "seerah",
            "--dest",
            str(datasets_root),
            "--json",
        ],
    )
    assert lkp_res.exit_code == 0
    assert json.loads(lkp_res.output)["count"] == 1

    bundle = build_external_mcp_bundle(rag_manager_token="tok_test")
    assert "quran-official" in bundle["mcpServers"]
    assert "rag-manager" in bundle["mcpServers"]

    # Live remote search helper (mocked HTTP)
    rem_client = httpx.Client(transport=httpx.MockTransport(dl_handler))
    try:
        # Use a dedicated mock handler for Turath search
        def rem_handler(request: httpx.Request) -> httpx.Response:
            u = str(request.url)
            if "api.turath.io/search" in u:
                return httpx.Response(
                    200,
                    json={"data": [{"book_id": 12, "page_id": 3, "text": "Fiqh ruling"}]},
                )
            if "hadeethenc" in u:
                return httpx.Response(200, json=[{"id": "1", "title": "Fiqh & Worship"}])
            if "islamhouse" in u:
                return httpx.Response(200, json=[{"id": 10, "title": "Fiqh Politics"}])
            return httpx.Response(404)

        rem_c = httpx.Client(transport=httpx.MockTransport(rem_handler))
        try:
            rem = remote_islamic_search("Fiqh", source="all", lang="en", client=rem_c)
            assert rem["count"] == 3
            assert rem["errors"] == []
        finally:
            rem_c.close()
    finally:
        rem_client.close()
