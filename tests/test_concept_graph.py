"""Tests for the resumable LightRAG-style concept graph and graph-aware retrieval."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from rag_manager.cli import app
from rag_manager.config import RagConfig
from rag_manager.db import GraphChunk, IndexStore, SummaryNodeRecord
from rag_manager.embedder import OllamaMultimodalClient
from rag_manager.graph import (
    LLM_PASS,
    STRUCTURAL_PASS,
    ConceptGraphExtractor,
    ConceptLLMClient,
    ConceptLLMError,
    ExtractedConcept,
    ExtractedRelation,
    Extraction,
    ExtractorConfig,
    GeminiConceptClient,
    OpenAICompatibleConceptClient,
    SummarizerConfig,
    create_llm_client,
    extract_structural,
    parse_llm_extraction,
    personalized_pagerank,
    summarize_raptor,
)
from rag_manager.server import create_app
from rag_manager.service import RagService
from rag_manager.xref import ArtifactPayload, ChunkInput


def _seed_artifact(
    store: IndexStore, texts: list[str], *, content_hash: str = "hash-v1"
) -> tuple[str, list[str]]:
    chunks = [
        ChunkInput(
            chunk_index=idx,
            modality="text",
            text_content=text,
            chapter=f"Chapter {idx + 1}",
        )
        for idx, text in enumerate(texts)
    ]
    payload = ArtifactPayload(
        xref_id="xref_book_test",
        source_app="books",
        source_uri="file:///tmp/test-book.pdf",
        title="Working Memory Handbook",
        author="Tester",
        file_path=Path("/tmp/test-book.pdf"),
        content_hash=content_hash,
        chunks=chunks,
    )
    artifact_id = store.upsert_artifact(
        payload,
        embeddings=[[1.0, 0.0] for _ in chunks],
        embedding_model="stub-model",
    )
    return artifact_id, [f"{artifact_id}_c{idx:05d}" for idx in range(len(chunks))]


def _fake_embedder() -> OllamaMultimodalClient:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "stub-model"}]})
        if request.url.path == "/api/embed":
            payload = json.loads(request.content.decode("utf-8"))
            inp = payload.get("input", [])
            count = len(inp) if isinstance(inp, list) else 1
            return httpx.Response(200, json={"embeddings": [[1.0, 0.0]] * count})
        return httpx.Response(404)

    return OllamaMultimodalClient(
        client=httpx.Client(
            base_url="http://127.0.0.1:11434", transport=httpx.MockTransport(handler)
        ),
        delay_ms=0,
        image_delay_ms=0,
    )


def _make_service(tmp_path: Path, *, llm_client: ConceptLLMClient | None = None) -> RagService:
    cfg = RagConfig(
        project_root=tmp_path,
        db_path=tmp_path / "graph.sqlite3",
        cache_dir=tmp_path / "cache",
    )
    return RagService(cfg, store=IndexStore(cfg.db_path), embedder=_fake_embedder())


class _ScriptedLLM:
    """Deterministic mocked cloud LLM for extractor orchestration tests."""

    def __init__(self, extraction: Extraction) -> None:
        self.extraction = extraction
        self.calls: list[str] = []

    def extract(self, chunk: GraphChunk, *, max_concepts: int) -> Extraction:
        self.calls.append(chunk.chunk_id)
        return self.extraction

    def summarize(self, title: str, text: str) -> str:
        return f"Summary of {title}"

    def close(self) -> None:
        return None


def test_structural_pass_extracts_headings_toc_wikilinks_and_anki_fronts() -> None:
    chunk = GraphChunk(
        chunk_id="c1",
        artifact_id="a1",
        xref_id="xref_book_test",
        title="Cognitive Science",
        chapter="Chapter 4",
        content_hash="h1",
        text_content=(
            "# Working Memory\n"
            "4.1 Baddeley Model ................ 42\n"
            "See [[Phonological Loop]] for details.\n"
            "Q: What is the central executive?\n"
            "A: It allocates attention.\n"
        ),
    )
    result = extract_structural(chunk)
    by_name = {c.name: c.type for c in result.concepts}
    assert by_name["Working Memory"] == "heading"
    assert by_name["Baddeley Model"] == "toc"
    assert by_name["Phonological Loop"] == "wikilink"
    assert by_name["What is the central executive"] == "anki_front"
    relations = {(e.source, e.target, e.relation) for e in result.edges}
    assert ("Working Memory", "Phonological Loop", "wikilink") in relations
    assert ("Working Memory", "What is the central executive", "card_front") in relations


def test_llm_json_parsing_is_bounded_and_sanitized() -> None:
    raw = (
        "```json\n"
        '{"concepts":[{"name":"Kirchhoff Law","type":"concept","summary":"Currents sum to zero."}],'
        '"edges":[{"source":"Kirchhoff Law","target":"Circuit Analysis","relation":"applies_to"}]}'
        "\n```"
    )
    parsed = parse_llm_extraction(raw, max_concepts=5)
    assert parsed.concepts[0].name == "Kirchhoff Law"
    assert parsed.concepts[0].type == "concept"
    assert parsed.edges[0].relation == "APPLIES_TO"
    prose = (
        'I will use the shape {concepts, edges}: {"concepts":[{"name":"Myelin"}],"edges":[]} done.'
    )
    assert parse_llm_extraction(prose, max_concepts=5).concepts[0].name == "Myelin"
    with pytest.raises(ConceptLLMError):
        parse_llm_extraction("not json", max_concepts=5)


def test_openai_client_calls_cloud_endpoint_without_ollama() -> None:
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.url.path)
        assert request.url.path.endswith("/chat/completions")
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": (
                                '{"concepts":[{"name":"Myelin","type":"concept"}],"edges":[]}'
                            )
                        }
                    }
                ]
            },
        )

    client = OpenAICompatibleConceptClient(
        base_url="http://127.0.0.1:8317/v1",
        model="stub",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    chunk = GraphChunk("c", "a", "x", "T", None, "Myelin speeds conduction.", "h")
    result = client.extract(chunk, max_concepts=4)
    assert seen == ["/v1/chat/completions"]
    assert result.concepts[0].name == "Myelin"
    client.close()


def test_config_selects_cloud_llm_without_exposing_key() -> None:
    cfg = RagConfig(
        project_root=Path("."),
        db_path=Path("x.sqlite3"),
        cache_dir=Path("cache"),
        llm_provider="gemini",
        llm_api_key="super-secret",
    )
    status = cfg.llm_status()
    assert status["local_ollama_llm"] is False
    assert status["api_key_present"] is True
    assert "super-secret" not in json.dumps(status)
    assert isinstance(create_llm_client(cfg), GeminiConceptClient)


def test_extractor_resumes_by_hash_and_runs_both_passes(tmp_path: Path) -> None:
    store = IndexStore(tmp_path / "resume.sqlite3")
    _, chunk_ids = _seed_artifact(store, ["# Working Memory\nSee [[Chunking]]."])
    extractor = ConceptGraphExtractor(store, config=ExtractorConfig(batch_size=4))

    first = extractor.extract(passes=[STRUCTURAL_PASS])
    assert first["extracted"] == 1
    assert first["mentions_written"] >= 1

    second = extractor.extract(passes=[STRUCTURAL_PASS])
    assert second["extracted"] == 0
    assert second["skipped"] == 1

    with store.connect(read_only=False) as conn:
        conn.execute("UPDATE artifacts SET content_hash = 'hash-v2'")
        conn.commit()

    third = extractor.extract(passes=[STRUCTURAL_PASS])
    assert third["extracted"] == 1

    # LLM pass is tracked independently of the structural pass and writes its own edges.
    llm = _ScriptedLLM(
        Extraction(
            concepts=[ExtractedConcept(name="Cognitive Load", type="concept", summary="s")],
            edges=[
                ExtractedRelation(
                    source="Cognitive Load", target="Working Memory", relation="loads"
                )
            ],
        )
    )
    llm_extractor = ConceptGraphExtractor(store, llm_client=llm)
    assert llm_extractor.extract(passes=[LLM_PASS])["extracted"] == 1
    assert llm.calls == chunk_ids
    assert llm_extractor.extract(passes=[LLM_PASS])["extracted"] == 0

    context = store.graph_context("Cognitive Load")
    assert any(c["name"] == "Cognitive Load" for c in context.concepts)
    assert any(e["relation"] == "loads" for e in context.edges)


def test_graph_and_hybrid_search_use_concept_context(tmp_path: Path) -> None:
    svc = _make_service(tmp_path)
    try:
        _, chunk_ids = _seed_artifact(svc.store, ["# Working Memory and Cognitive Load"])
        svc.extract_graph(passes=[STRUCTURAL_PASS])

        graph_res = svc.search("working memory", mode="graph", fts_only=True, top_k=5)
        assert graph_res["mode"] == "graph_fts_fallback"
        assert graph_res["count"] >= 1
        assert graph_res["graph_context"]["concepts"]
        assert chunk_ids[0] in graph_res["graph_context"]["chunk_ids"]

        hybrid_res = svc.search("working memory", top_k=5)
        assert hybrid_res["mode"] == "hybrid_rrf"
        assert hybrid_res["count"] >= 1
        assert hybrid_res["graph_context"]["concepts"]

        assert svc.search("zzz-nonexistent", mode="graph", fts_only=True)["count"] == 0
        with pytest.raises(ValueError, match="Unknown search mode"):
            svc.search("x", mode="magic")
    finally:
        svc.close()


def test_rest_retrieve_accepts_graph_mode_and_preserves_auth(tmp_path: Path) -> None:
    svc = _make_service(tmp_path)
    try:
        _seed_artifact(svc.store, ["# Working Memory"])
        svc.extract_graph(passes=[STRUCTURAL_PASS])
        app_instance = create_app(svc, api_token="test-token", expected_port=27130)
        headers = {"Authorization": "Bearer test-token"}
        with TestClient(app_instance, base_url="http://127.0.0.1:27130") as client:
            resp = client.post(
                "/retrieve",
                headers=headers,
                json={
                    "query": "working memory",
                    "mode": "graph",
                    "top_k": 3,
                    "collection": "books",
                },
            )
            assert resp.status_code == 200
            body = resp.json()
            assert body["count"] >= 1
            assert body["graph_context"]["concepts"]
            hit = body["hits"][0]
            assert hit["text"] and hit["xref_id"] and hit["source"]

            bad = client.post("/retrieve", headers=headers, json={"query": "x", "mode": "bogus"})
            assert bad.status_code == 400

            extract = client.post(
                "/v1/graph/extract",
                headers=headers,
                json={"passes": ["structural"], "force": True},
            )
            assert extract.status_code == 200
            assert extract.json()["extracted"] == 1

            stats = client.get("/v1/graph/stats", headers=headers)
            assert stats.status_code == 200
            assert stats.json()["graph"]["concepts"] >= 1

            unauth = client.post("/retrieve", json={"query": "working memory", "mode": "graph"})
            assert unauth.status_code == 401
    finally:
        svc.close()


def test_rest_retrieve_supports_associative_and_summary_modes(tmp_path: Path) -> None:
    svc = _make_service(tmp_path)
    try:
        _, chunk_ids = _seed_artifact(svc.store, ["# Working Memory"])
        svc.extract_graph(passes=[STRUCTURAL_PASS])
        svc.store.upsert_summary_nodes(
            [
                SummaryNodeRecord(
                    summary_id="sum_rest",
                    artifact_id=chunk_ids[0].rsplit("_c", 1)[0],
                    level=0,
                    title="Working Memory",
                    summary_text="Working memory holds information briefly.",
                )
            ]
        )
        app_instance = create_app(svc, api_token="test-token", expected_port=27130)
        headers = {"Authorization": "Bearer test-token"}
        with TestClient(app_instance, base_url="http://127.0.0.1:27130") as client:
            for mode, key in (("associative", "associative_concepts"), ("summary", "summaries")):
                resp = client.post(
                    "/retrieve",
                    headers=headers,
                    json={"query": "working memory", "mode": mode, "top_k": 3},
                )
                assert resp.status_code == 200
                body = resp.json()
                assert body[key], f"missing {key} for {mode}"
                assert body["count"] >= 1
    finally:
        svc.close()


def test_cli_graph_extract_and_mode_search_json(tmp_path: Path) -> None:
    store = IndexStore(tmp_path / "cli-graph.sqlite3")
    _seed_artifact(store, ["# Working Memory\nQ: What is chunking?"])
    runner = CliRunner()

    extracted = runner.invoke(app, ["graph", "extract", "--json", "--db", str(store.db_path)])
    assert extracted.exit_code == 0, extracted.stdout
    payload = json.loads(extracted.stdout)
    assert payload["ok"] is True
    assert payload["extracted"] == 1

    stats = runner.invoke(app, ["graph", "stats", "--json", "--db", str(store.db_path)])
    assert stats.exit_code == 0
    assert json.loads(stats.stdout)["graph"]["concepts"] >= 1

    searched = runner.invoke(
        app,
        [
            "search",
            "working memory",
            "--mode",
            "graph",
            "--fts-only",
            "--json",
            "--db",
            str(store.db_path),
        ],
    )
    assert searched.exit_code == 0, searched.stdout
    search_payload = json.loads(searched.stdout)
    assert search_payload["count"] >= 1
    assert search_payload["graph_context"]["concepts"]


def test_learning_ontology_relations_are_canonicalized() -> None:
    raw = json.dumps(
        {
            "concepts": [
                {"name": "Kirchhoff", "type": "concept"},
                {"name": "Ohm", "type": "concept"},
            ],
            "edges": [
                {
                    "source": "Ohm",
                    "target": "Kirchhoff",
                    "relation": "prerequisite_of",
                    "weight": 1.0,
                },
                {"source": "Ohm", "target": "Unknown", "relation": "mystery"},
            ],
        }
    )
    parsed = parse_llm_extraction(raw, max_concepts=4)
    assert parsed.edges[0].relation == "PREREQUISITE_OF"
    assert parsed.edges[1].relation == "APPLIES_TO"


def test_personalized_pagerank_ranks_seed_neighborhood() -> None:
    names = {"a": "Alpha", "b": "Beta", "c": "Gamma"}
    edges = [("a", "b", 1.0), ("b", "c", 1.0)]
    ranked = personalized_pagerank(names, edges, ["a"], top_k=3)
    assert len(ranked) == 3
    assert ranked[0]["concept_id"] in {"a", "b"}
    assert all(0.0 <= item["score"] <= 1.0 for item in ranked)
    assert personalized_pagerank(names, edges, [], top_k=3) == []


def test_associative_and_summary_modes(tmp_path: Path) -> None:
    svc = _make_service(tmp_path)
    try:
        _, chunk_ids = _seed_artifact(svc.store, ["# Working Memory"])
        svc.extract_graph(passes=[STRUCTURAL_PASS])

        associative = svc.search("working memory", mode="associative", fts_only=True, top_k=3)
        assert associative["mode"] == "associative_fts_fallback"
        assert associative["associative_concepts"]
        assert associative["count"] >= 1

        svc.store.upsert_summary_nodes(
            [
                SummaryNodeRecord(
                    summary_id="sum_test",
                    artifact_id=chunk_ids[0].rsplit("_c", 1)[0],
                    level=0,
                    title="Working Memory",
                    summary_text="Working memory briefly holds information.",
                )
            ]
        )
        summary = svc.search("working memory", mode="summary", fts_only=True, top_k=3)
        assert summary["mode"] == "summary_fts_fallback"
        assert summary["summaries"][0]["title"] == "Working Memory"
        assert summary["count"] >= 1
    finally:
        svc.close()


def test_raptor_summarization_is_resumable_with_mocked_llm(tmp_path: Path) -> None:
    store = IndexStore(tmp_path / "raptor.sqlite3")
    _seed_artifact(store, ["# Working Memory", "# Cognitive Load"])
    llm = _ScriptedLLM(Extraction())
    first = summarize_raptor(store, llm, config=SummarizerConfig(max_sections=4))
    assert first["ok"] is True
    assert first["summaries_written"] >= 2
    assert store.graph_stats()["summary_nodes"] >= 2

    second = summarize_raptor(store, llm, config=SummarizerConfig(max_sections=4))
    assert second["summaries_written"] == 0
    assert second["skipped"] >= 1


def test_mcp_exposes_graph_tools(tmp_path: Path) -> None:
    svc = _make_service(tmp_path)
    try:
        app_instance = create_app(svc, api_token="test-token", expected_port=27130)
        headers = {
            "Authorization": "Bearer test-token",
            "Accept": "application/json, text/event-stream",
        }
        with TestClient(app_instance, base_url="http://127.0.0.1:27130") as client:
            resp = client.post(
                "/mcp",
                headers=headers,
                json={
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "tools/list",
                    "params": {},
                },
            )
            assert resp.status_code == 200
            names = {t["name"] for t in resp.json()["result"]["tools"]}
            assert {"rag_graph_extract", "rag_graph_summarize", "rag_graph_stats"} <= names
    finally:
        svc.close()


def test_per_stage_model_config_and_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from rag_manager.graph import OpenAICompatibleConceptClient, create_llm_client

    monkeypatch.setenv("RAG_MANAGER_LLM_MODEL", "default-flash")
    monkeypatch.setenv("RAG_MANAGER_RAPTOR_MODEL", "budget-raptor")
    monkeypatch.setenv("RAG_MANAGER_ONTOLOGY_MODEL", "smart-ontology")
    monkeypatch.setenv("RAG_MANAGER_RERANKER_ENABLED", "true")
    monkeypatch.setenv("RAG_MANAGER_RERANKER_TOP_N", "35")

    cfg = RagConfig.from_environment(tmp_path)
    status = cfg.llm_status()
    assert status["model"] == "default-flash"
    assert status["raptor_model"] == "budget-raptor"
    assert status["ontology_model"] == "smart-ontology"
    assert cfg.reranker_status()["enabled"] is True
    assert cfg.reranker_status()["top_n"] == 35

    raptor_client = create_llm_client(cfg, model_override=cfg.llm_raptor_model)
    onto_client = create_llm_client(cfg, model_override=cfg.llm_ontology_model)
    try:
        assert isinstance(raptor_client, OpenAICompatibleConceptClient)
        assert isinstance(onto_client, OpenAICompatibleConceptClient)
        assert raptor_client.model == "budget-raptor"
        assert onto_client.model == "smart-ontology"
    finally:
        raptor_client.close()
        onto_client.close()


def test_summary_first_ontology_filters_schema_and_resumes(tmp_path: Path) -> None:
    from rag_manager.db import SummaryNodeRecord
    from rag_manager.graph import (
        ExtractedConcept,
        ExtractedRelation,
        Extraction,
        extract_summary_ontology,
    )

    class _FakeOntoLLM:
        def __init__(self) -> None:
            self.calls = 0

        def extract(self, chunk: object, *, max_concepts: int) -> Extraction:
            self.calls += 1
            return Extraction(
                concepts=[
                    ExtractedConcept(name="Ohm's Law", type="concept", summary="V = IR"),
                    ExtractedConcept(name="Kirchhoff's Laws", type="concept", summary="KVL/KCL"),
                ],
                edges=[
                    ExtractedRelation("Ohm's Law", "Kirchhoff's Laws", "PREREQUISITE_OF", 1.0),
                    ExtractedRelation("Richard Feynman", "Six Easy Pieces", "authored", 1.0),
                ],
            )

        def summarize(self, title: str, text: str) -> str:
            return "summary"

        def close(self) -> None:
            return None

    store = IndexStore(tmp_path / "onto.sqlite3")
    art_id, _ = _seed_artifact(store, ["Ohm's law and Kirchhoff's laws in DC circuits."])
    store.upsert_summary_nodes(
        [
            SummaryNodeRecord(
                summary_id="sum_ch1",
                artifact_id=art_id,
                level=0,
                parent_id=None,
                title="Chapter 1: DC Circuits",
                summary_text=(
                    "Ohm's Law is a prerequisite for Kirchhoff's Voltage and Current Laws."
                ),
                embedding_blob=None,
            )
        ]
    )

    llm = _FakeOntoLLM()
    res1 = extract_summary_ontology(store, llm, level=0, strict_relations=True)
    assert res1["ok"] is True
    assert res1["scanned"] == 1
    assert res1["extracted"] == 1
    assert res1["edges_written"] == 1
    assert res1["edges_filtered"] == 1
    assert llm.calls == 1

    # Second run skips cached summary_id (pause/resume)
    res2 = extract_summary_ontology(store, llm, level=0, strict_relations=True)
    assert res2["skipped"] == 1
    assert res2["extracted"] == 0
    assert llm.calls == 1


def test_reranker_lexical_http_and_service_search(tmp_path: Path) -> None:
    import httpx

    from rag_manager.db import SearchHit
    from rag_manager.reranker import HttpCrossEncoderReranker, LexicalContextualReranker

    def _hit(cid: str, title: str, text: str, score: float) -> SearchHit:
        return SearchHit(
            chunk_id=cid,
            artifact_id="art_1",
            xref_id="xref_1",
            title=title,
            author="Author",
            source_app="books",
            source_uri="file:///book.pdf",
            file_path="book.pdf",
            modality="text",
            page_number=1,
            chapter="Ch 1",
            text_content=text,
            image_path=None,
            rrf_score=score,
            fts_rank=1,
            vector_rank=1,
            cosine_similarity=0.8,
        )

    hits = [
        _hit("c1", "General Notes", "Some unrelated text about apples.", 0.50),
        _hit("c2", "Maxwell Equations", "Gauss law relates electric flux to charge.", 0.45),
    ]
    lexical = LexicalContextualReranker()
    reranked = lexical.rerank("Gauss law electric flux", hits, top_k=2)
    assert reranked[0].chunk_id == "c2"

    transport = httpx.MockTransport(
        lambda req: httpx.Response(
            200,
            json={
                "results": [
                    {"index": 1, "relevance_score": 0.99},
                    {"index": 0, "relevance_score": 0.12},
                ]
            },
        )
    )
    http_rr = HttpCrossEncoderReranker(
        url="http://127.0.0.1:9999/rerank",
        model="BAAI/bge-reranker-v2-m3",
        client=httpx.Client(transport=transport),
    )
    http_out = http_rr.rerank("Gauss law", hits, top_k=2)
    assert http_out[0].chunk_id == "c2"
    assert http_out[0].rrf_score == 0.99

    # Fallback on HTTP error preserves original order safely
    bad_transport = httpx.MockTransport(lambda req: httpx.Response(500))
    bad_rr = HttpCrossEncoderReranker(
        url="http://127.0.0.1:9999/rerank",
        model="BAAI/bge-reranker-v2-m3",
        client=httpx.Client(transport=bad_transport),
    )
    fallback_out = bad_rr.rerank("Gauss law", hits, top_k=2)
    assert [h.chunk_id for h in fallback_out] == ["c1", "c2"]

    # End-to-end RagService.search(..., rerank=True)
    svc = _make_service(tmp_path)
    try:
        _seed_artifact(svc.store, ["Working memory and cognitive load theory basics."])
        res = svc.search("working memory", fts_only=True, top_k=3, rerank=True)
        assert res["reranked"] is True
        assert res["count"] >= 1
    finally:
        svc.close()


def test_raptor_pdf_window_grouping_covers_full_book() -> None:
    from rag_manager.db import GraphChunk
    from rag_manager.graph import _group_chunks_for_raptor

    chunks = [
        GraphChunk(
            chunk_id=f"chk_{i}",
            artifact_id="art_pdf",
            xref_id="xref_pdf",
            title="Big Textbook",
            chapter=f"Page {i}",
            text_content=f"Content of page {i}",
            content_hash=f"h{i}",
        )
        for i in range(1, 61)
    ]
    sections = _group_chunks_for_raptor(chunks, max_sections_per_book=10)
    assert len(sections) <= 10
    labels = [label for (_, label), _ in sections]
    assert labels[0].startswith("Pages 1-")
    assert labels[-1].endswith("-60")
    total_chunks = sum(len(items) for _, items in sections)
    assert total_chunks == 60


def test_kg_pipeline_manager_and_rest_routes(tmp_path: Path) -> None:
    from rag_manager.kg_pipeline import KgPipelineManager

    svc = _make_service(tmp_path)
    try:
        _seed_artifact(svc.store, ["# Working Memory"])
        mgr = KgPipelineManager(svc)
        st = mgr.status(include_probes=False)
        assert st["ok"] is True
        assert st["state"] == "idle"
        assert st["coverage"]["books_total"] == 1

        ver = mgr.verify_sample("raptor", sample_size=3)
        assert ver["ok"] is True
        assert ver["stage"] == "raptor"

        app_instance = create_app(svc, api_token="test-token", expected_port=27130)
        headers = {"Authorization": "Bearer test-token"}
        with TestClient(app_instance, base_url="http://127.0.0.1:27130") as client:
            r_st = client.get("/v1/kg/status?include_probes=false", headers=headers)
            assert r_st.status_code == 200
            assert r_st.json()["state"] == "idle"

            r_ver = client.get("/v1/kg/verify?stage=raptor&sample_size=3", headers=headers)
            assert r_ver.status_code == 200
            assert r_ver.json()["ok"] is True

            r_unauth = client.get("/v1/kg/status")
            assert r_unauth.status_code == 401
    finally:
        svc.close()


def test_effort_level_harness_cli_and_copy_prompt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json as _json
    import subprocess as _sp

    import httpx

    from rag_manager.db import GraphChunk
    from rag_manager.graph import (
        OpenAICompatibleConceptClient,
        SubprocessHarnessConceptClient,
        build_harness_prompt,
    )

    seen_payloads: list[dict[str, object]] = []

    def _handler(req: httpx.Request) -> httpx.Response:
        seen_payloads.append(_json.loads(req.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "Concise study summary."}}]},
        )

    client = OpenAICompatibleConceptClient(
        base_url="http://127.0.0.1:8317/v1",
        model="groq/qwen3.8-27b",
        reasoning_effort="high",
        client=httpx.Client(transport=httpx.MockTransport(_handler)),
    )
    out = client.summarize("Ch 1", "Ohm's Law V=IR")
    assert out == "Concise study summary."
    assert seen_payloads[0].get("reasoning_effort") == "high"

    # Mocked headless Harness CLI runner
    def _fake_run(*args: object, **kwargs: object) -> _sp.CompletedProcess[str]:
        return _sp.CompletedProcess(
            args=["opencode", "run"],
            returncode=0,
            stdout='{"concepts":[{"name":"Ohm Law","type":"concept"}],"edges":[]}',
            stderr="",
        )

    monkeypatch.setattr(_sp, "run", _fake_run)
    h_client = SubprocessHarnessConceptClient(command_template="opencode run --model {model}")
    ext = h_client.extract(
        GraphChunk(
            chunk_id="c1",
            artifact_id="a1",
            xref_id="x1",
            title="EE 101",
            chapter="Ch 1",
            text_content="Ohm's law",
            content_hash="h1",
        ),
        max_concepts=5,
    )
    assert ext.concepts and ext.concepts[0].name == "Ohm Law"

    # Books, sections, and Copy Prompt REST endpoints
    svc = _make_service(tmp_path)
    try:
        art_id, _ = _seed_artifact(svc.store, ["# Chapter 1: Circuits\nOhm's Law V = IR."])
        p_res = build_harness_prompt(svc.store, stage="raptor", artifact_id=art_id)
        assert p_res["ok"] is True
        assert art_id in p_res["prompt"]

        app_instance = create_app(svc, api_token="test-token", expected_port=27130)
        headers = {"Authorization": "Bearer test-token"}
        with TestClient(app_instance, base_url="http://127.0.0.1:27130") as tc:
            r_books = tc.get("/v1/kg/books", headers=headers)
            assert r_books.status_code == 200
            assert r_books.json()["count"] == 1

            r_secs = tc.get(f"/v1/kg/sections?artifact_id={art_id}", headers=headers)
            assert r_secs.status_code == 200
            assert r_secs.json()["sections"]

            r_prompt = tc.post(
                "/v1/kg/prompt",
                headers=headers,
                json={"stage": "raptor", "artifact_id": art_id},
            )
            assert r_prompt.status_code == 200
            assert "Ohm's Law" in r_prompt.json()["prompt"]
    finally:
        svc.close()


def test_stage_dependency_tracker_and_prerequisite_gate(tmp_path: Path) -> None:
    from rag_manager.kg_pipeline import KgPipelineManager

    svc = _make_service(tmp_path)
    try:
        art_id, _ = _seed_artifact(svc.store, ["# Chapter 1: Ohm's Law\nV = I * R."])
        mgr = KgPipelineManager(svc)

        books = mgr.list_books()
        assert len(books) == 1
        assert books[0]["stages"]["s0_embedded"] is True
        assert books[0]["stages"]["s1_structural"] is False
        assert books[0]["stages"]["s2_reranker_ready"] is True
        assert books[0]["stages"]["s3_raptor"] is False
        assert books[0]["next_stage"] == "stage_1_structural"

        # Stage 4 must be blocked if Stage 3 RAPTOR has not been run yet
        blocked = mgr.start("summary_ontology", artifact_id=art_id)
        assert blocked["ok"] is False
        assert "requires Stage 3" in blocked["error"]

        # After Stage 1 structural runs, next_stage advances to stage_3_raptor & s5 is ready
        svc.extract_graph(passes=[STRUCTURAL_PASS], artifact_id=art_id)
        books2 = mgr.list_books()
        assert books2[0]["stages"]["s1_structural"] is True
        assert books2[0]["stages"]["s5_hipporag_ready"] is True
        assert books2[0]["next_stage"] == "stage_3_raptor"
    finally:
        svc.close()


def test_raptor_uniform_density_scales_with_book_size() -> None:
    from rag_manager.db import GraphChunk
    from rag_manager.graph import _group_chunks_for_raptor

    def _make_pdf(aid: str, pages: int, chars_per_page: int) -> list[GraphChunk]:
        return [
            GraphChunk(
                chunk_id=f"{aid}_{i}",
                artifact_id=aid,
                xref_id=f"xref_{aid}",
                title=aid,
                chapter=f"Page {i}",
                text_content="x" * chars_per_page,
                content_hash=f"h{i}",
            )
            for i in range(1, pages + 1)
        ]

    small = _group_chunks_for_raptor(_make_pdf("small", 20, 2000))  # 40k chars -> ~2 sections
    large = _group_chunks_for_raptor(_make_pdf("large", 200, 2000))  # 400k chars -> ~17 sections
    assert 1 <= len(small) <= 4
    assert 12 <= len(large) <= 22
    assert len(large) > len(small) * 4
    assert large[-1][0][1].endswith("-200")


def test_epub_single_chapter_split_and_mojibake_guard(tmp_path: Path) -> None:
    from rag_manager.db import GraphChunk
    from rag_manager.graph import (
        SummarizerConfig,
        _group_chunks_for_raptor,
        is_mojibake_text,
        summarize_raptor,
    )
    from rag_manager.kg_pipeline import KgPipelineManager

    # Oversized single-chapter EPUB must split into uniform Part 1..Part N sections
    epub_chunks = [
        GraphChunk(
            chunk_id=f"ec_{i}",
            artifact_id="art_epub",
            xref_id="xref_epub",
            title="Teach Yourself EE",
            chapter="Teach Yourself EE",
            text_content="A" * 5000,
            content_hash=f"eh{i}",
        )
        for i in range(12)
    ]
    sections = _group_chunks_for_raptor(epub_chunks, target_chars_per_section=24_000)
    assert len(sections) == 3
    assert [label for (_, label), _ in sections] == [
        "Teach Yourself EE (Part 1)",
        "Teach Yourself EE (Part 2)",
        "Teach Yourself EE (Part 3)",
    ]
    assert SummarizerConfig().max_chars_per_section == 24_000

    # Mojibake detection skips garbled PDFs cleanly
    garbled = "¤¥ª½¨Æ·½·¨ß ‹ª³ß\xad¨·º·ªº –Œ—fi‘¤” ÔÛË ×º ±²ª ±º ¨¸ª ¥·¹¸¨ æ´¥æ " * 10
    clean = "Ohm's law states that current through a conductor is proportional to voltage. " * 10
    assert is_mojibake_text(garbled) is True
    assert is_mojibake_text(clean) is False

    svc = _make_service(tmp_path)
    try:
        svc.store.upsert_artifact(
            ArtifactPayload(
                xref_id="xref_moji",
                source_app="books",
                source_uri="file:///moji.pdf",
                title="Broken Font PDF",
                author="Unknown",
                file_path=tmp_path / "moji.pdf",
                content_hash="hm1",
                chunks=[
                    ChunkInput(
                        chunk_index=0,
                        modality="text",
                        text_content=garbled,
                        page_number=1,
                        chapter="Page 1",
                    )
                ],
            ),
            embeddings=[[0.1, 0.2, 0.3, 0.4]],
            embedding_model="embeddinggemma-2:440m",
        )
        mgr = KgPipelineManager(svc)
        books = mgr.list_books()
        assert books[0]["text_quality"] == "mojibake"
        assert books[0]["next_stage"] == "needs_reextract_mojibake"

        class _NoCallLLM:
            model = "test"
            reasoning_effort = "none"

            def extract(self, chunk: object, *, max_concepts: int) -> object:
                raise AssertionError("Should not be called")

            def summarize(self, title: str, text: str) -> str:
                raise AssertionError("Should not summarize mojibake text")

            def close(self) -> None:
                return None

        res = summarize_raptor(svc.store, _NoCallLLM())  # type: ignore[arg-type]
        assert res["summaries_written"] == 0
        assert res["errors"] and res["errors"][0]["error"] == "skipped_mojibake_text"
    finally:
        svc.close()


def test_upsert_and_delete_preserve_summary_ontology_concepts(tmp_path: Path) -> None:
    """Re-ingesting or deleting one artifact must never wipe Stage 4 concepts of other books."""
    from rag_manager.db import ConceptEdgeRecord, ConceptRecord, ExtractionStateRecord
    from rag_manager.graph import concept_id

    store = IndexStore(tmp_path / "prune.sqlite3")
    book_a, _ = _seed_artifact(store, ["Power systems protection and harmonics."])
    store.upsert_summary_nodes(
        [
            SummaryNodeRecord(
                summary_id="sum_a0",
                artifact_id=book_a,
                level=0,
                parent_id=None,
                title="Section 0",
                summary_text="Harmonics affect power quality and require protection.",
                embedding_blob=None,
            )
        ]
    )
    c1 = ConceptRecord(concept_id("Harmonics"), "Harmonics", "concept", "Integral multiples.")
    c2 = ConceptRecord(concept_id("Power Quality"), "Power Quality", "theme", "Clean supply.")
    e1 = ConceptEdgeRecord(c1.concept_id, c2.concept_id, "APPLIES_TO", 0.85, "sum_a0")
    store.apply_graph_extraction([c1, c2], [e1], [], [])
    store.record_summary_extraction_state(
        [ExtractionStateRecord("sum_a0", "sha", "summary_ontology", model_name="m", effort="high")]
    )

    # Upserting and deleting a separate doc must leave Book A's summary-only concepts & edges intact
    doc_payload = ArtifactPayload(
        xref_id="doc_other",
        source_app="obsidian",
        source_uri="file:///tmp/other.md",
        title="Other Note",
        author="obsidian",
        file_path=tmp_path / "other.md",
        content_hash="h1",
        chunks=[ChunkInput(chunk_index=0, modality="text", text_content="Unrelated doc.")],
    )
    store.upsert_artifact(doc_payload, [[0.1, 0.2, 0.3, 0.4]], "embeddinggemma-2:440m")
    store.upsert_artifact(
        ArtifactPayload(
            xref_id=doc_payload.xref_id,
            source_app=doc_payload.source_app,
            source_uri=doc_payload.source_uri,
            title=doc_payload.title,
            author=doc_payload.author,
            file_path=doc_payload.file_path,
            content_hash="h2",
            chunks=[ChunkInput(chunk_index=0, modality="text", text_content="Updated doc.")],
        ),
        [[0.2, 0.3, 0.4, 0.5]],
        "embeddinggemma-2:440m",
    )
    assert store.delete_artifact_by_source(doc_payload.source_uri) is True

    with store.connect(read_only=True) as conn:
        assert conn.execute("SELECT COUNT(*) FROM concepts").fetchone()[0] == 2
        assert conn.execute("SELECT COUNT(*) FROM concept_edges").fetchone()[0] == 1

    # Deleting Book A itself must clean up Book A's edges and summary-only concepts
    assert store.delete_artifact_by_source("file:///tmp/test-book.pdf") is True
    with store.connect(read_only=True) as conn:
        assert conn.execute("SELECT COUNT(*) FROM concept_edges").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM concepts").fetchone()[0] == 0
