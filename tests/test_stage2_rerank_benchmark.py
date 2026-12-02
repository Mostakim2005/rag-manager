"""Stage 2 enablement + offline/HTTP reranker benchmark verification."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from rag_manager.benchmark import DEFAULT_STUDY_QUERIES, run_reranker_benchmark
from rag_manager.config import RagConfig
from rag_manager.db import IndexStore
from rag_manager.embedder import OllamaMultimodalClient
from rag_manager.service import RagService
from rag_manager.xref import ArtifactPayload, ChunkInput

_DISTRACTOR = (
    "This chapter reviews the law of the land, the law of nature, law and order, "
    "legal law traditions, and the history of law."
)
_TARGET = (
    "Ohm's law relates voltage and current as V = IR. Kirchhoff's voltage law states "
    "that the sum of potential differences around any closed loop is zero. "
    + ("Additional background discussion follows here. " * 40)
)


def _make_service(tmp_path: Path, *, http_url: str = "") -> RagService:
    cfg = RagConfig(
        project_root=tmp_path,
        db_path=tmp_path / "benchmark.sqlite3",
        cache_dir=tmp_path / "cache",
        reranker_enabled=True,
        reranker_mode="http" if http_url else "local_lexical",
        reranker_url=http_url,
        reranker_model="BAAI/bge-reranker-v2-m3",
        reranker_top_n=40,
    )
    store = IndexStore(cfg.db_path)
    chunks = [
        ChunkInput(chunk_index=0, modality="text", text_content=_DISTRACTOR, chapter="Legal"),
        ChunkInput(chunk_index=1, modality="text", text_content=_TARGET, chapter="Circuits"),
    ]
    store.upsert_artifact(
        ArtifactPayload(
            xref_id="xref_book_benchmark",
            source_app="books",
            source_uri="file:///tmp/benchmark.pdf",
            title="Benchmark Handbook",
            author="Tester",
            file_path=Path("/tmp/benchmark.pdf"),
            content_hash="hash-stage2",
            chunks=chunks,
        ),
        embeddings=[[1.0, 0.0], [1.0, 0.0]],
        embedding_model="stub-model",
    )
    embedder = OllamaMultimodalClient(
        base_url="http://127.0.0.1:11434", delay_ms=0, image_delay_ms=0
    )
    return RagService(cfg, store=store, embedder=embedder)


def test_local_lexical_benchmark_shows_before_and_after(tmp_path: Path) -> None:
    svc = _make_service(tmp_path)
    try:
        report = run_reranker_benchmark(svc, ["Ohm's law and Kirchhoff's voltage law"], top_k=2)
        assert report["ok"] is True
        assert report["fts_only"] is True
        assert report["reranker"]["mode"] == "local_lexical"
        row = report["rows"][0]
        assert len(row["before"]) == 2 and len(row["after"]) == 2
        assert row["reranked"] is True
        assert row["candidate_pool"] == 40
        assert row["top1_changed"] is True
        assert row["after"][0]["chunk_id"] != row["before"][0]["chunk_id"]
        assert "ohm" in row["after"][0]["snippet"].lower()
    finally:
        svc.close()


def test_default_study_queries_cover_five_subjects() -> None:
    assert len(DEFAULT_STUDY_QUERIES) == 5
    joined = " ".join(DEFAULT_STUDY_QUERIES).lower()
    for term in ("ohm", "gauss", "meiosis", "cognitive", "opportunity"):
        assert term in joined


class _RerankHandler(BaseHTTPRequestHandler):
    calls: list[dict[str, Any]] = []

    def do_POST(self) -> None:  # noqa: N802 - http.server API
        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length).decode("utf-8"))
        type(self).calls.append(payload)
        query_terms = {t for t in payload["query"].lower().split() if len(t) > 2}
        scored = []
        for idx, doc in enumerate(payload["documents"]):
            doc_terms = set(doc.lower().split())
            score = len(query_terms & doc_terms) / max(1, len(query_terms))
            scored.append({"index": idx, "relevance_score": round(score, 6)})
        scored.sort(key=lambda item: item["relevance_score"], reverse=True)
        body = json.dumps({"results": scored[: payload.get("top_n", len(scored))]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_args: Any) -> None:
        return


def test_live_http_cross_encoder_reranking(tmp_path: Path) -> None:
    server = ThreadingHTTPServer(("127.0.0.1", 0), _RerankHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_address[1]}/rerank"
    _RerankHandler.calls.clear()
    svc = _make_service(tmp_path, http_url=url)
    try:
        report = run_reranker_benchmark(svc, ["Gauss law electric flux"], top_k=2)
        row = report["rows"][0]
        assert report["reranker"]["mode"] == "http"
        assert row["reranked"] is True
        assert len(_RerankHandler.calls) >= 1
        assert _RerankHandler.calls[0]["model"] == "BAAI/bge-reranker-v2-m3"
        assert len(row["after"]) == 2
        # HTTP scores are surfaced in the rrf_score field for transparency.
        assert all(isinstance(hit["score"], (int, float)) for hit in row["after"])
    finally:
        svc.close()
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_http_failure_falls_back_to_baseline(tmp_path: Path) -> None:
    # No server is listening on this port: the reranker must preserve RRF order.
    svc = _make_service(tmp_path, http_url="http://127.0.0.1:9/rerank")
    try:
        report = run_reranker_benchmark(svc, ["Ohm's law"], top_k=2)
        row = report["rows"][0]
        assert row["reranked"] is True
        assert [h["chunk_id"] for h in row["after"]] == [h["chunk_id"] for h in row["before"]]
    finally:
        svc.close()
