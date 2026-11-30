"""Offline tests for Pentagram connectors, /retrieve alias, MCP tools, CLI, and Groq Whisper."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from rag_manager.cli import app as cli_app
from rag_manager.config import RagConfig
from rag_manager.connectors.anki import AnkiConnectClient
from rag_manager.connectors.pentagram import (
    extract_canvas_artifact,
    extract_drawio_artifact,
    extract_frontmatter_edges,
    extract_gaussboard_artifact,
    extract_subtitle_artifact,
)
from rag_manager.db import IndexStore
from rag_manager.embedder import OllamaMultimodalClient
from rag_manager.mcp_server import create_mcp_server
from rag_manager.server import create_app
from rag_manager.service import RagService
from rag_manager.transcribe import TranscriptionUnavailableError, transcribe_media_file


def _mock_embed_client() -> OllamaMultimodalClient:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "embeddinggemma-2:440m"}]})
        if request.url.path == "/api/embed":
            inp = json.loads(request.content.decode("utf-8")).get("input")
            count = len(inp) if isinstance(inp, list) else 1
            return httpx.Response(200, json={"embeddings": [[0.6, 0.8]] * count})
        return httpx.Response(404)

    return OllamaMultimodalClient(
        num_thread=6,
        delay_ms=0,
        image_delay_ms=0,
        client=httpx.Client(
            base_url="http://127.0.0.1:11434",
            transport=httpx.MockTransport(handler),
        ),
    )


def _make_service(tmp_path: Path) -> RagService:
    vault = tmp_path / "Nihon"
    vault.mkdir(parents=True, exist_ok=True)
    cfg = RagConfig(
        project_root=tmp_path,
        db_path=tmp_path / "rag.sqlite3",
        cache_dir=tmp_path / "cache",
        books_root=tmp_path / "Books",
        obsidian_vault_path=vault,
    )
    return RagService(cfg, store=IndexStore(cfg.db_path), embedder=_mock_embed_client())


def test_pentagram_parsers_canvas_drawio_gaussboard_subtitles(tmp_path: Path) -> None:
    vault = tmp_path / "Nihon"
    vault.mkdir()

    canvas_file = vault / "Whiteboards" / "Circuits Map.canvas"
    canvas_file.parent.mkdir(parents=True)
    canvas_file.write_text(
        json.dumps(
            {
                "nodes": [
                    {"id": "n1", "type": "text", "text": "Kirchhoff Voltage Law loop sum"},
                    {"id": "n2", "type": "file", "file": "Studies/Circuits.md"},
                ],
                "edges": [{"id": "e1", "fromNode": "n1", "toNode": "n2", "label": "derives"}],
            }
        ),
        encoding="utf-8",
    )
    canvas = extract_canvas_artifact(canvas_file, vault_root=vault)
    assert canvas.source_app == "obsidian"
    assert canvas.source_uri.startswith("obsidian://open?vault=Nihon&file=")
    assert "Kirchhoff Voltage Law" in canvas.chunks[0].text_content

    drawio_file = tmp_path / "RLC Filter.drawio"
    drawio_file.write_text(
        '<mxfile><diagram name="Page-1"><mxGraphModel><root>'
        '<mxCell id="2" value="&lt;b&gt;Low-Pass RC Filter&lt;/b&gt;"/>'
        '<mxCell id="3" value="Cutoff Frequency f_c"/>'
        "</root></mxGraphModel></diagram></mxfile>",
        encoding="utf-8",
    )
    drawio = extract_drawio_artifact(drawio_file)
    assert drawio.source_app == "mermaid-manager"
    assert drawio.source_uri.startswith("mermaid-manager://open?file=")
    assert "Low-Pass RC Filter" in drawio.chunks[0].text_content

    gb_file = tmp_path / "Lecture1.gaussboard"
    gb_file.write_text(
        json.dumps(
            {
                "boardId": "board-em-01",
                "title": "Gauss Law Derivation",
                "tags": ["physics", "electromagnetism"],
                "objects": [
                    {"type": "text", "text": "Electric flux equals enclosed charge over epsilon0"},
                    {"type": "ink", "ocrText": "div E = rho / eps0"},
                ],
            }
        ),
        encoding="utf-8",
    )
    gb = extract_gaussboard_artifact(gb_file)
    assert gb.source_app == "gaussboard"
    assert gb.source_uri == "gaussboard://open?board=board-em-01"
    assert gb.xref_id == "xref_gaussboard_board-em-01"
    assert "Electric flux equals enclosed charge" in gb.chunks[0].text_content

    srt_file = tmp_path / "lecture.srt"
    srt_file.write_text(
        "1\n00:00:01,000 --> 00:00:04,500\nFaraday law of electromagnetic induction.\n\n"
        "2\n00:00:05,000 --> 00:00:08,000\nInduced EMF opposes flux change.\n",
        encoding="utf-8",
    )
    srt = extract_subtitle_artifact(srt_file)
    assert "[00:00:01.000 -> 00:00:04.500]" in srt.chunks[0].text_content
    assert "Faraday law" in srt.chunks[0].text_content


def test_frontmatter_edges_and_vault_sync(tmp_path: Path) -> None:
    svc = _make_service(tmp_path)
    try:
        assert svc.config.obsidian_vault_path is not None
        note = svc.config.obsidian_vault_path / "Studies" / "EM Hub.md"
        note.parent.mkdir(parents=True, exist_ok=True)
        note.write_text(
            "---\n"
            'title: "Electromagnetism Hub"\n'
            'xref_id: "xref_em_hub"\n'
            'book_xref_id: "xref_book_elec"\n'
            'board_id: "board-em-01"\n'
            'diagram_path: "Diagrams/maxwell.drawio"\n'
            "anki_note_ids: [1732345678901, 1732345678902]\n"
            'deeptutor_session_id: "sess_em_42"\n'
            "---\n\n"
            "Maxwell equations unify electricity and magnetism.\n",
            encoding="utf-8",
        )
        edges = extract_frontmatter_edges(
            {
                "book_xref_id": "xref_book_elec",
                "board_id": "board-em-01",
                "diagram_path": "Diagrams/maxwell.drawio",
                "anki_note_ids": [1732345678901],
                "deeptutor_session_id": "sess_em_42",
            }
        )
        rels = {r for _, r in edges}
        assert {
            "references_book",
            "links_board",
            "links_diagram",
            "links_anki_note",
            "links_deeptutor_session",
        }.issubset(rels)

        dry = svc.sync_vault(dry_run=True)
        assert dry["ok"] is True and dry["scanned"] == 1 and dry["indexed"] == 0

        synced = svc.sync_vault(fts_only=True)
        assert synced["ok"] is True and synced["indexed"] == 1 and synced["errors"] == 0

        resolved = svc.resolve_xref("xref_em_hub")
        assert len(resolved["edges"]) >= 6

        synced_again = svc.sync_vault(fts_only=True)
        assert synced_again["skipped"] == 1 and synced_again["indexed"] == 0
    finally:
        svc.close()


def test_http_retrieve_alias_and_mcp_tools(tmp_path: Path) -> None:
    svc = _make_service(tmp_path)
    try:
        assert svc.config.obsidian_vault_path is not None
        note = svc.config.obsidian_vault_path / "Ohm.md"
        note.write_text("# Ohm Law\nVoltage equals current times resistance.", encoding="utf-8")

        app = create_app(svc, api_token="secret-tok", expected_port=None)
        headers = {"Authorization": "Bearer secret-tok", "Host": "127.0.0.1:27130"}
        with TestClient(app) as client:
            ev = client.post(
                "/v1/ingest/event",
                json={"source_app": "obsidian", "file_path": str(note)},
                headers=headers,
            )
            assert ev.status_code == 200 and ev.json()["status"] == "indexed"

            ret = client.post(
                "/retrieve",
                json={"query": "Voltage current resistance", "top_k": 3},
                headers=headers,
            )
            assert ret.status_code == 200
            assert ret.json()["ok"] is True and ret.json()["count"] >= 1

            # Verify MCP server exposes all Pentagram tools
            mcp = create_mcp_server(svc)
            tool_names = set(mcp._tool_manager._tools.keys())
            assert {
                "rag_health",
                "rag_stats",
                "rag_search",
                "rag_ingest_book",
                "rag_resolve_xref",
                "rag_ingest_event",
                "rag_export_note",
                "rag_sync_vault",
                "rag_ingest_anki",
            }.issubset(tool_names)
    finally:
        svc.close()


def test_groq_whisper_transcription_mocked_and_missing_key(tmp_path: Path) -> None:
    audio = tmp_path / "lecture.mp3"
    audio.write_bytes(b"ID3-mock-audio-bytes")

    with pytest.raises(TranscriptionUnavailableError, match="GROQ_API_KEY"):
        transcribe_media_file(audio, api_key="")

    def groq_handler(request: httpx.Request) -> httpx.Response:
        assert request.headers.get("authorization") == "Bearer test-groq-key"
        return httpx.Response(
            200,
            json={
                "text": "Kirchhoff current law at a node.",
                "segments": [
                    {"start": 0.0, "end": 4.2, "text": "Kirchhoff current law at a node."},
                    {"start": 4.2, "end": 9.8, "text": "Sum of currents equals zero."},
                ],
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(groq_handler))
    payload = transcribe_media_file(audio, api_key="test-groq-key", client=client)
    assert payload.metadata["whisper_model"] == "whisper-large-v3"
    assert "[00:00 -> 00:04] Kirchhoff current law at a node." in payload.chunks[0].text_content

    svc = _make_service(tmp_path)
    try:
        res = svc.ingest_media(audio, api_key="test-groq-key", fts_only=True, http_client=client)
        assert res["ok"] is True and res["status"] == "indexed"
    finally:
        svc.close()


def test_cli_ingest_event_and_anki_dry_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    runner = CliRunner()
    db_file = tmp_path / "cli.sqlite3"
    note = tmp_path / "diagram.mmd"
    note.write_text("flowchart LR\n  A[Voltage] --> B[Current]\n", encoding="utf-8")

    res = runner.invoke(
        cli_app,
        [
            "ingest-event",
            str(note),
            "--source-app",
            "mermaid-manager",
            "--fts-only",
            "--json",
            "--db",
            str(db_file),
        ],
    )
    assert res.exit_code == 0, res.output
    data = json.loads(res.stdout)
    assert data["ok"] is True and data["status"] == "indexed"

    # Anki dry-run with mocked client
    monkeypatch.setattr(AnkiConnectClient, "find_notes", lambda self, q="deck:*": [101, 102])
    res_anki = runner.invoke(
        cli_app,
        ["ingest-anki", "--dry-run", "--json", "--db", str(db_file)],
    )
    assert res_anki.exit_code == 0, res_anki.output
    anki_data = json.loads(res_anki.stdout)
    assert anki_data["status"] == "dry_run" and anki_data["total_notes"] == 2
