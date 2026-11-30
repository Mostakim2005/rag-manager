"""Unit tests for RAG Manager AnkiConnect connector (`connectors/anki.py`)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from rag_manager.config import RagConfig
from rag_manager.connectors.anki import (
    AnkiConnectClient,
    AnkiUnavailableError,
    extract_anki_note_artifact,
    strip_anki_html,
)
from rag_manager.db import IndexStore
from rag_manager.service import RagService


class _FakeAnkiClient(AnkiConnectClient):
    def __init__(self, notes: list[dict[str, Any]]) -> None:
        super().__init__(base_url="http://127.0.0.1:8765")
        self._notes = notes

    def find_notes(self, query: str = "deck:*") -> list[int]:
        return [int(n["noteId"]) for n in self._notes]

    def notes_info(self, note_ids: list[int]) -> list[dict[str, Any]]:
        wanted = set(note_ids)
        return [n for n in self._notes if int(n["noteId"]) in wanted]


def test_extract_anki_note_artifact_and_html_strip() -> None:
    assert strip_anki_html("<b>KVL</b> &amp; <i>KCL</i>") == "KVL & KCL"
    note = {
        "noteId": 1732345678901,
        "modelName": "PracticeEngine-2Stage",
        "tags": ["ee", "practice-engine"],
        "fields": {
            "Front": {"value": "<div>State <b>Kirchhoff's Voltage Law</b>.</div>"},
            "Back": {"value": "Sum of voltages around any closed loop equals zero."},
            "PE_Meta": {
                "value": json.dumps(
                    {
                        "id": "c_kvl01",
                        "filePath": "Practice/Banks/Circuits.md",
                        "xrefId": "xref_circuits_hub",
                    }
                )
            },
        },
    }
    payload = extract_anki_note_artifact(note)
    assert payload.source_app == "anki"
    assert payload.source_uri == "anki://note/1732345678901"
    assert payload.xref_id == "xref_anki_1732345678901"
    assert payload.metadata["linked_xref_id"] == "xref_circuits_hub"
    assert "Kirchhoff's Voltage Law" in payload.chunks[0].text_content
    assert "c_kvl01" not in payload.chunks[0].text_content


def test_service_ingest_anki_indexes_and_links_xref(tmp_path: Path) -> None:
    cfg = RagConfig(
        project_root=tmp_path,
        db_path=tmp_path / "rag.sqlite3",
        cache_dir=tmp_path / "cache",
    )
    svc = RagService(config=cfg, store=IndexStore(cfg.db_path))
    fake_client = _FakeAnkiClient(
        [
            {
                "noteId": 90001,
                "modelName": "PracticeEngine-2Stage",
                "tags": ["physics"],
                "fields": {
                    "Front": {"value": "Define Gauss's Law"},
                    "Back": {"value": "Electric flux equals enclosed charge over epsilon_0."},
                    "PE_Meta": {"value": json.dumps({"id": "c_gauss", "xrefId": "xref_em_ch1"})},
                },
            }
        ]
    )

    first = svc.ingest_anki(fts_only=True, anki_client=fake_client)
    assert first["ok"] is True
    assert first["indexed"] == 1
    assert first["skipped"] == 0
    assert first["linked_edges"] == 1

    # Second run skips unchanged note
    second = svc.ingest_anki(fts_only=True, anki_client=fake_client)
    assert second["indexed"] == 0
    assert second["skipped"] == 1

    # Search finds the indexed Anki card via FTS5
    found = svc.search("Gauss", fts_only=True)
    assert found["count"] >= 1
    assert found["hits"][0]["source_uri"] == "anki://note/90001"

    # Xref graph links Anki card to parent note xref_id
    xref = svc.resolve_xref("xref_anki_90001")
    assert any(edge["to_xref_id"] == "xref_em_ch1" for edge in xref["edges"])

    # Unreachable AnkiConnect raises AnkiUnavailableError
    offline = AnkiConnectClient(base_url="http://127.0.0.1:1", timeout=0.2)
    with pytest.raises(AnkiUnavailableError):
        offline.find_notes()
