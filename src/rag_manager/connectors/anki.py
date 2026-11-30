"""Read-only AnkiConnect (:8765) connector for RAG Manager bi-directional card indexing."""

from __future__ import annotations

import hashlib
import html
import json
import re
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from rag_manager.connectors.books import chunk_text
from rag_manager.xref import ArtifactPayload, ChunkInput

HTML_TAG_RE = re.compile(r"<[^>]+>")
WHITESPACE_RE = re.compile(r"\s+")


class AnkiUnavailableError(RuntimeError):
    """Raised when Anki Desktop / AnkiConnect (:8765) is unreachable or returns an error."""


def strip_anki_html(raw: str) -> str:
    """Convert Anki HTML field content into clean searchable plain text."""
    if not raw:
        return ""
    text = HTML_TAG_RE.sub(" ", raw)
    text = html.unescape(text)
    return WHITESPACE_RE.sub(" ", text).strip()


def parse_pe_meta_field(raw: str) -> dict[str, Any]:
    """Parse Practice Engine `PE_Meta` JSON field if present on an Anki note."""
    cleaned = strip_anki_html(raw)
    if not cleaned:
        return {}
    try:
        parsed = json.loads(cleaned)
        return parsed if isinstance(parsed, dict) else {}
    except json.JSONDecodeError:
        return {}


class AnkiConnectClient:
    """Minimal loopback HTTP client for AnkiConnect (`2055492159`, `127.0.0.1:8765`)."""

    def __init__(self, base_url: str = "http://127.0.0.1:8765", timeout: float = 5.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def invoke(self, action: str, params: dict[str, Any] | None = None) -> Any:
        """Invoke an AnkiConnect v6 action and return its `result` payload."""
        payload = {"action": action, "version": 6, "params": params or {}}
        req = urllib.request.Request(
            self.base_url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
            msg = f"AnkiConnect unreachable at {self.base_url}: {exc}"
            raise AnkiUnavailableError(msg) from exc

        if not isinstance(data, dict):
            raise AnkiUnavailableError("Unexpected non-object response from AnkiConnect")
        if data.get("error"):
            raise AnkiUnavailableError(f"AnkiConnect error ({action}): {data['error']}")
        return data.get("result")

    def find_notes(self, query: str = "deck:*") -> list[int]:
        """Return matching Anki note IDs for an Anki browser search query."""
        result = self.invoke("findNotes", {"query": query})
        return [int(nid) for nid in result] if isinstance(result, list) else []

    def notes_info(self, note_ids: list[int]) -> list[dict[str, Any]]:
        """Fetch full note metadata and fields for a batch of note IDs."""
        if not note_ids:
            return []
        result = self.invoke("notesInfo", {"notes": note_ids})
        return [n for n in result if isinstance(n, dict)] if isinstance(result, list) else []


def extract_anki_note_artifact(note_info: dict[str, Any]) -> ArtifactPayload:
    """Normalize an AnkiConnect `notesInfo` item into a RAG Manager `ArtifactPayload`."""
    note_id = int(note_info["noteId"])
    model_name = str(note_info.get("modelName") or "Basic")
    tags = [str(t) for t in note_info.get("tags", []) if isinstance(t, str)]
    fields_raw = note_info.get("fields", {})
    fields_map: dict[str, str] = {}
    if isinstance(fields_raw, dict):
        for fname, fobj in fields_raw.items():
            val = fobj.get("value", "") if isinstance(fobj, dict) else str(fobj or "")
            fields_map[str(fname)] = str(val)

    pe_meta = parse_pe_meta_field(fields_map.get("PE_Meta", ""))
    searchable_parts: list[str] = []
    first_non_empty = ""
    for fname, raw_val in fields_map.items():
        if fname == "PE_Meta":
            continue
        plain = strip_anki_html(raw_val)
        if plain:
            if not first_non_empty:
                first_non_empty = plain
            searchable_parts.append(f"{fname}: {plain}")

    body = "\n".join(searchable_parts) or f"Anki Note {note_id}"
    if tags:
        body = f"{body}\nTags: {', '.join(tags)}"

    title = (first_non_empty[:96] or f"Anki Note {note_id}").strip()
    digest = hashlib.sha256(
        json.dumps({"noteId": note_id, "body": body, "tags": sorted(tags)}, sort_keys=True).encode(
            "utf-8"
        )
    ).hexdigest()

    xref_id = f"xref_anki_{note_id}"
    linked_xref = str(pe_meta.get("xrefId") or "").strip()

    chunks = [
        ChunkInput(
            chunk_index=idx,
            modality="text",
            text_content=piece,
            chapter=model_name,
        )
        for idx, piece in enumerate(chunk_text(body))
    ]

    return ArtifactPayload(
        xref_id=xref_id,
        source_app="anki",
        source_uri=f"anki://note/{note_id}",
        title=title,
        author="anki",
        file_path=Path(f"anki://note/{note_id}"),
        content_hash=digest,
        chunks=chunks,
        metadata={
            "format": "ANKI",
            "anki_note_id": note_id,
            "model_name": model_name,
            "tags": tags,
            "pe_meta": pe_meta,
            "linked_xref_id": linked_xref,
            "linked_file_path": str(pe_meta.get("filePath") or ""),
        },
    )
