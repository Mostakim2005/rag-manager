"""Read-only Pentagram format parsers (.canvas, .drawio, .gaussboard, .srt/.vtt) and xref edges."""

from __future__ import annotations

import hashlib
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any
from urllib.parse import quote

from bs4 import BeautifulSoup

from rag_manager.connectors.books import chunk_text, compute_file_sha256
from rag_manager.xref import ArtifactPayload, ChunkInput, SourceApp, slugify

_SRT_TIME_RE = re.compile(
    r"^\s*(\d{1,2}:\d{2}:\d{2}[.,]\d{1,3}|\d{2}:\d{2}[.,]\d{1,3})\s*-->\s*"
    r"(\d{1,2}:\d{2}:\d{2}[.,]\d{1,3}|\d{2}:\d{2}[.,]\d{1,3})"
)


def _strip_html(raw: str) -> str:
    if "<" not in raw:
        return " ".join(raw.split())
    soup = BeautifulSoup(raw, "html.parser")
    return " ".join(soup.get_text(separator=" ").split())


def _path_hash(resolved: Path) -> str:
    return hashlib.sha256(str(resolved).lower().encode("utf-8")).hexdigest()[:8]


def extract_frontmatter_edges(fm: dict[str, Any]) -> list[tuple[str, str]]:
    """Extract (target_xref_id, relation) tuples from Contract Section 4.2 frontmatter."""
    edges: list[tuple[str, str]] = []

    def _add(target: str, rel: str) -> None:
        cleaned = target.strip()
        if cleaned and (cleaned, rel) not in edges:
            edges.append((cleaned, rel))

    book_xref = fm.get("book_xref_id")
    if isinstance(book_xref, str):
        _add(book_xref, "references_book")

    board_id = fm.get("board_id")
    if isinstance(board_id, str) and board_id.strip():
        bid = board_id.strip()
        target = bid if bid.startswith("xref_") else f"xref_gaussboard_{slugify(bid, max_len=40)}"
        _add(target, "links_board")

    diagram_path = fm.get("diagram_path")
    if isinstance(diagram_path, str) and diagram_path.strip():
        _add(f"xref_diagram_{slugify(Path(diagram_path).stem, max_len=40)}", "links_diagram")

    anki_ids = fm.get("anki_note_ids")
    if isinstance(anki_ids, list):
        for item in anki_ids:
            if isinstance(item, (int, str)) and str(item).strip():
                _add(f"xref_anki_{str(item).strip()}", "links_anki_note")
    elif isinstance(anki_ids, (int, str)) and str(anki_ids).strip():
        _add(f"xref_anki_{str(anki_ids).strip()}", "links_anki_note")

    dt_session = fm.get("deeptutor_session_id")
    if isinstance(dt_session, str) and dt_session.strip():
        sid = dt_session.strip()
        target = sid if sid.startswith("xref_") else f"xref_deeptutor_{slugify(sid, max_len=40)}"
        _add(target, "links_deeptutor_session")

    extra_links = fm.get("xref_links")
    if isinstance(extra_links, list):
        for item in extra_links:
            if isinstance(item, str):
                _add(item, "links_xref")

    return edges


def extract_canvas_artifact(
    path: Path,
    *,
    vault_root: Path | None = None,
    vault_name: str = "Nihon",
    xref_override: str | None = None,
) -> ArtifactPayload:
    """Extract nodes and edge labels from an Obsidian .canvas JSON file."""
    resolved = path.resolve()
    data = json.loads(resolved.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Invalid Obsidian canvas JSON: {resolved}")

    title = resolved.stem
    digest = compute_file_sha256(resolved)
    xref_id = (
        xref_override.strip()
        if isinstance(xref_override, str) and xref_override.strip()
        else f"xref_canvas_{slugify(title, max_len=32)}_{_path_hash(resolved)}"
    )

    source_uri = resolved.as_uri()
    if vault_root is not None:
        try:
            rel = resolved.relative_to(vault_root.resolve()).as_posix()
            source_uri = f"obsidian://open?vault={quote(vault_name)}&file={quote(rel)}"
        except ValueError:
            pass

    lines: list[str] = [f"Canvas: {title}"]
    for node in data.get("nodes", []):
        if not isinstance(node, dict):
            continue
        ntype = str(node.get("type", "node"))
        text_val = node.get("text") or node.get("label") or node.get("file") or node.get("url")
        if isinstance(text_val, str) and text_val.strip():
            lines.append(f"[{ntype}] {text_val.strip()}")

    for edge in data.get("edges", []):
        if not isinstance(edge, dict):
            continue
        label = edge.get("label")
        if isinstance(label, str) and label.strip():
            lines.append(f"[edge] {label.strip()}")

    body = "\n".join(lines)
    chunks = [
        ChunkInput(chunk_index=idx, modality="text", text_content=piece, chapter=title)
        for idx, piece in enumerate(chunk_text(body))
    ]
    return ArtifactPayload(
        xref_id=xref_id,
        source_app="obsidian",
        source_uri=source_uri,
        title=title,
        author="obsidian",
        file_path=resolved,
        content_hash=digest,
        chunks=chunks,
        metadata={"format": "CANVAS", "node_count": len(data.get("nodes", []))},
    )


def extract_drawio_artifact(
    path: Path,
    *,
    xref_override: str | None = None,
) -> ArtifactPayload:
    """Extract diagram node and edge labels from a Mermaid Manager .drawio XML file."""
    resolved = path.resolve()
    raw_xml = resolved.read_text(encoding="utf-8")
    root = ET.fromstring(raw_xml)

    title = resolved.stem
    digest = compute_file_sha256(resolved)
    xref_id = (
        xref_override.strip()
        if isinstance(xref_override, str) and xref_override.strip()
        else f"xref_diagram_{slugify(title, max_len=36)}_{_path_hash(resolved)}"
    )
    source_uri = f"mermaid-manager://open?file={quote(str(resolved))}"

    labels: list[str] = []
    seen: set[str] = set()
    for elem in root.iter():
        tag = elem.tag.rsplit("}", 1)[-1].lower()
        if tag in ("mxcell", "object", "userobject", "diagram"):
            for attr in ("value", "label", "name"):
                val = elem.attrib.get(attr)
                if val:
                    cleaned = _strip_html(val)
                    if cleaned and cleaned not in seen:
                        seen.add(cleaned)
                        labels.append(cleaned)

    body = f"Diagram: {title}\n" + "\n".join(labels) if labels else f"Diagram: {title}"
    chunks = [
        ChunkInput(chunk_index=idx, modality="text", text_content=piece, chapter=title)
        for idx, piece in enumerate(chunk_text(body))
    ]
    return ArtifactPayload(
        xref_id=xref_id,
        source_app="mermaid-manager",
        source_uri=source_uri,
        title=title,
        author="mermaid-manager",
        file_path=resolved,
        content_hash=digest,
        chunks=chunks,
        metadata={"format": "DRAWIO", "label_count": len(labels)},
    )


def _collect_strings(obj: Any, keys: set[str], out: list[str]) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k.lower() in keys and isinstance(v, str) and v.strip():
                out.append(v.strip())
            elif k.lower() == "tags" and isinstance(v, list):
                tag_str = ", ".join(str(t).strip() for t in v if str(t).strip())
                if tag_str:
                    out.append(f"Tags: {tag_str}")
            else:
                _collect_strings(v, keys, out)
    elif isinstance(obj, list):
        for item in obj:
            _collect_strings(item, keys, out)


def extract_gaussboard_artifact(
    path: Path,
    *,
    xref_override: str | None = None,
) -> ArtifactPayload:
    """Extract text, OCR, tags, equations, and transcripts from a .gaussboard JSON file."""
    resolved = path.resolve()
    data = json.loads(resolved.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Invalid GaussBoard JSON: {resolved}")

    board_id = str(data.get("boardId") or data.get("board_id") or data.get("id") or resolved.stem)
    title = str(data.get("title") or data.get("name") or resolved.stem)
    digest = compute_file_sha256(resolved)

    xref_raw = xref_override or data.get("xref_id")
    if isinstance(xref_raw, str) and xref_raw.strip():
        xref_id = xref_raw.strip()
    else:
        xref_id = f"xref_gaussboard_{slugify(board_id, max_len=40)}"

    source_uri = f"gaussboard://open?board={quote(board_id)}"

    extracted: list[str] = []
    _collect_strings(
        data,
        {"text", "ocr", "ocrtext", "transcript", "latex", "equation", "notes", "caption", "label"},
        extracted,
    )
    deduped = list(dict.fromkeys(extracted))
    body = f"GaussBoard: {title}\n" + "\n".join(deduped) if deduped else f"GaussBoard: {title}"

    chunks = [
        ChunkInput(chunk_index=idx, modality="text", text_content=piece, chapter=title)
        for idx, piece in enumerate(chunk_text(body))
    ]
    return ArtifactPayload(
        xref_id=xref_id,
        source_app="gaussboard",
        source_uri=source_uri,
        title=title,
        author="gaussboard",
        file_path=resolved,
        content_hash=digest,
        chunks=chunks,
        metadata={
            "format": "GAUSSBOARD",
            "board_id": board_id,
            "extracted_items": len(deduped),
        },
    )


def extract_subtitle_artifact(
    path: Path,
    *,
    source_app: SourceApp = "gaussboard",
    xref_override: str | None = None,
) -> ArtifactPayload:
    """Extract timestamped cues from .srt or .vtt subtitle/lecture transcript files."""
    resolved = path.resolve()
    raw = resolved.read_text(encoding="utf-8-sig")
    title = resolved.stem
    digest = compute_file_sha256(resolved)
    xref_id = (
        xref_override.strip()
        if isinstance(xref_override, str) and xref_override.strip()
        else f"xref_transcript_{slugify(title, max_len=32)}_{_path_hash(resolved)}"
    )

    cues: list[str] = []
    lines = raw.splitlines()
    idx = 0
    while idx < len(lines):
        m = _SRT_TIME_RE.match(lines[idx])
        if m:
            start_ts = m.group(1).replace(",", ".")
            end_ts = m.group(2).replace(",", ".")
            idx += 1
            text_lines: list[str] = []
            while idx < len(lines) and lines[idx].strip():
                text_lines.append(_strip_html(lines[idx]))
                idx += 1
            cue_text = " ".join(t for t in text_lines if t).strip()
            if cue_text:
                cues.append(f"[{start_ts} -> {end_ts}] {cue_text}")
        else:
            idx += 1

    body = "\n".join(cues) if cues else raw.strip() or title
    chunks = [
        ChunkInput(chunk_index=i, modality="text", text_content=piece, chapter=title)
        for i, piece in enumerate(chunk_text(body))
    ]
    return ArtifactPayload(
        xref_id=xref_id,
        source_app=source_app,
        source_uri=resolved.as_uri(),
        title=title,
        author=source_app,
        file_path=resolved,
        content_hash=digest,
        chunks=chunks,
        metadata={"format": resolved.suffix.lstrip(".").upper(), "cue_count": len(cues)},
    )
