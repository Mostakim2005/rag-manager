"""Read-only connector for Obsidian Markdown notes, Mermaid diagrams, and text sidecars."""

from __future__ import annotations

import hashlib
from pathlib import Path
from urllib.parse import quote

from rag_manager.connectors.books import chunk_text, compute_file_sha256
from rag_manager.xref import (
    ArtifactPayload,
    ChunkInput,
    SourceApp,
    extract_xref_metadata,
    make_deeptutor_xref_id,
    normalize_deeptutor_uri,
    parse_deeptutor_uri,
    slugify,
)


def _strip_frontmatter(raw: str) -> str:
    if not raw.startswith("---"):
        return raw
    lines = raw.splitlines()
    for idx in range(1, len(lines)):
        if lines[idx].strip() == "---":
            return "\n".join(lines[idx + 1 :]).strip()
    return raw


def extract_text_artifact(
    path: Path,
    *,
    source_app: SourceApp = "obsidian",
    vault_root: Path | None = None,
    vault_name: str = "Nihon",
    xref_override: str | None = None,
) -> ArtifactPayload:
    """Extract normalized chunks and xref metadata from a Markdown/Mermaid/text file."""
    resolved = path.resolve()
    raw = resolved.read_text(encoding="utf-8")
    fm = extract_xref_metadata(raw)
    body = _strip_frontmatter(raw)

    title = str(fm.get("title") or resolved.stem)
    author = str(fm.get("author") or source_app)
    digest = compute_file_sha256(resolved)

    xref_raw = xref_override or fm.get("xref_id")
    source_uri = resolved.as_uri()
    if source_app == "obsidian" and vault_root is not None:
        try:
            rel = resolved.relative_to(vault_root.resolve()).as_posix()
            source_uri = f"obsidian://open?vault={quote(vault_name)}&file={quote(rel)}"
        except ValueError:
            pass
    elif isinstance(fm.get("source_uri"), str) and str(fm["source_uri"]).strip():
        raw_uri = str(fm["source_uri"]).strip()
        if parse_deeptutor_uri(raw_uri) is not None:
            source_uri = normalize_deeptutor_uri(raw_uri)
        else:
            source_uri = raw_uri
    elif source_app == "deeptutor":
        dt_uri = fm.get("deeptutor_uri")
        dt_sid = fm.get("deeptutor_session_id")
        if isinstance(dt_uri, str) and dt_uri.strip():
            source_uri = normalize_deeptutor_uri(dt_uri)
        elif isinstance(dt_sid, str) and dt_sid.strip():
            source_uri = normalize_deeptutor_uri(dt_sid, default_kind="session")

    if isinstance(xref_raw, str) and xref_raw.strip():
        xref_id = xref_raw.strip()
    elif source_app == "deeptutor" and parse_deeptutor_uri(source_uri) is not None:
        xref_id = make_deeptutor_xref_id(source_uri)
    else:
        path_hash = hashlib.sha256(str(resolved).lower().encode("utf-8")).hexdigest()[:8]
        xref_id = f"xref_{slugify(title, max_len=32)}_{path_hash}"

    chunks = [
        ChunkInput(
            chunk_index=idx,
            modality="text",
            text_content=piece,
            chapter=title,
        )
        for idx, piece in enumerate(chunk_text(body or title))
    ]
    return ArtifactPayload(
        xref_id=xref_id,
        source_app=source_app,
        source_uri=source_uri,
        title=title,
        author=author,
        file_path=resolved,
        content_hash=digest,
        chunks=chunks,
        metadata={
            "format": resolved.suffix.lstrip(".").upper() or "MD",
            "frontmatter": fm,
        },
    )
