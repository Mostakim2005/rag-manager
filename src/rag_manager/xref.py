"""Canonical cross-reference metadata (xref_id) and payload models."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal
from urllib.parse import parse_qs, quote, unquote, urlsplit

import yaml

SourceApp = Literal["books", "obsidian", "gaussboard", "mermaid-manager", "deeptutor", "anki"]
ChunkModality = Literal["text", "page_image"]
DeepTutorKind = Literal["session", "note", "quiz"]
DEEPTUTOR_KINDS: tuple[DeepTutorKind, ...] = ("session", "note", "quiz")


def slugify(value: str, max_len: int = 48) -> str:
    """Convert an arbitrary title or filename into a deterministic ASCII slug."""
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "-", value).strip("-").lower()
    return (cleaned[:max_len].strip("-")) or "item"


def make_book_xref_id(path: Path, title: str | None = None) -> str:
    """Create a stable xref_id for a book file based on slug + short path hash."""
    base = slugify(title or path.stem, max_len=36)
    digest = hashlib.sha256(str(path).lower().encode("utf-8")).hexdigest()[:8]
    return f"xref_book_{base}_{digest}"


def parse_deeptutor_uri(uri: str) -> tuple[DeepTutorKind, str] | None:
    """Parse ``deeptutor://(session|note|quiz)/<id>`` without touching DeepTutor files."""
    raw = uri.strip()
    if not raw or "://" not in raw:
        return None
    parts = urlsplit(raw)
    if parts.scheme.lower() != "deeptutor":
        return None
    host_kind = parts.netloc.strip().lower()
    path_id = unquote(parts.path.strip("/"))
    query = parse_qs(parts.query)

    if host_kind in DEEPTUTOR_KINDS:
        kind: DeepTutorKind = host_kind
        item_id = path_id or str((query.get("id") or query.get(kind) or [""])[0]).strip()
        return (kind, item_id) if item_id else None

    if host_kind in ("open", ""):
        for cand_kind in DEEPTUTOR_KINDS:
            vals = query.get(cand_kind)
            if vals and vals[0].strip():
                return cand_kind, vals[0].strip()
        if "/" in path_id:
            head, rest = path_id.split("/", 1)
            head_low = head.strip().lower()
            if head_low in DEEPTUTOR_KINDS and rest.strip():
                return head_low, rest.strip()
    return None


def normalize_deeptutor_uri(
    value: str,
    *,
    default_kind: DeepTutorKind = "session",
) -> str:
    """Normalize a DeepTutor URI or bare ID into ``deeptutor://<kind>/<id>``."""
    raw = value.strip()
    if not raw:
        raise ValueError("DeepTutor reference cannot be empty")
    if "://" in raw:
        parsed = parse_deeptutor_uri(raw)
        if parsed is None:
            raise ValueError(
                f"Unsupported DeepTutor URI '{value}' (expected deeptutor://session|note|quiz/<id>)"
            )
        kind, item_id = parsed
    else:
        kind = default_kind
        item_id = raw
    return f"deeptutor://{kind}/{quote(item_id, safe='-_.:/')}"


def make_deeptutor_xref_id(
    uri_or_id: str,
    *,
    kind: DeepTutorKind = "session",
) -> str:
    """Resolve a deterministic ``xref_deeptutor_*`` ID from a DeepTutor URI or ID."""
    raw = uri_or_id.strip()
    if not raw:
        raise ValueError("DeepTutor reference cannot be empty")
    if raw.startswith("xref_"):
        return raw
    parsed = parse_deeptutor_uri(raw)
    if parsed is not None:
        resolved_kind, item_id = parsed
    else:
        resolved_kind, item_id = kind, raw
    slug = slugify(item_id, max_len=40)
    if resolved_kind == "session":
        return f"xref_deeptutor_{slug}"
    return f"xref_deeptutor_{resolved_kind}_{slug}"


def resolve_deeptutor_reference(
    value: str,
    *,
    default_kind: DeepTutorKind = "session",
) -> dict[str, str]:
    """Return normalized kind, id, canonical ``deeptutor://`` URI, and ``xref_id``."""
    uri = normalize_deeptutor_uri(value, default_kind=default_kind)
    parsed = parse_deeptutor_uri(uri)
    assert parsed is not None
    kind, item_id = parsed
    return {
        "kind": kind,
        "id": item_id,
        "uri": uri,
        "xref_id": make_deeptutor_xref_id(uri, kind=kind),
    }


def extract_xref_metadata(markdown_text: str) -> dict[str, object]:
    """Parse YAML frontmatter from a Markdown file if present, returning {} otherwise."""
    if not markdown_text.startswith("---"):
        return {}
    lines = markdown_text.splitlines()
    for idx in range(1, len(lines)):
        if lines[idx].strip() == "---":
            raw_yaml = "\n".join(lines[1:idx])
            parsed = yaml.safe_load(raw_yaml)
            return dict(parsed) if isinstance(parsed, dict) else {}
    return {}


@dataclass(slots=True)
class ChunkInput:
    """Normalized chunk extracted from a book or Pentagram artifact."""

    chunk_index: int
    modality: ChunkModality
    text_content: str
    page_number: int | None = None
    chapter: str | None = None
    image_path: Path | None = None
    embed_prompt: str | None = None


@dataclass(slots=True)
class ArtifactPayload:
    """Canonical artifact descriptor and its extracted chunks."""

    xref_id: str
    source_app: SourceApp
    source_uri: str
    title: str
    author: str
    file_path: Path
    content_hash: str
    chunks: list[ChunkInput] = field(default_factory=list)
    metadata: dict[str, object] = field(default_factory=dict)
