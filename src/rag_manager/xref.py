"""Canonical cross-reference metadata (xref_id) and payload models."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import yaml

SourceApp = Literal["books", "obsidian", "gaussboard", "mermaid-manager", "deeptutor", "anki"]
ChunkModality = Literal["text", "page_image"]


def slugify(value: str, max_len: int = 48) -> str:
    """Convert an arbitrary title or filename into a deterministic ASCII slug."""
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "-", value).strip("-").lower()
    return (cleaned[:max_len].strip("-")) or "item"


def make_book_xref_id(path: Path, title: str | None = None) -> str:
    """Create a stable xref_id for a book file based on slug + short path hash."""
    base = slugify(title or path.stem, max_len=36)
    digest = hashlib.sha256(str(path).lower().encode("utf-8")).hexdigest()[:8]
    return f"xref_book_{base}_{digest}"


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
