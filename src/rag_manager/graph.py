"""Resumable LightRAG-style concept extraction over already-embedded SQLite chunks.

Two independent passes write into the same single-writer store:

* ``structural`` (zero-LLM, always available): headings, TOC lines, ``[[wikilinks]]``,
  and Anki question fronts found in chunks that are already in SQLite.
* ``llm`` (opt-in): entity/relation extraction through an OpenAI-compatible endpoint
  (CLIProxyAPI :8317 by default) or the native Gemini API. No local Ollama LLM is used.

Both passes are cached by ``(chunk_id, content_hash, pass_name)`` so an interrupted run
can resume without re-reading source files or re-spending LLM tokens.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol

import httpx
import networkx as nx
import numpy as np

from rag_manager.config import RagConfig
from rag_manager.db import (
    ConceptEdgeRecord,
    ConceptMentionRecord,
    ConceptRecord,
    ExtractionStateRecord,
    GraphChunk,
    IndexStore,
    SummaryNodeRecord,
)

STRUCTURAL_PASS = "structural"
LLM_PASS = "llm"
SUMMARY_ONTOLOGY_PASS = "summary_ontology"
VALID_PASSES: tuple[str, ...] = (STRUCTURAL_PASS, LLM_PASS, SUMMARY_ONTOLOGY_PASS)

# Learning-Ontology edge vocabulary used by the LLM extraction pass.
LEARNING_RELATIONS: tuple[str, ...] = (
    "PREREQUISITE_OF",
    "DERIVED_FROM",
    "ANALOGY_OF",
    "CONTRASTS_WITH",
    "SPECIAL_CASE_OF",
    "APPLIES_TO",
)

_HEADING_RE = re.compile(r"^\s{0,3}(#{1,6})\s+(.+?)\s*#*$")
_TOC_DOTTED_RE = re.compile(
    r"^\s*(?:\d+(?:\.\d+)*\.?\s+|chapter\s+\d+[:.\-]\s+)"
    r"([^\n]{2,96}?)\s*\.{2,}\s*\d+\s*$",
    re.IGNORECASE,
)
_CHAPTER_RE = re.compile(r"^\s*(?:chapter|section|part)\s+[\wIVXLCDM]+\s*[:.\-]\s*(.+?)\s*$", re.I)
_WIKILINK_RE = re.compile(r"\[\[([^\]\|#]+)(?:#[^\]\|]+)?(?:\|[^\]]+)?\]\]")
_ANKI_FRONT_RE = re.compile(r"^\s*(?:q|front|question)\s*[:>\-]\s*(.+?)\s*$", re.IGNORECASE)
_MARKDOWN_NOISE_RE = re.compile(r"[*_`]+")


class ConceptLLMError(RuntimeError):
    """Raised when the configured cloud LLM endpoint fails or returns invalid JSON."""


@dataclass(frozen=True, slots=True)
class ExtractedConcept:
    """A concept candidate emitted by one extraction pass."""

    name: str
    type: str
    summary: str = ""


@dataclass(frozen=True, slots=True)
class ExtractedRelation:
    """A directed relation between two concept names."""

    source: str
    target: str
    relation: str
    weight: float = 1.0


@dataclass(slots=True)
class Extraction:
    """Concepts and relations extracted from a single chunk."""

    concepts: list[ExtractedConcept] = field(default_factory=list)
    edges: list[ExtractedRelation] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class ExtractorConfig:
    """Bounded resource settings for extraction batches and LLM prompts."""

    batch_size: int = 32
    max_chars_per_chunk: int = 4000
    max_llm_concepts: int = 12


class ConceptLLMClient(Protocol):
    """Minimal interface implemented by OpenAI-compatible and Gemini clients."""

    def extract(self, chunk: GraphChunk, *, max_concepts: int) -> Extraction: ...

    def summarize(self, title: str, text: str) -> str: ...

    def close(self) -> None: ...


def concept_id(name: str) -> str:
    """Return a stable concept id so repeated mentions merge across chunks/books."""
    digest = hashlib.sha256(name.strip().lower().encode("utf-8")).hexdigest()[:16]
    return f"con_{digest}"


def _clean_name(raw: str) -> str:
    """Normalize a candidate concept name from Markdown/TOC/Anki text."""
    cleaned = _MARKDOWN_NOISE_RE.sub("", raw).strip()
    cleaned = re.sub(r"^\s*(?:\d+(?:\.\d+)*\.?|[-*])\s+", "", cleaned).strip()
    cleaned = cleaned.rstrip("?.,:;").strip()
    return cleaned[:96].strip()


def extract_structural(chunk: GraphChunk) -> Extraction:
    """Zero-LLM extraction of headings, TOC entries, wikilinks, and Anki fronts."""
    result = Extraction()
    text = chunk.text_content.strip()
    if not text:
        return result

    root_name = _clean_name(chunk.chapter or chunk.title) or "Untitled Source"
    seen_names: set[str] = set()
    seen_edges: set[tuple[str, str, str]] = set()
    parent_name = root_name

    def add_concept(name: str, concept_type: str) -> None:
        nonlocal parent_name
        clean = _clean_name(name)
        if not clean or clean in seen_names:
            return
        seen_names.add(clean)
        result.concepts.append(ExtractedConcept(name=clean, type=concept_type))
        edge_key = (parent_name, clean, "contains_section")
        if parent_name != clean and edge_key not in seen_edges:
            seen_edges.add(edge_key)
            result.edges.append(
                ExtractedRelation(source=parent_name, target=clean, relation="contains_section")
            )
        if concept_type in ("source", "heading"):
            parent_name = clean

    add_concept(root_name, "source")

    for raw_line in text.splitlines():
        line = raw_line.strip()
        heading = _HEADING_RE.match(raw_line)
        if heading:
            add_concept(heading.group(2), "heading")
            continue
        toc = _TOC_DOTTED_RE.match(line) or _CHAPTER_RE.match(line)
        if toc:
            add_concept(toc.group(1), "toc")
            continue
        for target in _WIKILINK_RE.findall(line):
            name = _clean_name(target)
            if not name:
                continue
            if name not in seen_names:
                seen_names.add(name)
                result.concepts.append(ExtractedConcept(name=name, type="wikilink"))
            edge_key = (parent_name, name, "wikilink")
            if edge_key not in seen_edges:
                seen_edges.add(edge_key)
                result.edges.append(
                    ExtractedRelation(source=parent_name, target=name, relation="wikilink")
                )
        front = _ANKI_FRONT_RE.match(line)
        if front:
            name = _clean_name(front.group(1))
            if name:
                if name not in seen_names:
                    seen_names.add(name)
                    result.concepts.append(ExtractedConcept(name=name, type="anki_front"))
                edge_key = (parent_name, name, "card_front")
                if edge_key not in seen_edges:
                    seen_edges.add(edge_key)
                    result.edges.append(
                        ExtractedRelation(source=parent_name, target=name, relation="card_front")
                    )
    return result


def _strip_code_fence(raw: str) -> str:
    """Remove Markdown JSON fences before parsing an LLM response."""
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```[a-zA-Z0-9]*\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def _complete_json_objects(raw: str) -> list[str]:
    """Return every balanced JSON object, skipping prose/brace fragments before it."""
    objects: list[str] = []
    idx = 0
    while idx < len(raw):
        start = raw.find("{", idx)
        if start < 0:
            break
        depth = 0
        in_string = False
        escaped = False
        end = -1
        for pos in range(start, len(raw)):
            ch = raw[pos]
            if in_string:
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == '"':
                    in_string = False
                continue
            if ch == '"':
                in_string = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    end = pos
                    break
        if end < 0:
            break
        objects.append(raw[start : end + 1])
        idx = end + 1
    return objects


def parse_llm_extraction(raw: str, *, max_concepts: int) -> Extraction:
    """Parse a bounded ``{"concepts": [...], "edges": [...]}`` LLM payload defensively."""
    cleaned = _strip_code_fence(raw)
    candidates: list[str] = list(reversed(_complete_json_objects(cleaned)))
    candidates.append(cleaned)
    relaxed = re.sub(r",\s*([}\]])", r"\1", cleaned)
    if relaxed != cleaned:
        candidates.append(relaxed)

    payload: Any = None
    last_error: json.JSONDecodeError | None = None
    for candidate in candidates:
        try:
            payload = json.loads(candidate)
            break
        except json.JSONDecodeError as exc:
            last_error = exc
    if payload is None:
        detail = last_error.msg if last_error is not None else "no object found"
        raise ConceptLLMError(f"LLM response was not valid JSON: {detail}")
    if not isinstance(payload, dict):
        raise ConceptLLMError("LLM JSON payload must be an object")

    result = Extraction()
    seen_names: set[str] = set()
    raw_concepts = payload.get("concepts", [])
    if isinstance(raw_concepts, list):
        for item in raw_concepts:
            if len(result.concepts) >= max_concepts:
                break
            if not isinstance(item, dict):
                continue
            name = _clean_name(str(item.get("name") or ""))
            if not name or name in seen_names:
                continue
            seen_names.add(name)
            result.concepts.append(
                ExtractedConcept(
                    name=name,
                    type=str(item.get("type") or "entity")[:32],
                    summary=str(item.get("summary") or "")[:512],
                )
            )

    raw_edges = payload.get("edges", [])
    if isinstance(raw_edges, list):
        for item in raw_edges:
            if len(result.edges) >= max_concepts * 2:
                break
            if not isinstance(item, dict):
                continue
            source = _clean_name(str(item.get("source") or ""))
            target = _clean_name(str(item.get("target") or ""))
            relation = str(item.get("relation") or "APPLIES_TO").strip().upper()[:32]
            if relation not in LEARNING_RELATIONS:
                relation = "APPLIES_TO"
            if not source or not target or source == target:
                continue
            try:
                weight = float(item.get("weight", 1.0))
            except (TypeError, ValueError):
                weight = 1.0
            result.edges.append(
                ExtractedRelation(
                    source=source,
                    target=target,
                    relation=relation,
                    weight=max(0.0, min(1.0, weight)),
                )
            )
    return result


_LLM_SYSTEM_PROMPT = (
    "You extract a compact learning concept graph from one study-text chunk. Return ONLY "
    'a JSON object with shape {"concepts":[{"name","type","summary"}],'
    '"edges":[{"source","target","relation","weight"}]}. '
    "Use short factual names, type in {entity, concept, theme, method, skill}, one-sentence "
    "summaries, and only these learning-ontology relations: "
    + ", ".join(LEARNING_RELATIONS)
    + ". PREREQUISITE_OF means source must be understood before target; DERIVED_FROM means "
    "target follows logically from source; ANALOGY_OF means similar structure; "
    "CONTRASTS_WITH means importantly different; SPECIAL_CASE_OF means source is a narrower "
    "instance of target; APPLIES_TO means source is used in target. Use only names you listed."
)


_SUMMARY_SYSTEM_PROMPT = (
    "Summarize the study material into 3-5 concise factual sentences for a learner. "
    "Keep key terms, definitions, and prerequisite ideas. Return plain text only, no Markdown."
)


@dataclass(slots=True)
class OpenAICompatibleConceptClient:
    """Cloud OpenAI-compatible chat-completions client (CLIProxyAPI :8317 by default)."""

    base_url: str = "http://127.0.0.1:8317/v1"
    model: str = "gemini-3-flash"
    api_key: str = ""
    timeout: float = 60.0
    max_output_tokens: int = 2048
    max_chars_per_chunk: int = 4000
    reasoning_effort: str = "none"
    client: httpx.Client | None = None
    _owns_client: bool = field(init=False, repr=False, default=False)
    _client: httpx.Client = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.base_url = self.base_url.rstrip("/")
        self._owns_client = self.client is None
        self._client = self.client or httpx.Client(timeout=self.timeout)

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def extract(self, chunk: GraphChunk, *, max_concepts: int) -> Extraction:
        """Request one bounded JSON concept extraction for a single chunk."""
        user_text = (
            f"Artifact: {chunk.title}\nSection: {chunk.chapter or '-'}\n"
            f"xref_id: {chunk.xref_id}\n\n{chunk.text_content[: self.max_chars_per_chunk]}"
        )
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": _LLM_SYSTEM_PROMPT},
                {"role": "user", "content": user_text},
            ],
            "temperature": 0,
            "max_tokens": self.max_output_tokens,
            "max_completion_tokens": self.max_output_tokens,
        }
        if self.reasoning_effort and self.reasoning_effort != "none":
            payload["reasoning_effort"] = self.reasoning_effort
        try:
            resp = self._client.post(
                f"{self.base_url}/chat/completions", json=payload, headers=headers
            )
            resp.raise_for_status()
            data = resp.json()
            content = data["choices"][0]["message"]["content"]
        except (httpx.HTTPError, KeyError, IndexError, TypeError, ValueError) as exc:
            raise ConceptLLMError(
                f"OpenAI-compatible extraction failed: {type(exc).__name__}"
            ) from exc
        return parse_llm_extraction(str(content), max_concepts=max_concepts)

    def summarize(self, title: str, text: str) -> str:
        """Summarize one RAPTOR cluster through the cloud LLM (never a local LLM)."""
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": _SUMMARY_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": f"Title: {title}\n\n{text[: max(self.max_chars_per_chunk, 24_000)]}",
                },
            ],
            "temperature": 0,
            "max_tokens": self.max_output_tokens,
            "max_completion_tokens": self.max_output_tokens,
        }
        if self.reasoning_effort and self.reasoning_effort != "none":
            payload["reasoning_effort"] = self.reasoning_effort
        try:
            resp = self._client.post(
                f"{self.base_url}/chat/completions", json=payload, headers=headers
            )
            resp.raise_for_status()
            content = resp.json()["choices"][0]["message"]["content"]
        except (httpx.HTTPError, KeyError, IndexError, TypeError, ValueError) as exc:
            raise ConceptLLMError(
                f"OpenAI-compatible summarization failed: {type(exc).__name__}"
            ) from exc
        return str(content).strip()[:2048]


@dataclass(slots=True)
class GeminiConceptClient:
    """Native Gemini ``generateContent`` client; the API key is never logged."""

    api_key: str
    base_url: str = "https://generativelanguage.googleapis.com/v1beta"
    model: str = "gemini-3-flash"
    timeout: float = 60.0
    max_output_tokens: int = 2048
    max_chars_per_chunk: int = 4000
    reasoning_effort: str = "none"
    client: httpx.Client | None = None
    _owns_client: bool = field(init=False, repr=False, default=False)
    _client: httpx.Client = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.base_url = self.base_url.rstrip("/")
        self._owns_client = self.client is None
        self._client = self.client or httpx.Client(timeout=self.timeout)

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def extract(self, chunk: GraphChunk, *, max_concepts: int) -> Extraction:
        """Request one bounded JSON concept extraction from Gemini."""
        user_text = (
            f"{_LLM_SYSTEM_PROMPT}\n\nArtifact: {chunk.title}\n"
            f"Section: {chunk.chapter or '-'}\nxref_id: {chunk.xref_id}\n\n"
            f"{chunk.text_content[: self.max_chars_per_chunk]}"
        )
        try:
            resp = self._client.post(
                f"{self.base_url}/models/{self.model}:generateContent",
                params={"key": self.api_key},
                json={
                    "contents": [{"parts": [{"text": user_text}]}],
                    "generationConfig": {
                        "temperature": 0,
                        "maxOutputTokens": self.max_output_tokens,
                    },
                },
            )
            resp.raise_for_status()
            data = resp.json()
            content = data["candidates"][0]["content"]["parts"][0]["text"]
        except (httpx.HTTPError, KeyError, IndexError, TypeError, ValueError) as exc:
            # Deliberately omit exc text: HTTP errors may echo the key-bearing URL.
            raise ConceptLLMError(f"Gemini extraction failed: {type(exc).__name__}") from exc
        return parse_llm_extraction(str(content), max_concepts=max_concepts)

    def summarize(self, title: str, text: str) -> str:
        """Summarize one RAPTOR cluster through Gemini (never a local LLM)."""
        prompt = (
            f"{_SUMMARY_SYSTEM_PROMPT}\n\nTitle: {title}\n\n"
            f"{text[: max(self.max_chars_per_chunk, 24_000)]}"
        )
        try:
            resp = self._client.post(
                f"{self.base_url}/models/{self.model}:generateContent",
                params={"key": self.api_key},
                json={
                    "contents": [{"parts": [{"text": prompt}]}],
                    "generationConfig": {
                        "temperature": 0,
                        "maxOutputTokens": self.max_output_tokens,
                    },
                },
            )
            resp.raise_for_status()
            content = resp.json()["candidates"][0]["content"]["parts"][0]["text"]
        except (httpx.HTTPError, KeyError, IndexError, TypeError, ValueError) as exc:
            raise ConceptLLMError(f"Gemini summarization failed: {type(exc).__name__}") from exc
        return str(content).strip()[:2048]


def detect_local_harnesses() -> list[dict[str, str]]:
    """Detect installed agent harness CLIs / desktop apps on Windows/PATH."""
    found: list[dict[str, str]] = []
    cli_presets = (
        ("opencode", "opencode run"),
        ("freebuff", "freebuff --print"),
        ("command-code", "command-code"),
        ("deepseek-harness", "deepseek-harness"),
        ("claude", "claude -p"),
    )
    for name, default_cmd in cli_presets:
        exe = shutil.which(name)
        if exe:
            found.append({"name": name, "path": exe, "cmd": default_cmd})
    programs_dir = Path(os.environ.get("LOCALAPPDATA", "")) / "Programs"
    if programs_dir.is_dir():
        for folder in sorted(programs_dir.iterdir()):
            low = folder.name.lower()
            if any(k in low for k in ("opencode", "freebuff", "deepseek", "command")):
                found.append({"name": folder.name, "path": str(folder), "cmd": ""})
    return found


@dataclass(slots=True)
class SubprocessHarnessConceptClient:
    """Headless CLI runner piping KG prompts to an external agent harness via stdin."""

    command_template: str
    model: str = ""
    timeout: float = 120.0
    max_chars_per_chunk: int = 4000

    def close(self) -> None:
        return None

    def _run(self, prompt: str) -> str:
        rendered = self.command_template.replace("{model}", self.model or "").strip()
        argv = shlex.split(rendered, posix=False)
        if not argv:
            raise ConceptLLMError("Harness CLI command is empty")
        try:
            proc = subprocess.run(
                argv,
                input=prompt,
                capture_output=True,
                text=True,
                timeout=self.timeout,
                shell=False,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise ConceptLLMError(f"Harness CLI failed: {type(exc).__name__}") from exc
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout).strip()[:200]
            raise ConceptLLMError(f"Harness CLI exited {proc.returncode}: {err}")
        return proc.stdout.strip()

    def extract(self, chunk: GraphChunk, *, max_concepts: int) -> Extraction:
        prompt = (
            f"{_LLM_SYSTEM_PROMPT}\n\n"
            f"Artifact: {chunk.title}\nSection: {chunk.chapter or '-'}\n"
            f"xref_id: {chunk.xref_id}\n\n{chunk.text_content[: self.max_chars_per_chunk]}"
        )
        return parse_llm_extraction(self._run(prompt), max_concepts=max_concepts)

    def summarize(self, title: str, text: str) -> str:
        prompt = (
            f"{_SUMMARY_SYSTEM_PROMPT}\n\nTitle: {title}\n\n"
            f"{text[: max(self.max_chars_per_chunk, 24_000)]}"
        )
        return self._run(prompt)[:2048]


def create_llm_client(
    config: RagConfig,
    *,
    model_override: str | None = None,
    effort_override: str | None = None,
    route_override: str | None = None,
    harness_cmd_override: str | None = None,
) -> ConceptLLMClient:
    """Build the configured cloud LLM or headless harness CLI client (never local Ollama LLM)."""
    resolved_model = (model_override or "").strip() or config.llm_model
    resolved_effort = (effort_override or "none").strip().lower()
    resolved_route = (route_override or "cliproxy").strip().lower()
    if resolved_route == "harness":
        cmd = (harness_cmd_override or "").strip() or config.harness_cmd
        if not cmd:
            raise ValueError("Harness CLI route selected but no harness command is configured")
        return SubprocessHarnessConceptClient(
            command_template=cmd,
            model=resolved_model,
            timeout=max(config.llm_timeout_seconds, 120.0),
            max_chars_per_chunk=config.llm_max_chars_per_chunk,
        )
    if config.llm_provider == "gemini":
        if not config.llm_api_key:
            raise ValueError("Gemini concept extraction requires an API key")
        return GeminiConceptClient(
            api_key=config.llm_api_key,
            model=resolved_model,
            timeout=config.llm_timeout_seconds,
            max_chars_per_chunk=config.llm_max_chars_per_chunk,
        )
    return OpenAICompatibleConceptClient(
        base_url=config.llm_base_url,
        model=resolved_model,
        api_key=config.llm_api_key,
        timeout=config.llm_timeout_seconds,
        max_chars_per_chunk=config.llm_max_chars_per_chunk,
        reasoning_effort=resolved_effort,
    )


class ConceptGraphExtractor:
    """Resumable batch extractor that writes concepts back into the single-writer store."""

    def __init__(
        self,
        store: IndexStore,
        *,
        llm_client: ConceptLLMClient | None = None,
        config: ExtractorConfig | None = None,
    ) -> None:
        self.store = store
        self.llm_client = llm_client
        self.config = config or ExtractorConfig()

    def extract(
        self,
        *,
        passes: Sequence[str] = (STRUCTURAL_PASS,),
        title: str | None = None,
        xref_id: str | None = None,
        artifact_id: str | None = None,
        limit: int | None = None,
        force: bool = False,
        progress_cb: Callable[[int, int, str], None] | None = None,
    ) -> dict[str, Any]:
        """Extract selected passes over SQLite chunks, skipping already-cached hashes."""
        selected = tuple(passes) or (STRUCTURAL_PASS,)
        invalid = [p for p in selected if p not in VALID_PASSES]
        if invalid:
            raise ValueError(f"Unknown extraction pass(es): {', '.join(invalid)}")
        if LLM_PASS in selected and self.llm_client is None:
            raise ValueError("LLM pass requested but no cloud LLM client is configured")

        chunks = self.store.iter_graph_chunks(
            title=title, xref_id=xref_id, artifact_id=artifact_id, limit=limit
        )
        done = {pass_name: self.store.get_extracted_hashes(pass_name) for pass_name in selected}

        concept_batch: dict[str, ConceptRecord] = {}
        edge_batch: dict[tuple[str, str, str], ConceptEdgeRecord] = {}
        mention_batch: dict[tuple[str, str], ConceptMentionRecord] = {}
        state_batch: list[ExtractionStateRecord] = []
        errors: list[dict[str, str]] = []
        total = len(chunks)
        scanned = skipped = extracted = batches = 0
        concepts_written = edges_written = mentions_written = 0

        def flush() -> None:
            nonlocal batches, concepts_written, edges_written, mentions_written
            if not state_batch:
                return
            self.store.apply_graph_extraction(
                list(concept_batch.values()),
                list(edge_batch.values()),
                list(mention_batch.values()),
                state_batch,
            )
            batches += 1
            concepts_written += len(concept_batch)
            edges_written += len(edge_batch)
            mentions_written += len(mention_batch)
            concept_batch.clear()
            edge_batch.clear()
            mention_batch.clear()
            state_batch.clear()

        for idx, chunk in enumerate(chunks, start=1):
            scanned += 1
            for pass_name in selected:
                if not force and done[pass_name].get(chunk.chunk_id) == chunk.content_hash:
                    skipped += 1
                    continue
                try:
                    if pass_name == STRUCTURAL_PASS:
                        extraction = extract_structural(chunk)
                    else:
                        assert self.llm_client is not None  # validated above
                        try:
                            extraction = self.llm_client.extract(
                                chunk, max_concepts=self.config.max_llm_concepts
                            )
                        except ConceptLLMError:
                            # Cloud endpoints occasionally emit truncated/non-JSON output;
                            # one bounded retry avoids permanently poisoning the cache.
                            extraction = self.llm_client.extract(
                                chunk, max_concepts=self.config.max_llm_concepts
                            )
                except Exception as exc:
                    errors.append(
                        {
                            "chunk_id": chunk.chunk_id,
                            "pass": pass_name,
                            "error": str(exc)[:200],
                        }
                    )
                    continue

                extracted += 1
                for candidate in extraction.concepts:
                    cid = concept_id(candidate.name)
                    previous = concept_batch.get(cid)
                    summary = candidate.summary
                    if previous is not None and previous.summary and not summary:
                        summary = previous.summary
                    concept_batch[cid] = ConceptRecord(
                        concept_id=cid,
                        name=candidate.name,
                        type=candidate.type,
                        summary=summary,
                    )
                    key = (cid, chunk.chunk_id)
                    mention_batch[key] = ConceptMentionRecord(
                        concept_id=cid,
                        chunk_id=chunk.chunk_id,
                        artifact_id=chunk.artifact_id,
                        xref_id=chunk.xref_id,
                    )
                for relation in extraction.edges:
                    from_id, to_id = concept_id(relation.source), concept_id(relation.target)
                    edge_key = (from_id, to_id, relation.relation)
                    edge_batch[edge_key] = ConceptEdgeRecord(
                        from_concept_id=from_id,
                        to_concept_id=to_id,
                        relation=relation.relation,
                        weight=relation.weight,
                        source_chunk_id=chunk.chunk_id,
                    )
                state_batch.append(
                    ExtractionStateRecord(chunk.chunk_id, chunk.content_hash, pass_name)
                )
            if len(state_batch) >= self.config.batch_size:
                flush()
            if progress_cb is not None:
                progress_cb(idx, total, chunk.chunk_id)
        flush()

        return {
            "ok": True,
            "passes": list(selected),
            "scanned": scanned,
            "skipped": skipped,
            "extracted": extracted,
            "batches": batches,
            "concepts_written": concepts_written,
            "edges_written": edges_written,
            "mentions_written": mentions_written,
            "errors": errors,
        }


def personalized_pagerank(
    names: dict[str, str],
    edges: list[tuple[str, str, float]],
    seed_ids: Sequence[str],
    *,
    top_k: int = 12,
    damping: float = 0.85,
) -> list[dict[str, Any]]:
    """HippoRAG-style associative recall: PPR seeded from query-matched concepts."""
    seeds = [cid for cid in seed_ids if cid in names]
    if not seeds or not names:
        return []
    graph: nx.DiGraph[Any] = nx.DiGraph()
    graph.add_nodes_from(names)
    for source, target, weight in edges:
        if source in names and target in names:
            graph.add_edge(source, target, weight=max(float(weight), 1e-6))
    personalization = {cid: 1.0 / len(seeds) for cid in seeds}
    scores = nx.pagerank(graph, alpha=damping, personalization=personalization, weight="weight")
    ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)[:top_k]
    return [
        {"concept_id": cid, "name": names[cid], "score": round(float(score), 6)}
        for cid, score in ranked
    ]


@dataclass(frozen=True, slots=True)
class SummarizerConfig:
    """Bounded settings for RAPTOR bottom-up summarization."""

    max_chars_per_section: int = 24_000
    max_sections: int = 80
    max_concepts: int = 12


_COMMON_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "of",
        "to",
        "in",
        "is",
        "a",
        "that",
        "for",
        "with",
        "as",
        "on",
        "by",
        "are",
        "this",
        "be",
        "or",
        "from",
    }
)
_ALLOWED_SYMBOLS = frozenset("–—‘’“”•°±×÷µΩπαβγδεθλμσφωΔΣΩ≈≠≤≥→←↔∈∞√∫∂∑⋅′″\n\t\r ")


def is_mojibake_text(sample: str) -> bool:
    """Return True if a text sample looks like broken PDF font/CMap encoding."""
    total = len(sample)
    if total < 250:
        return False
    bengali = sum(1 for ch in sample if "\u0980" <= ch <= "\u09ff")
    if bengali / total > 0.15:
        return False
    weird = sum(1 for ch in sample if ord(ch) > 127 and ch not in _ALLOWED_SYMBOLS)
    if (weird / total) > 0.15:
        return True
    words = re.findall(r"[A-Za-z]{2,}", sample.lower())
    if len(words) >= 20:
        stops = sum(1 for w in words if w in _COMMON_STOPWORDS)
        if (stops / len(words)) < 0.04:
            return True
    return False


def _mean_embedding(vectors: list[list[float]]) -> bytes | None:
    """Average existing embeddinggemma vectors into one normalized summary vector."""
    usable = [v for v in vectors if v]
    if not usable:
        return None
    matrix = np.asarray(usable, dtype=np.float32)
    mean = matrix.mean(axis=0)
    norm = float(np.linalg.norm(mean))
    if norm > 0.0:
        mean = mean / norm
    return mean.astype(np.float32).tobytes()


_PAGE_CHAPTER_RE = re.compile(r"^Page\s+(\d+)$", re.IGNORECASE)


def _group_chunks_for_raptor(
    chunks: Sequence[GraphChunk],
    *,
    max_sections_per_book: int = 80,
    target_chars_per_section: int = 24_000,
) -> list[tuple[tuple[str, str], list[GraphChunk]]]:
    """Group chunks into uniform-density sections (small books -> fewer, big books -> more)."""
    by_artifact: dict[str, list[GraphChunk]] = defaultdict(list)
    for chunk in chunks:
        by_artifact[chunk.artifact_id].append(chunk)

    grouped: list[tuple[tuple[str, str], list[GraphChunk]]] = []
    cap = max(1, max_sections_per_book)
    base_target = max(1_000, target_chars_per_section)
    for aid, items in sorted(by_artifact.items()):
        page_pairs: list[tuple[int, GraphChunk]] = []
        for c in items:
            m = _PAGE_CHAPTER_RE.match((c.chapter or "").strip())
            if m:
                page_pairs.append((int(m.group(1)), c))

        # If >=70% of chunks use generic "Page N" labels, group by uniform character density.
        if page_pairs and len(page_pairs) >= int(len(items) * 0.7):
            by_page: dict[int, list[GraphChunk]] = defaultdict(list)
            for p, c in page_pairs:
                by_page[p].append(c)
            unique_pages = sorted(by_page)
            total_chars = sum(len(c.text_content) for _, c in page_pairs)
            effective_target = max(base_target, (total_chars + cap - 1) // cap)

            cur_pages: list[int] = []
            cur_chunks: list[GraphChunk] = []
            cur_chars = 0

            for p in unique_pages:
                p_chunks = by_page[p]
                p_chars = sum(len(c.text_content) for c in p_chunks)
                if cur_pages and (cur_chars + p_chars) > effective_target:
                    label = (
                        f"Pages {cur_pages[0]}-{cur_pages[-1]}"
                        if len(cur_pages) > 1
                        else f"Page {cur_pages[0]}"
                    )
                    grouped.append(((aid, label), list(cur_chunks)))
                    cur_pages.clear()
                    cur_chunks.clear()
                    cur_chars = 0
                cur_pages.append(p)
                cur_chunks.extend(p_chunks)
                cur_chars += p_chars
            if cur_pages:
                label = (
                    f"Pages {cur_pages[0]}-{cur_pages[-1]}"
                    if len(cur_pages) > 1
                    else f"Page {cur_pages[0]}"
                )
                grouped.append(((aid, label), list(cur_chunks)))
        else:
            by_chapter: dict[str, list[GraphChunk]] = defaultdict(list)
            for c in items:
                by_chapter[c.chapter or "Overview"].append(c)
            total_chars = sum(len(c.text_content) for c in items)
            effective_target = max(base_target, (total_chars + cap - 1) // cap)
            added = 0
            for ch_name, ch_items in sorted(by_chapter.items()):
                if added >= cap:
                    break
                ch_chars = sum(len(c.text_content) for c in ch_items)
                if ch_chars <= effective_target:
                    grouped.append(((aid, ch_name), ch_items))
                    added += 1
                    continue
                part_num = 1
                part_chunks: list[GraphChunk] = []
                part_chars = 0
                for c in ch_items:
                    c_len = len(c.text_content)
                    if part_chunks and (part_chars + c_len) > effective_target and added < cap - 1:
                        grouped.append(((aid, f"{ch_name} (Part {part_num})"), list(part_chunks)))
                        part_num += 1
                        added += 1
                        part_chunks.clear()
                        part_chars = 0
                    part_chunks.append(c)
                    part_chars += c_len
                if part_chunks and added < cap:
                    label = f"{ch_name} (Part {part_num})" if part_num > 1 else ch_name
                    grouped.append(((aid, label), list(part_chunks)))
                    added += 1
    return grouped


def summarize_raptor(
    store: IndexStore,
    llm_client: ConceptLLMClient,
    *,
    artifact_id: str | None = None,
    title: str | None = None,
    limit: int | None = None,
    force: bool = False,
    config: SummarizerConfig | None = None,
    section_filter: Sequence[str] | None = None,
    progress_cb: Callable[[int, int, str], None] | None = None,
    pause_check: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """Build Section -> Book -> Concept summary nodes from embedded chunks (RAPTOR)."""
    settings = config or SummarizerConfig()
    chunks = store.iter_graph_chunks(
        artifact_id=artifact_id,
        title=title,
        limit=limit,
        include_embeddings=True,
    )
    if not chunks:
        return {
            "ok": True,
            "sections": 0,
            "summaries_written": 0,
            "skipped": 0,
            "errors": [],
        }

    by_art_sample: dict[str, list[str]] = defaultdict(list)
    for chunk in chunks:
        if len(by_art_sample[chunk.artifact_id]) < 12:
            by_art_sample[chunk.artifact_id].append(chunk.text_content)
    mojibake_aids = {
        aid for aid, parts in by_art_sample.items() if is_mojibake_text(" ".join(parts))
    }
    clean_chunks = [c for c in chunks if c.artifact_id not in mojibake_aids]

    sections = _group_chunks_for_raptor(
        clean_chunks, max_sections_per_book=max(settings.max_sections, 80)
    )
    if section_filter:
        wanted = {s.strip() for s in section_filter if s.strip()}
        sections = [item for item in sections if item[0][1] in wanted]
    existing = store.get_summary_node_ids()
    records: list[SummaryNodeRecord] = []
    children: dict[str, list[SummaryNodeRecord]] = defaultdict(list)
    errors: list[dict[str, str]] = [
        {"summary_id": aid, "error": "skipped_mojibake_text"} for aid in sorted(mojibake_aids)
    ]
    skipped = 0

    used_model = str(getattr(llm_client, "model", "") or "")
    used_effort = str(getattr(llm_client, "reasoning_effort", "") or "")
    for idx, ((aid, section_title), items) in enumerate(sections, start=1):
        if pause_check is not None:
            pause_check()
        section_id = f"sum_{hashlib.sha256(f'{aid}|{section_title}'.encode()).hexdigest()[:16]}"
        book_id = f"book_{hashlib.sha256(aid.encode('utf-8')).hexdigest()[:16]}"
        if section_id in existing and not force:
            skipped += 1
            continue
        text = "\n".join(item.text_content for item in items)[: settings.max_chars_per_section]
        try:
            summary = llm_client.summarize(f"{items[0].title} - {section_title}", text)
        except ConceptLLMError as exc:
            errors.append({"summary_id": section_id, "error": str(exc)[:200]})
            continue
        node = SummaryNodeRecord(
            summary_id=section_id,
            artifact_id=aid,
            level=0,
            parent_id=book_id,
            title=section_title,
            summary_text=summary,
            embedding_blob=_mean_embedding([c.embedding for c in items if c.embedding]),
            model_name=used_model,
            effort=used_effort,
        )
        records.append(node)
        children[book_id].append(node)
        if progress_cb is not None:
            progress_cb(idx, len(sections), section_title)

    # Level 1: one consolidated book/chapter node per artifact.
    for book_id, section_nodes in children.items():
        if book_id in existing and not force:
            skipped += 1
            continue
        artifact_title = next(
            (c.title for c in chunks if c.artifact_id == section_nodes[0].artifact_id), "Book"
        )
        combined = "\n".join(n.summary_text for n in section_nodes)
        try:
            summary = llm_client.summarize(
                artifact_title, combined[: settings.max_chars_per_section]
            )
        except ConceptLLMError as exc:
            errors.append({"summary_id": book_id, "error": str(exc)[:200]})
            continue
        records.append(
            SummaryNodeRecord(
                summary_id=book_id,
                artifact_id=section_nodes[0].artifact_id,
                level=1,
                parent_id=None,
                title=f"{artifact_title} - consolidated",
                summary_text=summary,
                embedding_blob=_mean_embedding(
                    [
                        list(np.frombuffer(n.embedding_blob, dtype=np.float32))
                        for n in section_nodes
                        if n.embedding_blob
                    ]
                ),
                model_name=used_model,
                effort=used_effort,
            )
        )

    # Level 2: concept-level zoom nodes over the books that mention each top concept.
    for concept_id_value in store.top_concept_ids(settings.max_concepts):
        artifacts = store.concept_artifact_rows(concept_id_value)
        if not artifacts:
            continue
        summary_id = f"concept_{concept_id_value}"
        if summary_id in existing and not force:
            skipped += 1
            continue
        concept_summary_nodes = [
            n for n in records if n.level == 1 and n.artifact_id in {aid for aid, _ in artifacts}
        ]
        if not concept_summary_nodes:
            continue
        combined = "\n".join(n.summary_text for n in concept_summary_nodes)
        try:
            summary = llm_client.summarize(
                concept_id_value, combined[: settings.max_chars_per_section]
            )
        except ConceptLLMError as exc:
            errors.append({"summary_id": summary_id, "error": str(exc)[:200]})
            continue
        records.append(
            SummaryNodeRecord(
                summary_id=summary_id,
                artifact_id=concept_summary_nodes[0].artifact_id,
                level=2,
                parent_id=None,
                title=f"Concept: {concept_id_value}",
                summary_text=summary,
                embedding_blob=_mean_embedding(
                    [
                        list(np.frombuffer(n.embedding_blob, dtype=np.float32))
                        for n in concept_summary_nodes
                        if n.embedding_blob
                    ]
                ),
            )
        )

    store.upsert_summary_nodes(records)
    return {
        "ok": True,
        "sections": len(sections),
        "summaries_written": len(records),
        "skipped": skipped,
        "errors": errors,
    }


def extract_summary_ontology(
    store: IndexStore,
    llm_client: ConceptLLMClient,
    *,
    artifact_id: str | None = None,
    title: str | None = None,
    level: int | None = 0,
    limit: int | None = None,
    force: bool = False,
    batch_size: int = 16,
    max_concepts: int = 12,
    strict_relations: bool = True,
    summary_ids: Sequence[str] | None = None,
    progress_cb: Callable[[int, int, str], None] | None = None,
) -> dict[str, Any]:
    """Summary-First KG: extract strict Learning-Ontology edges from RAPTOR summary nodes.

    Caches per ``(summary_id, sha256(summary_text), "summary_ontology")`` in
    ``summary_extraction_state`` so runs can pause and resume without re-spending tokens.
    """
    nodes = store.iter_summary_nodes(
        artifact_id=artifact_id,
        title=title,
        level=level,
        limit=limit,
    )
    if summary_ids:
        wanted_ids = {s.strip() for s in summary_ids if s.strip()}
        nodes = [n for n in nodes if n.summary_id in wanted_ids]
    done = store.get_summary_extracted_hashes(SUMMARY_ONTOLOGY_PASS)
    allowed_relations = set(LEARNING_RELATIONS)

    concept_batch: dict[str, ConceptRecord] = {}
    edge_batch: dict[tuple[str, str, str], ConceptEdgeRecord] = {}
    state_batch: list[ExtractionStateRecord] = []
    errors: list[dict[str, str]] = []

    total = len(nodes)
    scanned = skipped = extracted = batches = 0
    concepts_written = edges_written = edges_filtered = 0

    def flush() -> None:
        nonlocal batches, concepts_written, edges_written
        if not state_batch:
            return
        store.apply_graph_extraction(
            list(concept_batch.values()),
            list(edge_batch.values()),
            [],
            [],
        )
        store.record_summary_extraction_state(state_batch)
        batches += 1
        concepts_written += len(concept_batch)
        edges_written += len(edge_batch)
        concept_batch.clear()
        edge_batch.clear()
        state_batch.clear()

    for idx, node in enumerate(nodes, start=1):
        scanned += 1
        summary_hash = hashlib.sha256(node.summary_text.encode("utf-8")).hexdigest()
        if not force and done.get(node.summary_id) == summary_hash:
            skipped += 1
            continue

        pseudo_chunk = GraphChunk(
            chunk_id=node.summary_id,
            artifact_id=node.artifact_id,
            xref_id="",
            title=node.title,
            chapter=f"RAPTOR L{node.level}",
            text_content=node.summary_text,
            content_hash=summary_hash,
        )
        try:
            try:
                extraction = llm_client.extract(pseudo_chunk, max_concepts=max_concepts)
            except ConceptLLMError:
                extraction = llm_client.extract(pseudo_chunk, max_concepts=max_concepts)
        except Exception as exc:
            errors.append(
                {
                    "summary_id": node.summary_id,
                    "pass": SUMMARY_ONTOLOGY_PASS,
                    "error": str(exc)[:200],
                }
            )
            continue

        extracted += 1
        for candidate in extraction.concepts:
            clean = _clean_name(candidate.name)
            if not clean:
                continue
            cid = concept_id(clean)
            previous = concept_batch.get(cid)
            summary = candidate.summary
            if previous is not None and previous.summary and not summary:
                summary = previous.summary
            concept_batch[cid] = ConceptRecord(
                concept_id=cid,
                name=clean,
                type=candidate.type,
                summary=summary,
            )

        for relation in extraction.edges:
            rel_norm = relation.relation.strip().upper().replace(" ", "_")
            if strict_relations and rel_norm not in allowed_relations:
                edges_filtered += 1
                continue
            src_clean = _clean_name(relation.source)
            dst_clean = _clean_name(relation.target)
            if not src_clean or not dst_clean or src_clean.lower() == dst_clean.lower():
                continue
            from_id, to_id = concept_id(src_clean), concept_id(dst_clean)
            rel_value = rel_norm if strict_relations else relation.relation.strip()
            edge_key = (from_id, to_id, rel_value)
            edge_batch[edge_key] = ConceptEdgeRecord(
                from_concept_id=from_id,
                to_concept_id=to_id,
                relation=rel_value,
                weight=relation.weight,
                source_chunk_id=node.summary_id,
            )

        state_batch.append(
            ExtractionStateRecord(
                node.summary_id,
                summary_hash,
                SUMMARY_ONTOLOGY_PASS,
                model_name=str(getattr(llm_client, "model", "") or ""),
                effort=str(getattr(llm_client, "reasoning_effort", "") or ""),
            )
        )
        if len(state_batch) >= max(1, batch_size):
            flush()
        if progress_cb is not None:
            progress_cb(idx, total, node.summary_id)

    flush()
    return {
        "ok": True,
        "pass": SUMMARY_ONTOLOGY_PASS,
        "scanned": scanned,
        "skipped": skipped,
        "extracted": extracted,
        "batches": batches,
        "concepts_written": concepts_written,
        "edges_written": edges_written,
        "edges_filtered": edges_filtered,
        "errors": errors,
    }


def build_harness_prompt(
    store: IndexStore,
    *,
    stage: Literal["raptor", "summary_ontology"],
    artifact_id: str,
    section_titles: Sequence[str] | None = None,
    summary_ids: Sequence[str] | None = None,
    max_chars_per_item: int = 4500,
) -> dict[str, Any]:
    """Build a complete, copy-paste-ready prompt for an external agent harness."""
    if stage == "raptor":
        chunks = store.iter_graph_chunks(artifact_id=artifact_id, include_embeddings=False)
        if not chunks:
            raise ValueError(f"No text chunks found for artifact '{artifact_id}'")
        sections = _group_chunks_for_raptor(chunks, max_sections_per_book=80)
        if section_titles:
            wanted = {s.strip() for s in section_titles if s.strip()}
            sections = [item for item in sections if item[0][1] in wanted]
        if not sections:
            raise ValueError("No matching sections found for the selected filter")
        book_title = chunks[0].title
        xref_id = chunks[0].xref_id
        blocks: list[str] = []
        selected_labels: list[str] = []
        for (_, sec_title), items in sections[:6]:
            selected_labels.append(sec_title)
            body = "\n".join(c.text_content for c in items)[:max_chars_per_item]
            blocks.append(f"### SECTION: {sec_title}\n{body}")
        prompt = (
            f"{_SUMMARY_SYSTEM_PROMPT}\n\n"
            f"Book: {book_title}\n"
            f"artifact_id: {artifact_id}\n"
            f"xref_id: {xref_id}\n"
            f"Selected Sections ({len(selected_labels)}): {', '.join(selected_labels)}\n\n"
            "For each section below, output a concise 4-6 sentence conceptual summary "
            "keeping key definitions, formulas, and prerequisite ideas.\n\n" + "\n\n".join(blocks)
        )
        return {
            "ok": True,
            "stage": "raptor",
            "artifact_id": artifact_id,
            "book_title": book_title,
            "items": selected_labels,
            "prompt": prompt,
        }

    # stage == "summary_ontology"
    nodes = store.iter_summary_nodes(artifact_id=artifact_id, level=0)
    if summary_ids:
        wanted_ids = {s.strip() for s in summary_ids if s.strip()}
        nodes = [n for n in nodes if n.summary_id in wanted_ids]
    if not nodes:
        raise ValueError(
            f"No RAPTOR L0 summary nodes found for artifact '{artifact_id}'. Run Stage 3 first."
        )
    blocks = []
    picked_ids: list[str] = []
    for n in nodes[:8]:
        picked_ids.append(n.summary_id)
        blocks.append(
            f"### SUMMARY_ID: {n.summary_id} | {n.title}\n{n.summary_text[:max_chars_per_item]}"
        )
    allowed = ", ".join(LEARNING_RELATIONS)
    prompt = (
        f"{_LLM_SYSTEM_PROMPT}\n\n"
        f"STRICT ONTOLOGY RULE: Every edge relation MUST be one of: [{allowed}]. "
        "Do NOT emit biographical or publisher trivia.\n"
        f"artifact_id: {artifact_id}\n"
        f"Summary Nodes ({len(picked_ids)}): {', '.join(picked_ids)}\n\n" + "\n\n".join(blocks)
    )
    return {
        "ok": True,
        "stage": "summary_ontology",
        "artifact_id": artifact_id,
        "items": picked_ids,
        "prompt": prompt,
    }
