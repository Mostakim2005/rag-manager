"""Curated importer for Quran (AR/EN/BN), key Tafsir (EN/BN), and core Hadith ONLY."""

from __future__ import annotations

import hashlib
import json
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from rag_manager.config import get_thermal_profile
from rag_manager.db import IndexStore
from rag_manager.embedder import OllamaMultimodalClient
from rag_manager.islamic.catalog import CORE_HADITH_ALLOWED_FILES, DEFAULT_DATASETS_DIR
from rag_manager.xref import ArtifactPayload, ChunkInput


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _chunk_text(text: str, max_chars: int = 1400, overlap: int = 180) -> list[str]:
    cleaned = " ".join(text.split())
    if not cleaned:
        return []
    if len(cleaned) <= max_chars:
        return [cleaned]
    out: list[str] = []
    start = 0
    step = max(200, max_chars - overlap)
    while start < len(cleaned):
        piece = cleaned[start : start + max_chars].strip()
        if piece:
            out.append(piece)
        if start + max_chars >= len(cleaned):
            break
        start += step
    return out


def _load_quran_edition_map(path: Path) -> dict[tuple[int, int], str]:
    if not path.is_file():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    rows = raw.get("quran") if isinstance(raw, dict) else None
    if not isinstance(rows, list):
        rows = raw.get("chapter") if isinstance(raw, dict) else []
    mapping: dict[tuple[int, int], str] = {}
    if isinstance(rows, list):
        for row in rows:
            if not isinstance(row, dict):
                continue
            ch = int(row.get("chapter") or 0)
            vs = int(row.get("verse") or 0)
            txt = str(row.get("text") or "").strip()
            if ch > 0 and vs > 0 and txt:
                mapping[(ch, vs)] = txt
    return mapping


def _build_quran_artifacts(
    datasets_root: Path,
    *,
    ayahs_per_chunk: int = 5,
) -> list[ArtifactPayload]:
    q_dir = datasets_root / "quran"
    ar_map = _load_quran_edition_map(q_dir / "ara-quranuthmanienc.json")
    en_map = _load_quran_edition_map(q_dir / "eng-ummmuhammad.json")
    bn_map = _load_quran_edition_map(q_dir / "ben-muhiuddinkhan.json")

    all_keys = sorted(set(ar_map) | set(en_map) | set(bn_map))
    if not all_keys:
        return []

    by_surah: dict[int, list[int]] = {}
    for ch, vs in all_keys:
        by_surah.setdefault(ch, []).append(vs)

    source_file = next(
        (
            p
            for p in (
                q_dir / "eng-ummmuhammad.json",
                q_dir / "ara-quranuthmanienc.json",
                q_dir / "ben-muhiuddinkhan.json",
            )
            if p.is_file()
        ),
        q_dir / "quran.json",
    )

    artifacts: list[ArtifactPayload] = []
    group_size = max(1, ayahs_per_chunk)
    for surah_num in sorted(by_surah):
        verses = sorted(by_surah[surah_num])
        chunks: list[ChunkInput] = []
        raw_lines: list[str] = []
        for idx in range(0, len(verses), group_size):
            batch_vs = verses[idx : idx + group_size]
            parts: list[str] = []
            for v in batch_vs:
                ar_t = ar_map.get((surah_num, v), "")
                en_t = en_map.get((surah_num, v), "")
                bn_t = bn_map.get((surah_num, v), "")
                lines = [f"[Quran {surah_num}:{v}]"]
                if ar_t:
                    lines.append(f"AR: {ar_t}")
                if en_t:
                    lines.append(f"EN: {en_t}")
                if bn_t:
                    lines.append(f"BN: {bn_t}")
                parts.append("\n".join(lines))
            joined = "\n\n".join(parts)
            raw_lines.append(joined)
            v_start, v_end = batch_vs[0], batch_vs[-1]
            chap_label = (
                f"Surah {surah_num} · Ayah {v_start}"
                if v_start == v_end
                else f"Surah {surah_num} · Ayahs {v_start}-{v_end}"
            )
            chunks.append(
                ChunkInput(
                    chunk_index=len(chunks),
                    modality="text",
                    text_content=joined,
                    page_number=v_start,
                    chapter=chap_label,
                )
            )
        digest = _sha256_text("\n".join(raw_lines))
        artifacts.append(
            ArtifactPayload(
                xref_id=f"xref_quran_surah_{surah_num:03d}",
                source_app="books",
                source_uri=f"islamic://quran/surah/{surah_num:03d}",
                title=f"Quran Surah {surah_num:03d} (AR/EN/BN)",
                author="Tanzil / Saheeh International / Muhiuddin Khan",
                file_path=source_file,
                content_hash=digest,
                chunks=chunks,
                metadata={
                    "domain": "Quran",
                    "subfolder": "AR-EN-BN",
                    "cluster": "islamic",
                    "dataset": "quran",
                    "surah": surah_num,
                },
            )
        )
    return artifacts


def _build_tafsir_artifacts(
    datasets_root: Path,
    *,
    editions: list[str] | None = None,
) -> list[ArtifactPayload]:
    t_root = datasets_root / "tafsir"
    if not t_root.is_dir():
        return []
    edition_dirs = sorted(d for d in t_root.iterdir() if d.is_dir())
    if editions:
        wanted = set(editions)
        edition_dirs = [d for d in edition_dirs if d.name in wanted]

    artifacts: list[ArtifactPayload] = []
    for ed_dir in edition_dirs:
        slug = ed_dir.name
        lang = "bn" if slug.startswith("bn") else ("ar" if slug.startswith("ar") else "en")
        surah_files = sorted(ed_dir.glob("*.json"))
        for s_file in surah_files:
            try:
                raw = json.loads(s_file.read_text(encoding="utf-8-sig"))
            except Exception:
                continue
            ayahs = (
                raw
                if isinstance(raw, list)
                else (raw.get("ayahs") if isinstance(raw, dict) else [])
            )
            if not isinstance(ayahs, list) or not ayahs:
                continue
            try:
                surah_num = int(s_file.stem)
            except ValueError:
                first_obj = ayahs[0] if isinstance(ayahs[0], dict) else {}
                surah_num = int(first_obj.get("surah") or 0)

            chunks: list[ChunkInput] = []
            raw_acc: list[str] = []
            for entry_idx, entry in enumerate(ayahs, start=1):
                if not isinstance(entry, dict):
                    continue
                ayah_num = int(entry.get("ayah") or entry_idx)
                body = str(entry.get("text") or "").strip()
                if not body:
                    continue
                header = f"[Tafsir {slug} {surah_num}:{ayah_num}]"
                raw_acc.append(f"{header} {body}")
                for part in _chunk_text(f"{header}\n{body}", max_chars=1400, overlap=160):
                    chunks.append(
                        ChunkInput(
                            chunk_index=len(chunks),
                            modality="text",
                            text_content=part,
                            page_number=ayah_num or None,
                            chapter=f"Surah {surah_num} · Ayah {ayah_num}",
                        )
                    )
            if not chunks:
                continue
            artifacts.append(
                ArtifactPayload(
                    xref_id=f"xref_tafsir_{slug}_{surah_num:03d}",
                    source_app="books",
                    source_uri=f"islamic://tafsir/{slug}/{surah_num:03d}",
                    title=f"Tafsir {slug} · Surah {surah_num:03d}",
                    author=slug,
                    file_path=s_file,
                    content_hash=_sha256_text("\n".join(raw_acc)),
                    chunks=chunks,
                    metadata={
                        "domain": "Tafsir",
                        "subfolder": f"{slug}/{lang}",
                        "cluster": "islamic",
                        "dataset": "tafsir",
                        "language": lang,
                        "surah": surah_num,
                    },
                )
            )
    return artifacts


def _build_core_hadith_artifacts(datasets_root: Path) -> list[ArtifactPayload]:
    h_dir = datasets_root / "hadith_core"
    if not h_dir.is_dir():
        return []
    artifacts: list[ArtifactPayload] = []
    for fname in sorted(CORE_HADITH_ALLOWED_FILES):
        fp = h_dir / fname
        if not fp.is_file():
            continue
        raw = json.loads(fp.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            continue
        raw_meta = raw.get("metadata")
        meta: dict[str, Any] = raw_meta if isinstance(raw_meta, dict) else {}
        raw_eng_meta = meta.get("english")
        eng_meta: dict[str, Any] = raw_eng_meta if isinstance(raw_eng_meta, dict) else {}
        book_title = str(eng_meta.get("title") or fp.stem)
        book_author = str(eng_meta.get("author") or "Classical Hadith Collection")

        chapters_by_id: dict[int, str] = {}
        for ch in raw.get("chapters", []):
            if isinstance(ch, dict) and ch.get("id") is not None:
                chapters_by_id[int(ch["id"])] = str(
                    ch.get("english") or ch.get("arabic") or f"Chapter {ch['id']}"
                ).strip()

        chunks: list[ChunkInput] = []
        raw_acc: list[str] = []
        for row in raw.get("hadiths", []):
            if not isinstance(row, dict):
                continue
            hid = row.get("idInBook") or row.get("id") or (len(chunks) + 1)
            cid = row.get("chapterId")
            chap = chapters_by_id.get(int(cid), "") if cid is not None else ""
            ar_txt = str(row.get("arabic") or "").strip()
            raw_en_obj = row.get("english")
            en_obj: dict[str, Any] = raw_en_obj if isinstance(raw_en_obj, dict) else {}
            narrator = str(en_obj.get("narrator") or "").strip()
            en_txt = str(en_obj.get("text") or "").strip()
            lines = [f"[{book_title} #{hid}]"]
            if chap:
                lines.append(f"Chapter: {chap}")
            if narrator:
                lines.append(narrator)
            if en_txt:
                lines.append(f"EN: {en_txt}")
            if ar_txt:
                lines.append(f"AR: {ar_txt}")
            joined = "\n".join(lines).strip()
            raw_acc.append(joined)
            for piece in _chunk_text(joined, max_chars=1600, overlap=150):
                chunks.append(
                    ChunkInput(
                        chunk_index=len(chunks),
                        modality="text",
                        text_content=piece,
                        page_number=int(hid) if str(hid).isdigit() else None,
                        chapter=chap or f"Hadith #{hid}",
                    )
                )
        if not chunks:
            continue
        artifacts.append(
            ArtifactPayload(
                xref_id=f"xref_hadith_core_{fp.stem}",
                source_app="books",
                source_uri=f"islamic://hadith-core/{fp.stem}",
                title=f"{book_title} (Core Hadith)",
                author=book_author,
                file_path=fp,
                content_hash=_sha256_text("\n".join(raw_acc)),
                chunks=chunks,
                metadata={
                    "domain": "Hadith",
                    "subfolder": "Core-Subset",
                    "cluster": "islamic",
                    "dataset": "hadith_core",
                },
            )
        )
    return artifacts


def ingest_curated_islamic(
    *,
    store: IndexStore,
    embedder: OllamaMultimodalClient,
    datasets_root: Path | None = None,
    include: tuple[str, ...] = ("quran", "tafsir", "hadith_core"),
    tafsir_editions: list[str] | None = None,
    ayahs_per_chunk: int = 5,
    profile: str = "cool",
    force: bool = False,
    progress_cb: Callable[[int, int, str], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    """Embed ONLY curated Quran, key Tafsir, and core Hadith into ``cluster='islamic'``."""
    t0 = time.perf_counter()
    root = (datasets_root or DEFAULT_DATASETS_DIR).resolve()
    prof = get_thermal_profile(profile)
    wanted = {item.strip().lower() for item in include if item.strip()}
    allowed_scopes = {"quran", "tafsir", "hadith_core"}
    unknown = wanted - allowed_scopes
    if unknown:
        raise ValueError(
            "Curated embedding strictly allows only quran, tafsir, hadith_core "
            f"(got disallowed: {', '.join(sorted(unknown))})"
        )

    payloads: list[ArtifactPayload] = []
    if "quran" in wanted:
        payloads.extend(_build_quran_artifacts(root, ayahs_per_chunk=ayahs_per_chunk))
    if "tafsir" in wanted:
        payloads.extend(_build_tafsir_artifacts(root, editions=tafsir_editions))
    if "hadith_core" in wanted:
        payloads.extend(_build_core_hadith_artifacts(root))

    indexed = 0
    skipped = 0
    total_chunks = 0
    total = len(payloads)

    for idx, payload in enumerate(payloads, start=1):
        if cancel_event is not None and cancel_event.is_set():
            break
        if not force:
            existing_hash = store.get_artifact_hash(payload.source_uri)
            if existing_hash == payload.content_hash:
                skipped += 1
                if progress_cb:
                    progress_cb(idx, total, f"skip:{payload.title}")
                continue

        if progress_cb:
            progress_cb(idx, total, f"embed:{payload.title}")
        texts = [c.text_content for c in payload.chunks]
        vectors = embedder.embed_texts(
            texts,
            batch_size=prof.batch_size,
            delay_ms=prof.delay_ms,
        )
        store.upsert_artifact(
            payload,
            embeddings=vectors,
            embedding_model=embedder.model,
        )
        indexed += 1
        total_chunks += len(payload.chunks)

    return {
        "ok": True,
        "cluster": "islamic",
        "datasets_root": str(root),
        "artifacts_total": total,
        "artifacts_indexed": indexed,
        "artifacts_skipped": skipped,
        "chunks_indexed": total_chunks,
        "embedding_model": embedder.model,
        "thermal_profile": prof.name,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
