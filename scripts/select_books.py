"""Select and pre-check unembedded books from E:\\Books for Stage 0 text-first embedding.

Applies the rules in ``docs/modules/book-selection-criteria.md``:
  * Grade 10 -> 1st-year university conceptual difficulty band
  * Strict EPUB-first deduplication (drops duplicate .pdf when .epub exists)
  * Fast body-page text-layer + Unicode + is_mojibake_text pre-check (no DB writes)
  * Strict exclusion of scanned PDFs, legacy-font Bangla/mojibake, and question banks

Usage:
  uv run python scripts/select_books.py --track all --limit 15
  uv run python scripts/select_books.py --track exam --limit 10 --json
  uv run python scripts/select_books.py --track foundations --limit 15 --out data/book_batch.json
"""

from __future__ import annotations

import argparse
import json
import re
import zipfile
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import pypdfium2 as pdfium
from bs4 import BeautifulSoup

from rag_manager.catalog import BookCatalogService
from rag_manager.clusters import classify_book_cluster, parse_cluster_filter
from rag_manager.config import RagConfig
from rag_manager.connectors.books import _epub_spine_paths
from rag_manager.graph import is_mojibake_text
from rag_manager.service import RagService

TrackName = Literal[
    "all",
    "fast-epub",
    "foundations",
    "ee-physics",
    "ee-branches",
    "cognition",
    "general",
    "exam",
]

_NON_CONCEPTUAL_RE = re.compile(
    r"\b(?:question\s*bank|test\s*paper|suggestions?|syllabus|program\s*brochure|"
    r"prospectus|shuchipotro|course\s*calendar|course\s*list|courselist|mcqs?|viva|"
    r"solution\s*manual|solutions|answer\s*key|formula\s*sheet|past\s*papers?|model\s*test)\b",
    re.IGNORECASE,
)
_ELEMENTARY_RE = re.compile(
    r"\b(?:for\s*kids|children|ks[123]|grade\s*[1-8]\b|class\s*[1-8]\b|elementary)\b",
    re.IGNORECASE,
)
_ADVANCED_RE = re.compile(
    r"\b(?:graduate|phd|monograph|quantum\s+field\s+theory|solid\s+state\s+physics|"
    r"rf\s+engineering|vlsi|advanced\s+electrodynamics|applied\s+electromagnetics|"
    r"power\s+system\s+analysis|power\s+generation,\s+operation\s+and\s+control|"
    r"engineering\s+electrodynamics|high\s+voltage|semiconductor\s+(?:device\s+)?physics|"
    r"modern\s+control\s+systems|control\s+systems\s+engineering|radar\s+handbook|"
    r"converters,\s+applications,\s+and\s+design|protective\s+relaying|"
    r"verilog|8086|arm\s+cortex|jackson|peskin|handbook)\b",
    re.IGNORECASE,
)
_FOUNDATION_SERIES_RE = re.compile(
    r"\b(?:demystified|self[\s\-]*teaching|schaum|head\s*first|for\s*dummies|"
    r"cartoon\s*guide|manga\s*guide|no\s*bullshit|student'?s\s*guide|made\s*simple|"
    r"for\s*complete\s*idiots|30[\-\s]*second)\b",
    re.IGNORECASE,
)
_FOUNDATION_SUBFOLDERS = frozenset(
    {
        "basic physics",
        "comprehensive physics",
        "things explained physics",
        "basic maths",
        "algebra",
        "calculus",
        "statistics and probability",
        "basic computer science",
        "programming basics",
        "python programming",
        "general chemistry",
    }
)
_EE_SUBFOLDERS = frozenset(
    {
        "electronics",
        "electromagnetism",
        "electromagnetism/802 electromagnetism mit",
        "power system",
        "digital",
        "circuits",
    }
)
_EXAM_RE = re.compile(
    r"\b(?:a[\s\-]*level|as\s+and\s+a\s+level|igcse|o[\s\-]*level|ap\s+physics|"
    r"ib\s+physics|hsc|ssc|admission|buet|ckruet|chhaya)\b",
    re.IGNORECASE,
)
_NOISY_NON_STEM_SUB_RE = re.compile(
    r"(?:^|/)(?:forex(?:/.*)?|retina\s+english\s+qb|english\s+qbank|"
    r"english\s+apex\s+pdf\s+book|politics\s+articles,webpdf|"
    r"hamidur\s+rahman\s+commission\s+report|qna\s*,\s*fatwa\s+pdfs|wanted!.*)$",
    re.IGNORECASE,
)
_SKIP_DEFAULT_DOMAINS = frozenset({"Fiction", "Miscellaneous", "MoonReader"})
_COGNITION_DOMAINS = frozenset(
    {"Thinking", "Learning", "iCanStudy", "Human Behaviour & Interaction", "Improving Myself"}
)
_GENERAL_STUDY_DOMAINS = frozenset(
    {"Politics", "Money", "Business", "Islam", "General Knowledge", "Metapedia", "Bangla"}
)
_EE_BRANCH_MAP: dict[str, tuple[str, ...]] = {
    "circuit-analysis": ("Circuit Analysis",),
    "electrical-machines": ("Electrical Machines",),
    "power-system-protection": ("Power System",),
    "renewable-power": ("Power System/Renewable Energy",),
    "communication-signals": ("Communication Engineering", "Signal and System"),
    "digital-electronics": ("Electronics/Digital Electronics",),
    "power-electronics": ("Electronics/Power Electronics",),
    "analog-electronics": ("Electronics",),
    "control-systems": ("Automation and Process Control",),
    "instrumentation": ("Measurement and Instrumentation",),
    "electromagnetism": ("Electromagnetism",),
    "embedded-systems": ("Computer and Embedded Systems",),
}

_BEGINNER_HINT_RE = re.compile(
    r"\b(?:complete\s+idiots|demystified|for\s+inventors|basics?|principles?|"
    r"fundamentals?|introduct(?:ion|ory)|primer|101|getting\s+started|"
    r"diagnose\s+and\s+fix|protection|transmission\s+and\s+distribution|"
    r"power\s+plant|telecomm?|arduino)\b",
    re.IGNORECASE,
)


_NORM_TITLE_RE = re.compile(r"[^a-z0-9]+")


def _classify_ee_branch(subfolder: str) -> str | None:
    for branch, subs in _EE_BRANCH_MAP.items():
        if subfolder in subs:
            return branch
    return None


def _normalize_title(value: str) -> str:
    cleaned = re.sub(r"\([^)]*\)|\[[^\]]*\]", " ", value.lower())
    cleaned = re.sub(
        r"\b(?:\d+(?:st|nd|rd|th)\s+edition|edition\s+\d+|vol\.?\s*\d+)\b",
        " ",
        cleaned,
    )
    return _NORM_TITLE_RE.sub(" ", cleaned).strip()


def _classify_track(book: dict[str, Any]) -> str:
    domain = str(book.get("domain") or "").strip()
    sub = str(book.get("subfolder") or "").strip().lower()
    title = str(book.get("title") or "").strip()
    fmt = str(book.get("format") or "").upper()

    if (
        _EXAM_RE.search(title)
        or _EXAM_RE.search(sub)
        or domain in {"Admission", "10 Minute School"}
    ):
        return "exam"
    if fmt == "EPUB" and domain in {
        "A Very Short Introduction",
        "Thinking",
        "Learning",
        "iCanStudy",
    }:
        return "fast-epub"
    if domain in _COGNITION_DOMAINS:
        return "cognition"
    if _FOUNDATION_SERIES_RE.search(title) or sub in _FOUNDATION_SUBFOLDERS:
        return "foundations"
    if domain in {"Electrical Engineering", "Physics"} and (
        sub in _EE_SUBFOLDERS or sub in _FOUNDATION_SUBFOLDERS or not sub
    ):
        return "ee-physics"
    if domain in {"Mathematics", "Computer Science", "Chemistry", "English", "Health"}:
        return "foundations"
    if domain in _GENERAL_STUDY_DOMAINS or domain == "A Very Short Introduction":
        return "general"
    return "other"


def _has_garbled_unicode(sample: str) -> bool:
    if not sample:
        return True
    total = len(sample)
    pua_or_ctrl = sum(
        1 for ch in sample if ("\ue000" <= ch <= "\uf8ff") or (ord(ch) < 32 and ch not in "\n\r\t")
    )
    if (pua_or_ctrl / total) > 0.015:
        return True
    # Legacy ANSI/SutonnyMJ Bangla puts Latin-1 supplement glyphs where Unicode Bangla belongs.
    latin1_ext = sum(1 for ch in sample if 0x00C0 <= ord(ch) <= 0x00FF)
    bangla = sum(1 for ch in sample if "\u0980" <= ch <= "\u09ff")
    return bool(bangla == 0 and (latin1_ext / total) > 0.06)


def _probe_text_layer(
    file_path: Path,
    fmt: str,
    *,
    min_chars_per_sample: int = 300,
    min_pages: int = 12,
    max_pages: int = 650,
) -> tuple[bool, str, dict[str, Any]]:
    """Sample interior pages/sections to verify clean Unicode text before embedding."""
    if not file_path.is_file():
        return False, "file_missing", {}

    samples: list[str] = []
    meta: dict[str, Any] = {}
    try:
        if fmt == "PDF":
            pdf = pdfium.PdfDocument(str(file_path))
            try:
                total_pages = len(pdf)
                meta["pages"] = total_pages
                if total_pages == 0:
                    return False, "empty_pdf", meta
                if total_pages < min_pages:
                    return False, f"too_few_pages:{total_pages}", meta
                if total_pages > max_pages:
                    return False, f"too_many_pages:{total_pages}", meta
                start = min(8, max(0, total_pages // 10))
                end = max(start + 1, min(total_pages, int(total_pages * 0.90)))
                span = max(1, end - start)
                step = max(1, span // 8)
                indices = list(range(start, end, step))[:8]
                for idx in indices:
                    tp = pdf[idx].get_textpage()
                    txt = (tp.get_text_range() or "").strip()
                    samples.append(txt)
            finally:
                pdf.close()
        elif fmt == "EPUB":
            with zipfile.ZipFile(file_path) as zf:
                spine = _epub_spine_paths(zf)
                meta["spine_sections"] = len(spine)
                if not spine:
                    return False, "empty_epub_spine", meta
                start = min(2, len(spine) // 6)
                end = max(start + 1, len(spine) - min(2, len(spine) // 10))
                step = max(1, (end - start) // 8)
                for inner in spine[start:end:step][:8]:
                    soup = BeautifulSoup(zf.read(inner), "html.parser")
                    txt = " ".join(soup.get_text(" ").split())
                    if txt:
                        samples.append(txt)
        else:
            return False, f"unsupported_format:{fmt}", meta
    except Exception as exc:
        return False, f"probe_error:{type(exc).__name__}", meta

    if not samples:
        return False, "no_text_layer", meta

    avg_chars = sum(len(s) for s in samples) / len(samples)
    meta["avg_sample_chars"] = round(avg_chars, 1)
    if avg_chars < min_chars_per_sample:
        return False, f"low_text_density:{avg_chars:.0f}", meta

    combined = " ".join(s[:1200] for s in samples)
    if _has_garbled_unicode(combined) or is_mojibake_text(combined):
        return False, "mojibake_or_legacy_font", meta

    return True, "ok", meta


def select_candidates(
    *,
    track: TrackName = "all",
    domain: str = "",
    cluster: str = "",
    limit: int = 15,
    per_branch: int = 2,
    per_domain: int = 0,
    max_mb: float = 50.0,
    min_pages: int = 12,
    max_pages: int | None = None,
    allow_question_banks: bool = False,
    allow_noisy_subfolders: bool = False,
    dedup_epub: bool = True,
    include_scanned: bool = False,
    books_root: Path | None = None,
) -> dict[str, Any]:
    """Scan E:\\Books catalog, apply selection & quality gates, and return shortlist."""
    effective_max_pages = (
        max_pages if max_pages is not None else (800 if track == "ee-branches" else 650)
    )
    allowed_clusters = parse_cluster_filter(cluster or None)
    svc = RagService(RagConfig.from_environment())
    try:
        cat = BookCatalogService(
            books_root if books_root is not None else svc.config.books_root,
            svc.store,
            database_manager_dir=svc.config.database_manager_dir,
        )
        raw_entries = cat._load_raw_entries()
        indexed_by_path = svc.store.get_indexed_books_by_path()
    finally:
        svc.close()

    indexed_titles = {
        _normalize_title(str(rec.get("title") or "")) for rec in indexed_by_path.values()
    }

    # Build EPUB title set for Strict EPUB-First Deduplication
    epub_titles: set[str] = set()
    if dedup_epub:
        for entry in raw_entries:
            if str(entry.get("format") or "").upper() == "EPUB":
                title = str(entry.get("title") or Path(str(entry.get("path", ""))).stem)
                epub_titles.add(_normalize_title(title))

    rejections: Counter[str] = Counter()
    rejected_samples: list[dict[str, str]] = []
    pool: list[dict[str, Any]] = []

    domain_needles = [d.strip().lower() for d in domain.split(",") if d.strip()]
    for entry in raw_entries:
        fp = str(entry.get("path") or "")
        if not fp or fp.lower() in indexed_by_path:
            continue
        fmt = str(entry.get("format") or "").upper()
        if fmt not in ("EPUB", "PDF"):
            continue
        entry_domain = str(entry.get("domain") or "Other")
        if domain_needles and not any(n in entry_domain.lower() for n in domain_needles):
            continue

        title = str(entry.get("title") or Path(fp).stem)
        sub = str(entry.get("subfolder") or "")
        sub_clean = "" if sub == "." else sub
        norm_title = _normalize_title(title)
        entry_cluster = classify_book_cluster(domain=entry_domain, subfolder=sub_clean, title=title)
        if allowed_clusters is not None and entry_cluster not in allowed_clusters:
            continue

        def _reject(
            reason: str, *, book_title: str = title, book_domain: str = entry_domain
        ) -> None:
            rejections[reason] += 1
            if len(rejected_samples) < 25:
                rejected_samples.append(
                    {"title": book_title, "domain": book_domain, "reason": reason}
                )

        if not domain_needles and entry_domain in _SKIP_DEFAULT_DOMAINS:
            _reject("non_study_default_domain")
            continue
        if norm_title in indexed_titles:
            _reject("duplicate_already_indexed")
            continue
        if dedup_epub and fmt == "PDF" and norm_title in epub_titles:
            _reject("duplicate_pdf_prefer_epub")
            continue
        if _ELEMENTARY_RE.search(title) or _ELEMENTARY_RE.search(sub_clean):
            _reject("below_grade10")
            continue
        if _ADVANCED_RE.search(title) or _ADVANCED_RE.search(sub_clean):
            _reject("above_first_year")
            continue
        if not allow_question_banks and _NON_CONCEPTUAL_RE.search(title):
            _reject("non_conceptual_exam_file")
            continue
        if not allow_noisy_subfolders and sub_clean and _NOISY_NON_STEM_SUB_RE.search(sub_clean):
            _reject("non_conceptual_subfolder")
            continue

        size_bytes = int(entry.get("size_bytes") or 0)
        size_mb = size_bytes / (1024 * 1024)
        if size_mb > max_mb:
            _reject("exceeds_max_mb")
            continue

        ee_branch = (
            _classify_ee_branch(sub_clean) if entry_domain == "Electrical Engineering" else None
        )
        if track == "ee-branches":
            if ee_branch is None:
                continue
            b_track = ee_branch
        else:
            b_track = _classify_track(
                {"domain": entry_domain, "subfolder": sub_clean, "title": title, "format": fmt}
            )
            explicit_scope = bool(domain_needles or allowed_clusters is not None)
            if track == "cognition":
                if entry_cluster != "cognition":
                    continue
            elif track == "general":
                if entry_cluster != "general" and entry_domain not in _GENERAL_STUDY_DOMAINS:
                    continue
            elif (track != "all" and b_track != track) or (
                track == "all" and b_track == "other" and not explicit_scope
            ):
                continue

        pool.append(
            {
                "title": title,
                "norm_title": norm_title,
                "domain": entry_domain,
                "cluster": entry_cluster,
                "subfolder": sub_clean,
                "format": fmt,
                "size_mb": round(size_mb, 2),
                "file_path": fp,
                "track": b_track,
                "ee_branch": ee_branch,
            }
        )

    track_rank = {
        "fast-epub": 0,
        "cognition": 1,
        "foundations": 2,
        "ee-physics": 3,
        "general": 4,
        "exam": 5,
    }
    pool.sort(
        key=lambda b: (
            track_rank.get(b["track"], 9),
            0 if b["format"] == "EPUB" else 1,
            0 if _BEGINNER_HINT_RE.search(b["title"]) else 1,
            0 if _FOUNDATION_SERIES_RE.search(b["title"]) else 1,
            b["size_mb"],
            b["title"].lower(),
        )
    )

    selected: list[dict[str, Any]] = []
    seen_titles: set[str] = set()
    branch_counts: Counter[str] = Counter()
    domain_counts: Counter[str] = Counter()
    for cand in pool:
        if len(selected) >= limit:
            break
        if (
            track == "ee-branches"
            and cand["ee_branch"]
            and branch_counts[cand["ee_branch"]] >= per_branch
        ):
            continue
        if per_domain > 0 and domain_counts[cand["domain"]] >= per_domain:
            continue
        if cand["norm_title"] in seen_titles:
            rejections["duplicate_in_batch"] += 1
            continue
        ok, reason, meta = _probe_text_layer(
            Path(cand["file_path"]),
            cand["format"],
            min_pages=min_pages,
            max_pages=effective_max_pages,
        )
        is_scanned_candidate = reason == "no_text_layer" or reason.startswith("low_text_density:")
        if not ok and not (include_scanned and cand["format"] == "PDF" and is_scanned_candidate):
            rejections[reason] += 1
            if len(rejected_samples) < 25:
                rejected_samples.append(
                    {"title": cand["title"], "domain": cand["domain"], "reason": reason}
                )
            continue
        seen_titles.add(cand["norm_title"])
        domain_counts[cand["domain"]] += 1
        if cand["ee_branch"]:
            branch_counts[cand["ee_branch"]] += 1
        selected.append(
            {
                "title": cand["title"],
                "domain": cand["domain"],
                "cluster": cand["cluster"],
                "subfolder": cand["subfolder"],
                "track": cand["track"],
                "format": cand["format"],
                "size_mb": cand["size_mb"],
                "file_path": cand["file_path"],
                "ocr_recommended": not ok,
                **({"probe_reason": reason} if not ok else {}),
                **meta,
            }
        )

    return {
        "ok": True,
        "generated_at": datetime.now(UTC).isoformat(),
        "track": track,
        "cluster_filter": cluster or None,
        "domain_filter": domain or None,
        "limit": limit,
        "selected_count": len(selected),
        "selected": selected,
        "rejection_counts": dict(rejections),
        "rejected_samples": rejected_samples,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Shortlist and pre-check E:\\Books for Stage 0.")
    parser.add_argument(
        "--track",
        choices=(
            "all",
            "fast-epub",
            "foundations",
            "ee-physics",
            "ee-branches",
            "cognition",
            "general",
            "exam",
        ),
        default="all",
    )
    parser.add_argument(
        "--cluster",
        default="",
        help="Optional topic cluster filter: academic, cognition, general, or comma list.",
    )
    parser.add_argument(
        "--domain",
        default="",
        help="Optional comma-separated domain filter (e.g. Physics,Thinking).",
    )
    parser.add_argument("--limit", type=int, default=15)
    parser.add_argument(
        "--per-branch",
        type=int,
        default=2,
        help="Max books per EE branch when --track ee-branches is selected.",
    )
    parser.add_argument(
        "--per-domain",
        type=int,
        default=0,
        help="Optional max books per catalog domain (0 = unlimited).",
    )
    parser.add_argument("--max-mb", type=float, default=50.0)
    parser.add_argument("--min-pages", type=int, default=12)
    parser.add_argument("--max-pages", type=int, default=None)
    parser.add_argument("--allow-question-banks", action="store_true")
    parser.add_argument("--allow-noisy-subfolders", action="store_true")
    parser.add_argument("--no-dedup-epub", action="store_true")
    parser.add_argument(
        "--include-scanned",
        action="store_true",
        help="Include scanned/no-text PDFs flagged ocr_recommended=true for --ocr-scanned runs.",
    )
    parser.add_argument(
        "--out", default="", help="Write JSON manifest (e.g. data/book_batch.json)."
    )
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args()

    result = select_candidates(
        track=args.track,
        domain=args.domain,
        cluster=args.cluster,
        limit=max(1, args.limit),
        per_branch=max(1, args.per_branch),
        per_domain=max(0, args.per_domain),
        max_mb=args.max_mb,
        min_pages=max(1, args.min_pages),
        max_pages=args.max_pages,
        allow_question_banks=args.allow_question_banks,
        allow_noisy_subfolders=args.allow_noisy_subfolders,
        dedup_epub=not args.no_dedup_epub,
        include_scanned=args.include_scanned,
    )

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )

    if args.as_json:
        print(json.dumps(result, ensure_ascii=False))
    else:
        print(
            f"Selected {result['selected_count']}/{result['limit']} books "
            f"(track={result['track']}, rejections={sum(result['rejection_counts'].values())})"
        )
        for idx, b in enumerate(result["selected"], 1):
            print(
                f"  {idx:2d}. [{b['cluster']}|{b['track']}|{b['format']}|{b['size_mb']}MB] "
                f"{b['title']} ({b['domain']})"
            )
        if result["rejection_counts"]:
            print("Rejections:", result["rejection_counts"])
        if args.out:
            print(f"Manifest saved: {args.out}")
            print(f"Next: uv run python scripts/embed_batch.py --manifest {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
