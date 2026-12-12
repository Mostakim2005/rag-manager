"""Topic-cluster taxonomy and domain inference for isolation with cross-cluster recall."""

from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

ClusterName = Literal["academic", "cognition", "general", "islamic"]

CLUSTER_NAMES: tuple[ClusterName, ...] = ("academic", "cognition", "general", "islamic")

CLUSTER_LABELS: dict[ClusterName, str] = {
    "academic": "Academic (STEM, Coding, English, Bio/Health)",
    "cognition": "Cognition & Growth (Thinking, Learning, Behaviour, Self)",
    "general": "General & Society (Politics, Money, Business, World)",
    "islamic": "Islamic & Arabic (Quran, Tafsir, Hadith, Fiqh, Lexicons, Seerah)",
}

DOMAIN_TO_CLUSTER: dict[str, ClusterName] = {
    # 1. Academic / STEM / Exam Foundations
    "Physics": "academic",
    "Mathematics": "academic",
    "Electrical Engineering": "academic",
    "Chemistry": "academic",
    "Computer Science": "academic",
    "English": "academic",
    "Health": "academic",
    "Admission": "academic",
    "10 Minute School": "academic",
    # 2. Thinking, Learning, Behaviour & Self-Improvement
    "Thinking": "cognition",
    "Learning": "cognition",
    "iCanStudy": "cognition",
    "Human Behaviour & Interaction": "cognition",
    "Improving Myself": "cognition",
    # 3. General / Society / Finance / World
    "Politics": "general",
    "Money": "general",
    "Business": "general",
    "General Knowledge": "general",
    "Metapedia": "general",
    "Bangla": "general",
    "Fiction": "general",
    "Miscellaneous": "general",
    "MoonReader": "general",
    # 4. Islamic & Arabic Studies
    "Islam": "islamic",
    "Quran": "islamic",
    "Tafsir": "islamic",
    "Hadith": "islamic",
    "Dua": "islamic",
    "Fiqh": "islamic",
    "Fatwa": "islamic",
    "Seerah": "islamic",
    "Islamic History": "islamic",
    "Islamic Politics": "islamic",
    "Arabic Lexicon": "islamic",
}

_DOMAIN_LOWER_MAP: dict[str, str] = {k.lower(): k for k in DOMAIN_TO_CLUSTER}

_CLUSTER_ALIASES: dict[str, ClusterName] = {
    "academic": "academic",
    "stem": "academic",
    "cognition": "cognition",
    "cognitive": "cognition",
    "meta": "cognition",
    "mind": "cognition",
    "learning": "cognition",
    "general": "general",
    "world": "general",
    "society": "general",
    "other": "general",
    "islamic": "islamic",
    "islam": "islamic",
    "deen": "islamic",
    "quran": "islamic",
    "hadith": "islamic",
    "fiqh": "islamic",
}

_VSI_ACADEMIC_RE = re.compile(
    r"\b(?:physics|quantum|relativity|thermodynamics|magnetism|optics|mathematics|calculus|"
    r"algebra|geometry|probability|statistics|numbers|infinity|chemistry|molecules|elements|"
    r"biology|genetics|evolution|cell|neuroscience|brain|anatomy|astronomy|cosmology|"
    r"engineering|computer|computing|algorithms?|information|earth|geology|climate|"
    r"linguistics|language)\b",
    re.IGNORECASE,
)

_VSI_COGNITION_RE = re.compile(
    r"\b(?:thinking|logic|reasoning|philosophy|psychology|consciousness|memory|perception|"
    r"intelligence|learning|knowledge|epistemology|ethics|existentialism|stoicism|meaning)\b",
    re.IGNORECASE,
)

_VSI_ISLAMIC_RE = re.compile(
    r"\b(?:islam|islamic|quran|qur'an|muhammad|prophetic|shariah|sharia|hadith|sufism)\b",
    re.IGNORECASE,
)

_PENTAGRAM_ISLAMIC_RE = re.compile(
    r"\b(?:islam|islamic|quran|qur'an|tafsir|tafseer|hadith|sunnah|fiqh|fatwa|dua|duas|"
    r"azkar|adhkar|seerah|sirah|aqeedah|aqidah|shariah|sharia|siyasa|arabic[\s\-_]*lexicon|"
    r"hisn[\s\-_]*(?:al[\s\-_]*)?muslim)\b",
    re.IGNORECASE,
)

_PENTAGRAM_ACADEMIC_RE = re.compile(
    r"\b(?:physics|math|mathematics|calculus|algebra|ee|electrical|circuit|electronics|"
    r"electromagnet|power|signal|control|chemistry|biology|cs|coding|programming|python|"
    r"english|grammar|stem|hsc|a[\s\-]*level|igcse)\b",
    re.IGNORECASE,
)

_PENTAGRAM_COGNITION_RE = re.compile(
    r"\b(?:thinking|learning|icanstudy|cognition|cognitive|memory|psychology|habit|"
    r"productivity|behaviour|behavior|mindset|metacognition)\b",
    re.IGNORECASE,
)


def normalize_cluster_name(raw: str) -> ClusterName:
    """Validate and canonicalize a single cluster or alias name."""
    cleaned = raw.strip().lower()
    resolved = _CLUSTER_ALIASES.get(cleaned)
    if resolved is None:
        valid = ", ".join((*CLUSTER_NAMES, "all"))
        raise ValueError(f"Unknown cluster '{raw}' (expected: {valid})")
    return resolved


def parse_cluster_filter(raw: str | None) -> tuple[ClusterName, ...] | None:
    """Parse ``None`` / ``'all'`` / comma-separated cluster names into canonical tuple."""
    if raw is None:
        return None
    cleaned = raw.strip().lower()
    if not cleaned or cleaned in ("all", "*"):
        return None
    parts = [p.strip() for p in cleaned.split(",") if p.strip()]
    if not parts or any(p in ("all", "*") for p in parts):
        return None
    seen: list[ClusterName] = []
    for part in parts:
        cname = normalize_cluster_name(part)
        if cname not in seen:
            seen.append(cname)
    return tuple(seen) or None


def parse_domain_filter(raw: str | None) -> tuple[str, ...] | None:
    """Parse optional domain filter string into lowercased match tokens."""
    if raw is None:
        return None
    parts = tuple(p.strip().lower() for p in raw.split(",") if p.strip())
    return parts or None


def classify_book_cluster(
    *,
    domain: str = "",
    subfolder: str = "",
    title: str = "",
) -> ClusterName:
    """Classify a catalog book into one of the three macro topic clusters."""
    dom_clean = domain.strip()
    dom_canon = _DOMAIN_LOWER_MAP.get(dom_clean.lower(), dom_clean)
    sub_lower = subfolder.strip().lower()

    if dom_canon == "General Knowledge" and "earth and environmental science" in sub_lower:
        return "academic"

    if dom_canon == "A Very Short Introduction":
        haystack = f"{subfolder} {title}".strip()
        if _VSI_ISLAMIC_RE.search(haystack):
            return "islamic"
        if _VSI_ACADEMIC_RE.search(haystack):
            return "academic"
        if _VSI_COGNITION_RE.search(haystack):
            return "cognition"
        return "general"

    mapped = DOMAIN_TO_CLUSTER.get(dom_canon)
    if mapped is not None:
        return mapped

    # Keyword fallback for uncategorized / nested custom book paths
    haystack = f"{dom_clean} {subfolder} {title}".strip()
    if _PENTAGRAM_ISLAMIC_RE.search(haystack):
        return "islamic"
    if _PENTAGRAM_ACADEMIC_RE.search(haystack):
        return "academic"
    if _PENTAGRAM_COGNITION_RE.search(haystack):
        return "cognition"
    return "general"


def extract_book_domain_parts(
    file_path: Path,
    *,
    books_root: Path | None = None,
) -> tuple[str, str]:
    """Infer ``(domain, subfolder)`` from an ``E:\\Books\\<Domain>\\<Subfolder>\\file`` path."""
    parts = file_path.parts
    rel_parts: tuple[str, ...] = ()

    if books_root is not None:
        try:
            rel_parts = file_path.resolve().relative_to(books_root.resolve()).parts
        except (ValueError, OSError):
            rel_parts = ()

    if not rel_parts:
        for idx, segment in enumerate(parts):
            if segment.lower() == "books" and idx + 1 < len(parts):
                rel_parts = parts[idx + 1 :]
                break

    if not rel_parts or len(rel_parts) <= 1:
        return "", ""

    raw_domain = rel_parts[0]
    domain = _DOMAIN_LOWER_MAP.get(raw_domain.lower(), raw_domain)
    subfolder = "/".join(rel_parts[1:-1]) if len(rel_parts) >= 3 else ""
    return domain, subfolder


def infer_artifact_classification(
    *,
    file_path: Path,
    source_app: str,
    title: str = "",
    xref_id: str = "",
    books_root: Path | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> tuple[str, str, ClusterName]:
    """Resolve canonical ``(domain, subfolder, cluster)`` for any book or Pentagram artifact."""
    meta = dict(metadata or {})
    explicit_domain = str(meta.get("domain") or "").strip()
    explicit_sub = str(meta.get("subfolder") or "").strip()
    explicit_cluster_raw = str(meta.get("cluster") or "").strip()

    fm = meta.get("frontmatter")
    fm_dict: dict[str, Any] = fm if isinstance(fm, dict) else {}

    if not explicit_domain and fm_dict.get("domain"):
        explicit_domain = str(fm_dict["domain"]).strip()
    if not explicit_cluster_raw and fm_dict.get("cluster"):
        explicit_cluster_raw = str(fm_dict["cluster"]).strip()

    if xref_id.startswith("doc:"):
        parts = xref_id.split(":", 2)
        repo_slug = parts[1].strip() if len(parts) >= 2 and parts[1].strip() else "repo"
        resolved_domain = (
            explicit_domain
            if explicit_domain and not explicit_domain.startswith("pentagram:")
            else f"repo-docs:{repo_slug}"
        )
        resolved_sub = explicit_sub or repo_slug
        resolved_cluster: ClusterName = "general"
        if explicit_cluster_raw:
            try:
                resolved_cluster = normalize_cluster_name(explicit_cluster_raw)
            except ValueError:
                resolved_cluster = "general"
        return resolved_domain, resolved_sub, resolved_cluster

    domain = explicit_domain
    subfolder = explicit_sub
    if source_app == "books" and not domain:
        domain, inferred_sub = extract_book_domain_parts(file_path, books_root=books_root)
        if not subfolder:
            subfolder = inferred_sub

    if explicit_cluster_raw:
        try:
            return domain, subfolder, normalize_cluster_name(explicit_cluster_raw)
        except ValueError:
            pass

    if source_app == "books":
        cluster = classify_book_cluster(domain=domain, subfolder=subfolder, title=title)
        return domain or "Other", subfolder, cluster

    # Non-book Pentagram artifacts: inspect frontmatter tags + path hints
    tags_raw = fm_dict.get("tags")
    tags_txt = (
        " ".join(str(t) for t in tags_raw) if isinstance(tags_raw, list) else str(tags_raw or "")
    )
    hint = f"{domain} {subfolder} {tags_txt} {file_path} {title}".strip()
    resolved_domain = domain or f"pentagram:{source_app}"
    if _PENTAGRAM_ISLAMIC_RE.search(hint):
        return resolved_domain, subfolder, "islamic"
    if _PENTAGRAM_ACADEMIC_RE.search(hint):
        return resolved_domain, subfolder, "academic"
    if _PENTAGRAM_COGNITION_RE.search(hint):
        return resolved_domain, subfolder, "cognition"
    return resolved_domain, subfolder, "general"


def describe_clusters() -> list[dict[str, Any]]:
    """Return cluster metadata for API, CLI, and Web UI selectors."""
    by_cluster: dict[ClusterName, list[str]] = {c: [] for c in CLUSTER_NAMES}
    for dom, cname in sorted(DOMAIN_TO_CLUSTER.items()):
        by_cluster[cname].append(dom)
    return [
        {
            "id": cname,
            "label": CLUSTER_LABELS[cname],
            "domains": by_cluster[cname],
        }
        for cname in CLUSTER_NAMES
    ]
