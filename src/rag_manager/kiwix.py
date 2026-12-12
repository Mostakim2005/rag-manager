"""On-demand Kiwix .zim archive reader, search, and downloader (zero vector bloat)."""

from __future__ import annotations

import gc
import os
import re
from pathlib import Path
from typing import Any

import httpx
import libzim
from bs4 import BeautifulSoup

DEFAULT_KIWIX_DIR = Path(os.environ.get("RAG_MANAGER_KIWIX_DIR") or r"E:\Books\_kiwix")

KIWIX_PACKS: dict[str, dict[str, str]] = {
    "physics_wiki": {
        "title": "Wikipedia Physics (English, no-pic)",
        "base_url": "https://download.kiwix.org/zim/wikipedia/",
        "pattern": r'href="(wikipedia_en_physics_nopic_\d{4}-\d{2}\.zim)"',
        "approx_size": "~306 MB",
    },
    "chemistry_wiki": {
        "title": "Wikipedia Chemistry (English, no-pic)",
        "base_url": "https://download.kiwix.org/zim/wikipedia/",
        "pattern": r'href="(wikipedia_en_chemistry_nopic_\d{4}-\d{2}\.zim)"',
        "approx_size": "~132 MB",
    },
    "math_wiki": {
        "title": "Wikipedia Mathematics (English, no-pic)",
        "base_url": "https://download.kiwix.org/zim/wikipedia/",
        "pattern": r'href="(wikipedia_en_mathematics_nopic_\d{4}-\d{2}\.zim)"',
        "approx_size": "~349 MB",
    },
    "chemistry_se": {
        "title": "Chemistry Stack Exchange (English, all)",
        "base_url": "https://download.kiwix.org/zim/stack_exchange/",
        "pattern": r'href="(chemistry\.stackexchange\.com_en_all_\d{4}-\d{2}\.zim)"',
        "approx_size": "~401 MB",
    },
    "physics_se": {
        "title": "Physics Stack Exchange (English, all)",
        "base_url": "https://download.kiwix.org/zim/stack_exchange/",
        "pattern": r'href="(physics\.stackexchange\.com_en_all_\d{4}-\d{2}\.zim)"',
        "approx_size": "~1.7 GB",
    },
    "electronics_se": {
        "title": "Electrical Engineering Stack Exchange (English, all)",
        "base_url": "https://download.kiwix.org/zim/stack_exchange/",
        "pattern": r'href="(electronics\.stackexchange\.com_en_all_\d{4}-\d{2}\.zim)"',
        "approx_size": "~4.0 GB",
    },
}


def resolve_kiwix_dir(kiwix_dir: Path | None = None) -> Path:
    """Resolve the local directory holding Kiwix .zim archives."""
    if kiwix_dir is not None:
        return kiwix_dir
    env_dir = os.environ.get("RAG_MANAGER_KIWIX_DIR", "").strip()
    return Path(env_dir) if env_dir else DEFAULT_KIWIX_DIR


def _html_to_text(raw_html: str) -> str:
    soup = BeautifulSoup(raw_html, "html.parser")
    for tag in soup(["script", "style", "nav", "noscript"]):
        tag.decompose()
    lines = [line.strip() for line in soup.get_text("\n").splitlines()]
    return "\n".join(line for line in lines if line)


def _read_entry_text(archive: Any, entry: Any, max_chars: int = 800) -> tuple[str, str, str]:
    resolved = entry.get_redirect_entry() if getattr(entry, "is_redirect", False) else entry
    item = resolved.get_item()
    mimetype = str(getattr(item, "mimetype", "") or "")
    raw_bytes = bytes(item.content)
    text = raw_bytes.decode("utf-8", errors="replace")
    if "html" in mimetype.lower() or "<html" in text[:256].lower():
        text = _html_to_text(text)
    if max_chars > 0 and len(text) > max_chars:
        text = text[:max_chars].rstrip() + "..."
    return str(resolved.path), str(resolved.title or resolved.path), text


def list_local_zims(kiwix_dir: Path | None = None) -> list[dict[str, Any]]:
    """List installed .zim archives without loading their contents into memory."""
    root = resolve_kiwix_dir(kiwix_dir)
    if not root.is_dir():
        return []
    rows: list[dict[str, Any]] = []
    for zpath in sorted(root.glob("*.zim")):
        stat = zpath.stat()
        rows.append(
            {
                "name": zpath.name,
                "stem": zpath.stem,
                "path": str(zpath),
                "size_mb": round(stat.st_size / (1024 * 1024), 2),
            }
        )
    return rows


def search_zims(
    query: str,
    *,
    archive_filter: str | None = None,
    limit: int = 8,
    snippet_chars: int = 400,
    kiwix_dir: Path | None = None,
) -> dict[str, Any]:
    """Search local Kiwix .zim archives on demand (full-text + title suggestions)."""
    cleaned = query.strip()
    if not cleaned:
        raise ValueError("Kiwix search query must be non-empty.")
    if limit < 1 or limit > 30:
        raise ValueError("limit must be between 1 and 30.")

    root = resolve_kiwix_dir(kiwix_dir)
    if not root.is_dir():
        return {
            "query": cleaned,
            "kiwix_dir": str(root),
            "archives_searched": 0,
            "hits": [],
            "hint": "No Kiwix .zim directory found yet. Run `rag-manager kiwix download <pack>`.",
        }

    zim_files = sorted(root.glob("*.zim"))
    if archive_filter and archive_filter.strip():
        needle = archive_filter.strip().lower()
        zim_files = [z for z in zim_files if needle in z.name.lower()]

    hits: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, str]] = set()
    searched = 0

    for zpath in zim_files:
        if len(hits) >= limit:
            break
        archive = libzim.Archive(zpath)
        searched += 1
        try:
            searcher = libzim.Searcher(archive)
            search = searcher.search(libzim.Query(cleaned))
            per_archive = max(1, limit - len(hits))
            paths = list(search.get_results(0, per_archive))
            del search, searcher

            if len(paths) < per_archive:
                sug_searcher = libzim.SuggestionSearcher(archive)
                sug = sug_searcher.suggest(cleaned)
                for spath in sug.get_results(0, per_archive - len(paths)):
                    if spath not in paths:
                        paths.append(spath)
                del sug, sug_searcher

            for entry_path in paths:
                if len(hits) >= limit:
                    break
                entry = archive.get_entry_by_path(entry_path)
                rpath, rtitle, snippet = _read_entry_text(archive, entry, max_chars=snippet_chars)
                del entry
                key = (zpath.name, rpath)
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                hits.append(
                    {
                        "archive": zpath.name,
                        "path": rpath,
                        "title": rtitle,
                        "snippet": snippet,
                    }
                )
        finally:
            del archive
            gc.collect()

    return {
        "query": cleaned,
        "kiwix_dir": str(root),
        "archives_searched": searched,
        "count": len(hits),
        "hits": hits,
    }


def read_zim_article(
    archive_name: str,
    entry_path: str,
    *,
    max_chars: int = 12000,
    kiwix_dir: Path | None = None,
) -> dict[str, Any]:
    """Read a full article from a specific local .zim archive as clean text."""
    clean_name = Path(archive_name.strip()).name
    if not clean_name or clean_name != archive_name.strip():
        raise ValueError("archive_name must be a bare .zim filename (no directory traversal).")
    clean_entry = entry_path.strip().lstrip("/")
    if not clean_entry:
        raise ValueError("entry_path must be non-empty.")

    root = resolve_kiwix_dir(kiwix_dir)
    zpath = (root / clean_name).resolve()
    if zpath.parent != root.resolve() or not zpath.is_file():
        raise FileNotFoundError(f"Archive not found: {clean_name}")

    archive = libzim.Archive(zpath)
    try:
        entry = archive.get_entry_by_path(clean_entry)
        rpath, rtitle, text = _read_entry_text(archive, entry, max_chars=max_chars)
        del entry
        return {
            "archive": zpath.name,
            "path": rpath,
            "title": rtitle,
            "text": text,
        }
    finally:
        del archive
        gc.collect()


def resolve_latest_pack_url(pack_id: str, client: httpx.Client | None = None) -> tuple[str, str]:
    """Resolve the latest .zim filename and download URL for a curated pack."""
    if pack_id not in KIWIX_PACKS:
        raise ValueError(f"Unknown Kiwix pack {pack_id!r}. Valid: {', '.join(sorted(KIWIX_PACKS))}")
    spec = KIWIX_PACKS[pack_id]
    owns_client = client is None
    http = client or httpx.Client(timeout=30.0, follow_redirects=True)
    try:
        resp = http.get(spec["base_url"], headers={"User-Agent": "rag-manager/0.1"})
        resp.raise_for_status()
        matches = sorted(set(re.findall(spec["pattern"], resp.text, flags=re.IGNORECASE)))
        if not matches:
            raise RuntimeError(f"No matching .zim found at {spec['base_url']} for {pack_id}")
        latest = matches[-1]
        return latest, f"{spec['base_url']}{latest}"
    finally:
        if owns_client:
            http.close()


def download_kiwix_pack(
    pack_id: str,
    *,
    kiwix_dir: Path | None = None,
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Download a curated Kiwix .zim archive atomically into the Kiwix folder."""
    root = resolve_kiwix_dir(kiwix_dir)
    root.mkdir(parents=True, exist_ok=True)
    filename, url = resolve_latest_pack_url(pack_id, client=client)
    dest = root / filename
    if dest.is_file() and dest.stat().st_size > 0:
        return {
            "pack_id": pack_id,
            "status": "already_exists",
            "path": str(dest),
            "size_mb": round(dest.stat().st_size / (1024 * 1024), 2),
        }

    tmp = root / f"{filename}.part"
    owns_client = client is None
    http = client or httpx.Client(timeout=120.0, follow_redirects=True)
    try:
        with http.stream("GET", url, headers={"User-Agent": "rag-manager/0.1"}) as resp:
            resp.raise_for_status()
            with tmp.open("wb") as fh:
                for chunk in resp.iter_bytes(chunk_size=1024 * 256):
                    fh.write(chunk)
        tmp.replace(dest)
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise
    finally:
        if owns_client:
            http.close()

    return {
        "pack_id": pack_id,
        "status": "downloaded",
        "url": url,
        "path": str(dest),
        "size_mb": round(dest.stat().st_size / (1024 * 1024), 2),
    }
