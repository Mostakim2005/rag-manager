"""Alexandria Library catalog reader joined live against SQLite index state."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

from rag_manager.db import IndexStore

SUPPORTED_BOOK_FORMATS = frozenset({"PDF", "EPUB"})


class BookCatalogService:
    """Joins E:\\Books\\catalogs\\catalog_index.json with indexed SQLite artifacts."""

    def __init__(self, books_root: Path | None, store: IndexStore) -> None:
        self.books_root = books_root
        self.store = store
        self._lock = threading.Lock()
        self._cached_stamp: tuple[int, int] | None = None
        self._cached_entries: list[dict[str, Any]] = []

    @property
    def catalog_path(self) -> Path | None:
        """Return expected catalog_index.json path if books_root is configured."""
        if self.books_root is None:
            return None
        return self.books_root / "catalogs" / "catalog_index.json"

    def _load_raw_entries(self) -> list[dict[str, Any]]:
        path = self.catalog_path
        if path is None or not path.is_file():
            return []
        st = path.stat()
        stamp = (st.st_mtime_ns, st.st_size)
        with self._lock:
            if self._cached_stamp == stamp:
                return self._cached_entries
            raw = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(raw, list):
                return []
            entries = [
                item
                for item in raw
                if isinstance(item, dict)
                and str(item.get("format", "")).upper() in SUPPORTED_BOOK_FORMATS
            ]
            self._cached_entries = entries
            self._cached_stamp = stamp
            return entries

    def query(
        self,
        *,
        q: str = "",
        domain: str = "",
        fmt: str = "",
        status: str = "all",
        limit: int = 80,
        offset: int = 0,
    ) -> dict[str, Any]:
        """Return filtered catalog books joined with SQLite embed status and domain stats."""
        raw_entries = self._load_raw_entries()
        indexed_by_path = self.store.get_indexed_books_by_path()

        needle = q.strip().lower()
        domain_filter = domain.strip()
        fmt_filter = fmt.strip().upper()
        status_filter = status.strip().lower()

        counts_by_status = {"embedded": 0, "not_embedded": 0, "modified": 0}
        domain_counts: dict[str, dict[str, Any]] = {}
        joined: list[dict[str, Any]] = []

        for entry in raw_entries:
            file_path = str(entry.get("path", ""))
            entry_fmt = str(entry.get("format", "")).upper()
            entry_domain = str(entry.get("domain", "Other"))
            title = str(entry.get("title") or Path(file_path).stem)
            author = str(entry.get("author") or "Unknown")

            rec = indexed_by_path.get(file_path.lower())
            embed_status = "not_embedded"
            chunk_count = 0
            xref_id: str | None = None
            updated_at: str | None = None
            if rec is not None:
                chunk_count = int(rec["chunk_count"])
                xref_id = str(rec["xref_id"])
                updated_at = str(rec["updated_at"])
                meta = rec.get("metadata", {})
                recorded_size = meta.get("file_size") if isinstance(meta, dict) else None
                catalog_size = entry.get("size_bytes")
                if (
                    isinstance(recorded_size, int)
                    and isinstance(catalog_size, int)
                    and recorded_size != catalog_size
                ):
                    embed_status = "modified"
                else:
                    embed_status = "embedded"

            counts_by_status[embed_status] += 1
            dom_stat = domain_counts.setdefault(
                entry_domain,
                {"domain": entry_domain, "total": 0, "embedded": 0},
            )
            dom_stat["total"] += 1
            if embed_status in ("embedded", "modified"):
                dom_stat["embedded"] += 1

            if domain_filter and entry_domain != domain_filter:
                continue
            if fmt_filter and fmt_filter != "ALL" and entry_fmt != fmt_filter:
                continue
            if status_filter and status_filter != "all" and embed_status != status_filter:
                continue
            if needle and not (
                needle in title.lower()
                or needle in author.lower()
                or needle in str(entry.get("subfolder", "")).lower()
                or needle in entry_domain.lower()
            ):
                continue

            joined.append(
                {
                    "title": title,
                    "author": author,
                    "domain": entry_domain,
                    "subfolder": str(entry.get("subfolder", "")),
                    "format": entry_fmt,
                    "size_bytes": int(entry.get("size_bytes") or 0),
                    "size_str": str(entry.get("size_str", "")),
                    "file_path": file_path,
                    "relative_path": str(entry.get("relative_path", "")),
                    "embed_status": embed_status,
                    "chunk_count": chunk_count,
                    "xref_id": xref_id,
                    "updated_at": updated_at,
                }
            )

        total_matched = len(joined)
        page_items = joined[offset : offset + max(1, min(limit, 250))]
        domains_sorted = sorted(domain_counts.values(), key=lambda d: str(d["domain"]).lower())

        return {
            "ok": True,
            "catalog_available": bool(raw_entries),
            "catalog_path": str(self.catalog_path) if self.catalog_path else None,
            "summary": {
                "total_books": len(raw_entries),
                **counts_by_status,
            },
            "domains": domains_sorted,
            "total_matched": total_matched,
            "offset": offset,
            "limit": limit,
            "books": page_items,
        }
