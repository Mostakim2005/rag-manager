"""Alexandria Library catalog reader joined live with Database Manager covers & SQLite state."""

from __future__ import annotations

import hashlib
import io
import json
import mimetypes
import posixpath
import threading
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Any

import pypdfium2 as pdfium
from PIL import Image

from rag_manager.clusters import classify_book_cluster, describe_clusters, parse_cluster_filter
from rag_manager.db import IndexStore
from rag_manager.xref import slugify

SUPPORTED_BOOK_FORMATS = frozenset({"PDF", "EPUB"})


def compute_alexandria_cover_id(entry: dict[str, Any]) -> str:
    """Compute the canonical Database Manager book ID (`alex-<slug>-<sha1[:7]>`) cleanly."""
    basis = str(
        entry.get("relative_path")
        or f"{entry.get('domain')}|{entry.get('title')}|{entry.get('author')}|{entry.get('format')}"
    )
    digest = hashlib.sha1(basis.encode("utf-8")).hexdigest()[:7]
    prefix = slugify(str(entry.get("title") or "vol"), max_len=34)
    return f"alex-{prefix}-{digest}"


def find_epub_cover_member(epub_path: Path) -> str | None:
    """Inspect an EPUB archive and return its cover zip member name if present."""
    if not epub_path.is_file():
        return None
    try:
        with zipfile.ZipFile(epub_path, "r") as zf:
            names = zf.namelist()
            name_map = {n.lower(): n for n in names}

            opf_path = None
            if "meta-inf/container.xml" in name_map:
                try:
                    croot = ET.fromstring(zf.read(name_map["meta-inf/container.xml"]))
                    for elem in croot.iter():
                        if elem.tag.endswith("rootfile") and elem.attrib.get("full-path"):
                            opf_path = elem.attrib["full-path"]
                            break
                except (ET.ParseError, KeyError):
                    opf_path = None

            if opf_path and opf_path.lower() in name_map:
                real_opf = name_map[opf_path.lower()]
                opf_dir = posixpath.dirname(real_opf)
                try:
                    oroot = ET.fromstring(zf.read(real_opf))
                    cover_id = None
                    href_by_id: dict[str, str] = {}
                    for elem in oroot.iter():
                        tag = elem.tag.rsplit("}", 1)[-1]
                        if tag == "meta" and elem.attrib.get("name", "").lower() == "cover":
                            cover_id = elem.attrib.get("content")
                        elif tag == "item":
                            iid = elem.attrib.get("id")
                            href = elem.attrib.get("href")
                            props = (elem.attrib.get("properties") or "").lower()
                            mtype = (elem.attrib.get("media-type") or "").lower()
                            if iid and href:
                                href_by_id[iid] = href
                            if "cover-image" in props and href and mtype.startswith("image/"):
                                cand = (
                                    posixpath.normpath(posixpath.join(opf_dir, href))
                                    if opf_dir
                                    else href
                                )
                                if cand.lower() in name_map:
                                    return name_map[cand.lower()]
                    if cover_id and cover_id in href_by_id:
                        href = href_by_id[cover_id]
                        cand = (
                            posixpath.normpath(posixpath.join(opf_dir, href)) if opf_dir else href
                        )
                        if cand.lower() in name_map:
                            return name_map[cand.lower()]
                except (ET.ParseError, KeyError):
                    pass

            img_exts = (".jpg", ".jpeg", ".png", ".webp")
            imgs = [n for n in names if n.lower().endswith(img_exts)]
            for cand in imgs:
                base = posixpath.basename(cand).lower()
                if "cover" in base or "title" in base:
                    return cand
            return imgs[0] if imgs else None
    except (zipfile.BadZipFile, OSError):
        return None


class BookCatalogService:
    """Joins single E:\\Books\\catalog_index.json with Database Manager covers & SQLite state."""

    def __init__(
        self,
        books_root: Path | None,
        store: IndexStore,
        *,
        database_manager_dir: Path | None = None,
    ) -> None:
        self.books_root = books_root
        self.store = store
        self.database_manager_dir = database_manager_dir
        self._lock = threading.Lock()
        self._cached_stamp: tuple[int, int] | None = None
        self._cached_entries: list[dict[str, Any]] = []
        self._dm_stamp: tuple[int, int] | None = None
        self._dm_epub_members: dict[str, str] = {}
        self._dm_ids_by_path: dict[str, str] = {}
        self._dm_domain_covers: dict[str, str] = {}

    @property
    def catalog_path(self) -> Path | None:
        """Return expected catalog_index.json path if books_root is configured."""
        if self.books_root is None:
            return None
        return self.books_root / "catalogs" / "catalog_index.json"

    @property
    def covers_dir(self) -> Path | None:
        """Return shared hashed PDF cover directory inside E:\\Books\\catalogs\\covers."""
        if self.books_root is None:
            return None
        return self.books_root / "catalogs" / "covers"

    @property
    def dm_local_library_path(self) -> Path | None:
        """Return Database Manager local_library.json path if configured."""
        if self.database_manager_dir is None:
            return None
        return self.database_manager_dir / "data" / "book" / "local_library.json"

    def _refresh_dm_cover_index(self) -> None:
        dm_path = self.dm_local_library_path
        if dm_path is None or not dm_path.is_file():
            return
        st = dm_path.stat()
        stamp = (st.st_mtime_ns, st.st_size)
        with self._lock:
            if self._dm_stamp == stamp:
                return
            try:
                payload = json.loads(dm_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                return
            if not isinstance(payload, dict):
                return
            epub_map: dict[str, str] = {}
            id_map: dict[str, str] = {}
            entries = payload.get("entries")
            if isinstance(entries, dict):
                for book_id, rec in entries.items():
                    if not isinstance(rec, dict):
                        continue
                    lp = str(rec.get("local_path") or "").strip().lower()
                    if lp:
                        id_map[lp] = str(book_id)
                        member = rec.get("epub_cover_member")
                        if isinstance(member, str) and member:
                            epub_map[lp] = member
            dom_covers: dict[str, str] = {}
            raw_doms = payload.get("domain_covers")
            if isinstance(raw_doms, dict):
                for dom, cov in raw_doms.items():
                    dom_covers[str(dom)] = str(cov)
            self._dm_ids_by_path = id_map
            self._dm_epub_members = epub_map
            self._dm_domain_covers = dom_covers
            self._dm_stamp = stamp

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

    def _find_entry_by_path(self, resolved_lower: str) -> dict[str, Any] | None:
        for entry in self._load_raw_entries():
            if str(entry.get("path", "")).strip().lower() == resolved_lower:
                return entry
        return None

    def get_book_cover(self, raw_path: str) -> tuple[bytes, str] | None:
        """Return (image_bytes, media_type) using Database Manager offsets or E:\\Books covers."""
        if self.books_root is None:
            return None
        try:
            root = self.books_root.resolve()
            target = Path(raw_path).resolve()
            target.relative_to(root)
        except (OSError, ValueError):
            return None
        if not target.is_file():
            return None

        self._refresh_dm_cover_index()
        key = str(target).lower()
        entry = self._find_entry_by_path(key)
        cover_id = (
            self._dm_ids_by_path.get(key)
            or (compute_alexandria_cover_id(entry) if entry else None)
            or f"book-{hashlib.sha1(key.encode('utf-8')).hexdigest()[:10]}"
        )

        # 1. Reuse Database Manager pre-indexed EPUB zip offsets (or inspect EPUB directly)
        if target.suffix.lower() == ".epub":
            member = self._dm_epub_members.get(key) or find_epub_cover_member(target)
            if member:
                try:
                    with zipfile.ZipFile(target, "r") as zf:
                        blob = zf.read(member)
                        ctype, _ = mimetypes.guess_type(member)
                        return blob, (ctype or "image/jpeg")
                except (OSError, KeyError, zipfile.BadZipFile):
                    pass

        # 2. Reuse / lazily generate hashed PDF page-1 thumbnail in E:\Books\catalogs\covers\
        if target.suffix.lower() == ".pdf" and self.covers_dir is not None:
            cov_path = self.covers_dir / f"{cover_id}.jpg"
            if cov_path.is_file() and cov_path.stat().st_size > 0:
                return cov_path.read_bytes(), "image/jpeg"
            try:
                pdf = pdfium.PdfDocument(str(target))
                try:
                    if len(pdf) > 0:
                        pil_img = pdf[0].render(scale=0.65).to_pil().convert("RGB")
                        pil_img.thumbnail((240, 340), Image.Resampling.LANCZOS)
                        buf = io.BytesIO()
                        pil_img.save(buf, format="JPEG", quality=82, optimize=True)
                        jpg_bytes = buf.getvalue()
                        self.covers_dir.mkdir(parents=True, exist_ok=True)
                        tmp = cov_path.with_suffix(".jpg.tmp")
                        tmp.write_bytes(jpg_bytes)
                        tmp.replace(cov_path)
                        return jpg_bytes, "image/jpeg"
                finally:
                    pdf.close()
            except Exception:
                pass

        # 3. Fallback to Database Manager / E:\Books domain cover.png
        domain = str(entry.get("domain") or "") if entry else ""
        if domain:
            dom_cov = self._dm_domain_covers.get(domain)
            cand = Path(dom_cov) if dom_cov else (root / domain / "cover.png")
            if cand.is_file():
                ctype, _ = mimetypes.guess_type(str(cand))
                return cand.read_bytes(), (ctype or "image/png")
        return None

    def query(
        self,
        *,
        q: str = "",
        domain: str = "",
        cluster: str = "",
        fmt: str = "",
        status: str = "all",
        limit: int = 80,
        offset: int = 0,
    ) -> dict[str, Any]:
        """Return filtered catalog books joined with SQLite embed status and cover metadata."""
        raw_entries = self._load_raw_entries()
        self._refresh_dm_cover_index()
        indexed_by_path = self.store.get_indexed_books_by_path()

        needle = q.strip().lower()
        domain_filter = domain.strip()
        try:
            allowed_clusters = parse_cluster_filter(cluster or None)
        except ValueError:
            allowed_clusters = None
        fmt_filter = fmt.strip().upper()
        status_filter = status.strip().lower()

        counts_by_status = {"embedded": 0, "not_embedded": 0, "modified": 0}
        cluster_counts: dict[str, dict[str, int]] = {
            c["id"]: {"total": 0, "embedded": 0} for c in describe_clusters()
        }
        domain_counts: dict[str, dict[str, Any]] = {}
        joined: list[dict[str, Any]] = []

        for entry in raw_entries:
            file_path = str(entry.get("path", ""))
            entry_fmt = str(entry.get("format", "")).upper()
            entry_domain = str(entry.get("domain", "Other"))
            title = str(entry.get("title") or Path(file_path).stem)
            author = str(entry.get("author") or "Unknown")
            sub_raw = str(entry.get("subfolder", "")).strip()
            subfolder = "" if sub_raw == "." else sub_raw
            entry_cluster = classify_book_cluster(
                domain=entry_domain,
                subfolder=subfolder,
                title=title,
            )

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
            c_stat = cluster_counts[entry_cluster]
            c_stat["total"] += 1
            if embed_status in ("embedded", "modified"):
                c_stat["embedded"] += 1

            dom_stat = domain_counts.setdefault(
                entry_domain,
                {
                    "domain": entry_domain,
                    "cluster": classify_book_cluster(domain=entry_domain),
                    "total": 0,
                    "embedded": 0,
                },
            )
            dom_stat["total"] += 1
            if embed_status in ("embedded", "modified"):
                dom_stat["embedded"] += 1

            if domain_filter and entry_domain != domain_filter:
                continue
            if allowed_clusters is not None and entry_cluster not in allowed_clusters:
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

            key = file_path.strip().lower()
            cover_id = self._dm_ids_by_path.get(key) or compute_alexandria_cover_id(entry)

            joined.append(
                {
                    "title": title,
                    "author": author,
                    "domain": entry_domain,
                    "cluster": entry_cluster,
                    "subfolder": subfolder,
                    "format": entry_fmt,
                    "size_bytes": int(entry.get("size_bytes") or 0),
                    "size_str": str(entry.get("size_str", "")),
                    "file_path": file_path,
                    "relative_path": str(entry.get("relative_path", "")),
                    "cover_id": cover_id,
                    "embed_status": embed_status,
                    "chunk_count": chunk_count,
                    "xref_id": xref_id,
                    "updated_at": updated_at,
                }
            )

        total_matched = len(joined)
        page_items = joined[offset : offset + max(1, min(limit, 250))]
        domains_sorted = sorted(domain_counts.values(), key=lambda d: str(d["domain"]).lower())
        clusters_out = [{**c, **cluster_counts[c["id"]]} for c in describe_clusters()]

        return {
            "ok": True,
            "catalog_available": bool(raw_entries),
            "catalog_path": str(self.catalog_path) if self.catalog_path else None,
            "summary": {
                "total_books": len(raw_entries),
                **counts_by_status,
            },
            "clusters": clusters_out,
            "domains": domains_sorted,
            "total_matched": total_matched,
            "offset": offset,
            "limit": limit,
            "books": page_items,
        }
