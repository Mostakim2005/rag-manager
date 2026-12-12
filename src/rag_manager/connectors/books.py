"""PDF and EPUB extraction connector for E:\\Books (Alexandria Library)."""

from __future__ import annotations

import hashlib
import io
import json
import posixpath
import re
import statistics
import subprocess
import tempfile
import urllib.parse
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Literal

import pypdfium2 as pdfium
import pypdfium2.raw as pdfium_c
from bs4 import BeautifulSoup
from PIL import Image

from rag_manager.config import find_liteparse_binary
from rag_manager.xref import ArtifactPayload, ChunkInput, make_book_xref_id, slugify

RenderImageMode = Literal["auto", "all", "none"]

_CAPTION_RE = re.compile(r"(?im)^\s*(?:figure|fig\.?|table|diagram|chart|scheme)\s*\d")
_RASTER_EXTS = (".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".tif", ".tiff")
_MAX_IMAGE_EDGE = 1400


@dataclass(slots=True)
class _PdfPageSignals:
    page_num: int
    raw_text: str
    stripped_len: int
    raster_sigs: list[tuple[int, int]]
    path_count: int
    box12_count: int
    has_caption: bool


def parse_book_filename(path: Path) -> tuple[str, str]:
    """Infer (title, author) from standard Alexandria 'Title - Author.ext' filenames."""
    stem = path.stem.strip()
    if " - " in stem:
        title, author = stem.rsplit(" - ", 1)
        return title.strip() or stem, author.strip() or "Unknown"
    return stem, "Unknown"


def chunk_text(text: str, *, max_chars: int = 1200, overlap: int = 150) -> list[str]:
    """Split text into overlapping chunks without breaking short words unnecessarily."""
    normalized = re.sub(r"[ \t]+", " ", text.replace("\r\n", "\n").replace("\r", "\n"))
    normalized = re.sub(r"\n{3,}", "\n\n", normalized).strip()
    if not normalized:
        return []
    if len(normalized) <= max_chars:
        return [normalized]

    chunks: list[str] = []
    start = 0
    step = max(max_chars - overlap, 200)
    while start < len(normalized):
        end = min(start + max_chars, len(normalized))
        if end < len(normalized):
            split_at = normalized.rfind("\n", start + step // 2, end)
            if split_at == -1:
                split_at = normalized.rfind(" ", start + step // 2, end)
            if split_at > start:
                end = split_at
        piece = normalized[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(normalized):
            break
        start = max(end - overlap, start + 1)
    return chunks


def compute_file_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a file using 1 MiB streaming reads."""
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(1024 * 1024):
            hasher.update(block)
    return hasher.hexdigest()


def _select_pdf_visual_pages(
    candidates: list[_PdfPageSignals],
    *,
    render_images: RenderImageMode,
    total_processed: int,
    has_text_chunks: bool,
) -> list[tuple[int, str]]:
    """Select genuine diagram/chart/table/scan PDF pages with repeating-border filtering."""
    if render_images == "none" or not candidates:
        return []
    if render_images == "all":
        return [(c.page_num, c.raw_text) for c in candidates]

    sig_page_counts: Counter[tuple[int, int]] = Counter()
    prose_paths: list[int] = []
    prose_boxes: list[int] = []
    for c in candidates:
        for sig in set(c.raster_sigs):
            sig_page_counts[sig] += 1
        if c.stripped_len >= 120:
            prose_paths.append(c.path_count)
            prose_boxes.append(c.box12_count)

    repeat_cutoff = max(4, total_processed // 4) if total_processed >= 12 else 999999
    repeating_sigs = {sig for sig, cnt in sig_page_counts.items() if cnt >= repeat_cutoff}
    baseline_paths = float(statistics.median(prose_paths)) if prose_paths else 0.0
    baseline_boxes = float(statistics.median(prose_boxes)) if prose_boxes else 0.0

    scanned: list[tuple[int, str]] = []
    high_signal: list[tuple[int, str]] = []
    vector_diagrams: list[tuple[int, str]] = []

    for c in candidates:
        non_rep_rasters = [s for s in c.raster_sigs if s not in repeating_sigs]
        is_scanned = c.stripped_len < 100 and (
            bool(c.raster_sigs) or c.box12_count >= 3 or c.path_count >= 12
        )
        is_raster_fig = bool(non_rep_rasters)
        is_captioned_graphic = c.has_caption and (
            c.box12_count > baseline_boxes
            or c.path_count > baseline_paths + 2
            or bool(c.raster_sigs)
        )
        is_vector_diagram = (
            c.box12_count >= baseline_boxes + 3 and c.path_count >= baseline_paths + 15
        )

        if is_scanned:
            scanned.append((c.page_num, c.raw_text))
        elif is_raster_fig or is_captioned_graphic:
            high_signal.append((c.page_num, c.raw_text))
        elif is_vector_diagram:
            vector_diagrams.append((c.page_num, c.raw_text))

    if not has_text_chunks:
        return scanned + high_signal + vector_diagrams
    return high_signal + vector_diagrams + scanned


def _run_liteparse_ocr(
    path: Path,
    *,
    liteparse_bin: Path | None = None,
    max_pages: int | None = None,
) -> list[ChunkInput]:
    """Run LiteParse (lit.exe) OCR on a scanned/no-text PDF and return text chunks."""
    lit_bin = liteparse_bin or find_liteparse_binary()
    if lit_bin is None:
        raise RuntimeError("liteparse (lit.exe) not found in ecosystem-registry.json or PATH")
    with tempfile.TemporaryDirectory(prefix="rag_lit_ocr_") as tmp_dir:
        out_json = Path(tmp_dir) / "parsed.json"
        cmd = [
            str(lit_bin),
            "parse",
            str(path),
            "--format",
            "json",
            "--quiet",
            "--continue-on-page-error",
            "-o",
            str(out_json),
        ]
        if max_pages is not None and max_pages > 0:
            cmd.extend(["--max-pages", str(max_pages)])
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0 or not out_json.is_file():
            detail = (proc.stderr or proc.stdout or "").strip()
            raise RuntimeError(f"liteparse failed (exit {proc.returncode}): {detail}")
        parsed = json.loads(out_json.read_text(encoding="utf-8"))

    pages = parsed.get("pages", []) if isinstance(parsed, dict) else []
    if not isinstance(pages, list):
        return []

    def _page_sort_key(item: object) -> int:
        if isinstance(item, dict):
            raw = item.get("page")
            if isinstance(raw, int):
                return raw
            if isinstance(raw, str) and raw.isdigit():
                return int(raw)
        return 0

    ocr_chunks: list[ChunkInput] = []
    chunk_idx = 0
    for idx, page_obj in enumerate(sorted(pages, key=_page_sort_key), start=1):
        if not isinstance(page_obj, dict):
            continue
        raw_page = page_obj.get("page")
        page_num = int(raw_page) if isinstance(raw_page, int) and raw_page > 0 else idx
        page_text = str(page_obj.get("text") or "").strip()
        if not page_text:
            continue
        for piece in chunk_text(page_text):
            ocr_chunks.append(
                ChunkInput(
                    chunk_index=chunk_idx,
                    modality="text",
                    text_content=piece,
                    page_number=page_num,
                    chapter=f"Page {page_num} (OCR)",
                )
            )
            chunk_idx += 1
    return ocr_chunks


def extract_pdf_book(
    path: Path,
    *,
    cache_dir: Path,
    content_hash: str | None = None,
    render_images: RenderImageMode = "auto",
    max_image_pages: int | None = None,
    max_pages: int | None = None,
    dpi_scale: float = 1.25,
    ocr_scanned: bool = False,
    liteparse_bin: Path | None = None,
) -> ArtifactPayload:
    """Extract page text chunks and false-positive-filtered PNG renders from a PDF book."""
    resolved = path.resolve()
    title, author = parse_book_filename(resolved)
    xref_id = make_book_xref_id(resolved, title=title)
    digest = content_hash or compute_file_sha256(resolved)

    book_slug = slugify(title, max_len=40)
    page_img_dir = cache_dir / "book_pages" / f"{book_slug}_{digest[:8]}"

    pdf = pdfium.PdfDocument(str(resolved))
    total_pages = len(pdf)
    limit = min(total_pages, max_pages) if max_pages is not None else total_pages

    chunks: list[ChunkInput] = []
    candidates: list[_PdfPageSignals] = []
    chunk_idx = 0

    try:
        for page_zero in range(limit):
            page_num = page_zero + 1
            page = pdf[page_zero]
            textpage = page.get_textpage()
            raw_text = textpage.get_text_range() or ""
            page_chunks = chunk_text(raw_text)
            for piece in page_chunks:
                chunks.append(
                    ChunkInput(
                        chunk_index=chunk_idx,
                        modality="text",
                        text_content=piece,
                        page_number=page_num,
                        chapter=f"Page {page_num}",
                    )
                )
                chunk_idx += 1

            if render_images != "none":
                raster_sigs: list[tuple[int, int]] = []
                for img_obj in page.get_objects(filter=[pdfium_c.FPDF_PAGEOBJ_IMAGE]):
                    try:
                        w, h = img_obj.get_px_size()
                        if w >= 90 and h >= 90:
                            raster_sigs.append((int(w), int(h)))
                    except Exception:
                        continue
                paths = list(page.get_objects(filter=[pdfium_c.FPDF_PAGEOBJ_PATH]))
                box12 = 0
                for p_obj in paths:
                    try:
                        left, bottom, right, top = p_obj.get_bounds()
                        if (right - left) >= 12.0 and (top - bottom) >= 12.0:
                            box12 += 1
                    except Exception:
                        continue
                candidates.append(
                    _PdfPageSignals(
                        page_num=page_num,
                        raw_text=raw_text,
                        stripped_len=len(raw_text.strip()),
                        raster_sigs=raster_sigs,
                        path_count=len(paths),
                        box12_count=box12,
                        has_caption=bool(_CAPTION_RE.search(raw_text)),
                    )
                )

        total_text_chars = sum(len(c.text_content) for c in chunks)
        is_scanned_no_text = not chunks or (limit > 0 and (total_text_chars / limit) < 40.0)
        ocr_used = False
        if ocr_scanned and is_scanned_no_text:
            ocr_chunks = _run_liteparse_ocr(
                resolved,
                liteparse_bin=liteparse_bin,
                max_pages=max_pages,
            )
            if ocr_chunks:
                chunks = ocr_chunks
                chunk_idx = len(chunks)
                ocr_used = True

        selected = _select_pdf_visual_pages(
            candidates,
            render_images=render_images,
            total_processed=limit,
            has_text_chunks=bool(chunks),
        )
        if max_image_pages is not None and max_image_pages > 0 and render_images != "all":
            selected = selected[:max_image_pages]

        if selected:
            page_img_dir.mkdir(parents=True, exist_ok=True)
            for page_num, raw_text in sorted(selected, key=lambda item: item[0]):
                out_png = page_img_dir / f"page_{page_num:04d}.png"
                if not out_png.is_file():
                    pil_img = pdf[page_num - 1].render(scale=dpi_scale).to_pil()
                    pil_img.save(out_png, format="PNG")
                snippet = " ".join(raw_text.split())[:220]
                caption = f"{title} — Page {page_num}"
                if snippet:
                    caption = f"{caption}: {snippet}"
                chunks.append(
                    ChunkInput(
                        chunk_index=chunk_idx,
                        modality="page_image",
                        text_content=caption,
                        page_number=page_num,
                        chapter=f"Page {page_num} (Visual)",
                        image_path=out_png,
                        embed_prompt=f"{title} page {page_num}",
                    )
                )
                chunk_idx += 1
    finally:
        pdf.close()

    return ArtifactPayload(
        xref_id=xref_id,
        source_app="books",
        source_uri=resolved.as_uri(),
        title=title,
        author=author,
        file_path=resolved,
        content_hash=digest,
        chunks=chunks,
        metadata={
            "format": "PDF",
            "total_pages": total_pages,
            "processed_pages": limit,
            "render_images": render_images,
            "ocr_used": ocr_used,
            **({"ocr_engine": "liteparse"} if ocr_used else {}),
        },
    )


def _epub_spine_paths(zf: zipfile.ZipFile) -> list[str]:
    """Resolve ordered XHTML chapter paths from META-INF/container.xml and OPF spine."""
    try:
        container_xml = ET.fromstring(zf.read("META-INF/container.xml"))
    except (KeyError, ET.ParseError):
        return sorted(n for n in zf.namelist() if n.lower().endswith((".xhtml", ".html", ".htm")))

    rootfile = container_xml.find(".//{*}rootfile")
    if rootfile is None:
        return sorted(n for n in zf.namelist() if n.lower().endswith((".xhtml", ".html", ".htm")))

    opf_path = rootfile.attrib.get("full-path", "")
    if not opf_path or opf_path not in zf.namelist():
        return sorted(n for n in zf.namelist() if n.lower().endswith((".xhtml", ".html", ".htm")))

    opf_dir = PurePosixPath(opf_path).parent
    opf_xml = ET.fromstring(zf.read(opf_path))

    manifest: dict[str, str] = {}
    for item in opf_xml.findall(".//{*}manifest/{*}item"):
        item_id = item.attrib.get("id")
        href = item.attrib.get("href")
        media_type = item.attrib.get("media-type", "")
        if (
            item_id
            and href
            and ("html" in media_type or href.endswith((".xhtml", ".html", ".htm")))
        ):
            full = str(opf_dir / href) if str(opf_dir) != "." else href
            manifest[item_id] = full

    ordered: list[str] = []
    for itemref in opf_xml.findall(".//{*}spine/{*}itemref"):
        idref = itemref.attrib.get("idref")
        if idref and idref in manifest and manifest[idref] in zf.namelist():
            ordered.append(manifest[idref])

    return ordered or sorted(
        n for n in zf.namelist() if n.lower().endswith((".xhtml", ".html", ".htm"))
    )


def _resolve_epub_zip_member(html_member: str, src: str, name_map: dict[str, str]) -> str | None:
    cleaned = urllib.parse.unquote(src.split("#", 1)[0].split("?", 1)[0]).strip()
    if not cleaned or cleaned.startswith(("data:", "http:", "https:")):
        return None
    base_dir = PurePosixPath(html_member).parent
    joined = (
        posixpath.normpath(posixpath.join(str(base_dir), cleaned))
        if str(base_dir) != "."
        else posixpath.normpath(cleaned)
    ).lstrip("/")
    return name_map.get(joined.lower())


def _normalize_epub_image(raw_bytes: bytes, *, strict_ornament_filter: bool) -> bytes | None:
    """Validate EPUB image dimensions/aspect ratio and normalize to bounded RGB PNG bytes."""
    try:
        with Image.open(io.BytesIO(raw_bytes)) as im:
            im.load()
            w, h = im.size
            if strict_ornament_filter:
                if min(w, h) < 32 or max(w, h) < 40 or (w * h) < 2000:
                    return None
                ratio = max(w / max(h, 1), h / max(w, 1))
                if ratio > 8.5 and min(w, h) < 48:
                    return None
            elif min(w, h) < 16:
                return None

            if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
                rgba = im.convert("RGBA")
                bg = Image.new("RGB", rgba.size, (255, 255, 255))
                bg.paste(rgba, mask=rgba.split()[-1])
                rgb = bg
            else:
                rgb = im.convert("RGB")
            if max(rgb.size) > _MAX_IMAGE_EDGE:
                rgb.thumbnail((_MAX_IMAGE_EDGE, _MAX_IMAGE_EDGE), Image.Resampling.LANCZOS)
            out = io.BytesIO()
            rgb.save(out, format="PNG")
            return out.getvalue()
    except Exception:
        return None


def extract_epub_book(
    path: Path,
    *,
    cache_dir: Path | None = None,
    content_hash: str | None = None,
    render_images: RenderImageMode = "auto",
    max_image_pages: int | None = None,
) -> ArtifactPayload:
    """Extract ordered chapter text chunks and filtered chapter figures/equations from an EPUB."""
    resolved = path.resolve()
    title, author = parse_book_filename(resolved)
    xref_id = make_book_xref_id(resolved, title=title)
    digest = content_hash or compute_file_sha256(resolved)

    chunks: list[ChunkInput] = []
    chunk_idx = 0

    # (sec_idx, chapter_name, zip_member, raw_bytes, img_sha, context_text)
    raw_images: list[tuple[int, str, str, bytes, str, str]] = []
    chapters_per_hash: dict[str, set[int]] = {}

    with zipfile.ZipFile(resolved) as zf:
        spine_files = _epub_spine_paths(zf)
        name_map = {n.lower(): n for n in zf.namelist()}

        for sec_idx, inner_path in enumerate(spine_files, start=1):
            raw_html = zf.read(inner_path)
            soup = BeautifulSoup(raw_html, "html.parser")
            heading_tag = soup.find(["h1", "h2", "h3", "title"])
            chapter_name = (
                " ".join(heading_tag.get_text(" ").split())[:120]
                if heading_tag
                else f"Section {sec_idx}"
            )
            text = soup.get_text("\n")
            for piece in chunk_text(text):
                chunks.append(
                    ChunkInput(
                        chunk_index=chunk_idx,
                        modality="text",
                        text_content=piece,
                        page_number=sec_idx,
                        chapter=chapter_name,
                    )
                )
                chunk_idx += 1

            if cache_dir is not None and render_images != "none":
                img_tags = list(soup.find_all(["img", "image"]))
                for tag in img_tags:
                    raw_src = tag.get("src") or tag.get("href") or tag.get("xlink:href") or ""
                    if not isinstance(raw_src, str):
                        continue
                    member = _resolve_epub_zip_member(inner_path, raw_src, name_map)
                    if not member or not member.lower().endswith(_RASTER_EXTS):
                        continue
                    try:
                        blob = zf.read(member)
                    except KeyError:
                        continue
                    img_sha = hashlib.sha256(blob).hexdigest()
                    chapters_per_hash.setdefault(img_sha, set()).add(sec_idx)

                    parts: list[str] = []
                    alt = tag.get("alt")
                    if isinstance(alt, str) and alt.strip() and alt.strip().lower() != "image":
                        parts.append(alt.strip())
                    fig = tag.find_parent("figure")
                    if fig is not None:
                        cap = fig.find("figcaption")
                        if cap is not None:
                            cap_txt = " ".join(cap.get_text(" ").split())
                            if cap_txt:
                                parts.append(cap_txt)
                    prev_el = tag.find_previous(["p", "h1", "h2", "h3", "div"])
                    next_el = tag.find_next(["p", "h1", "h2", "h3", "div"])
                    if not parts and next_el is not None:
                        nt = " ".join(next_el.get_text(" ").split())[:180]
                        if nt:
                            parts.append(nt)
                    elif prev_el is not None:
                        pt = " ".join(prev_el.get_text(" ").split())[:140]
                        if pt and pt not in " ".join(parts):
                            parts.append(pt)
                    context_text = " — ".join(parts)[:240]
                    raw_images.append((sec_idx, chapter_name, member, blob, img_sha, context_text))

    if cache_dir is not None and render_images != "none" and raw_images:
        book_slug = slugify(title, max_len=40)
        epub_img_dir = cache_dir / "epub_images" / f"{book_slug}_{digest[:8]}"
        seen_hashes: set[str] = set()
        kept: list[tuple[int, str, bytes, str]] = []
        strict = render_images == "auto"

        for sec_idx, chapter_name, _member, blob, img_sha, context_text in raw_images:
            if img_sha in seen_hashes:
                continue
            seen_hashes.add(img_sha)
            # Filter publisher emblems / repeated section dividers appearing across >=3 chapters
            if strict and len(spine_files) >= 5 and len(chapters_per_hash.get(img_sha, ())) >= 3:
                continue
            png_bytes = _normalize_epub_image(blob, strict_ornament_filter=strict)
            if png_bytes is None:
                continue
            kept.append((sec_idx, chapter_name, png_bytes, context_text))

        if max_image_pages is not None and max_image_pages > 0 and render_images != "all":
            kept = kept[:max_image_pages]

        if kept:
            epub_img_dir.mkdir(parents=True, exist_ok=True)
            for img_num, (sec_idx, chapter_name, png_bytes, context_text) in enumerate(
                kept, start=1
            ):
                out_png = epub_img_dir / f"img_{img_num:04d}.png"
                if not out_png.is_file():
                    out_png.write_bytes(png_bytes)
                caption = f"{title} — {chapter_name} (Figure {img_num})"
                if context_text:
                    caption = f"{caption}: {context_text}"
                chunks.append(
                    ChunkInput(
                        chunk_index=chunk_idx,
                        modality="page_image",
                        text_content=caption,
                        page_number=sec_idx,
                        chapter=f"{chapter_name} (Visual)",
                        image_path=out_png,
                        embed_prompt=f"{title} {chapter_name} figure {img_num}",
                    )
                )
                chunk_idx += 1

    return ArtifactPayload(
        xref_id=xref_id,
        source_app="books",
        source_uri=resolved.as_uri(),
        title=title,
        author=author,
        file_path=resolved,
        content_hash=digest,
        chunks=chunks,
        metadata={
            "format": "EPUB",
            "sections": len(spine_files),
            "render_images": render_images,
        },
    )


def extract_book(
    path: Path,
    *,
    cache_dir: Path,
    content_hash: str | None = None,
    render_images: RenderImageMode = "auto",
    max_image_pages: int | None = None,
    max_pages: int | None = None,
    ocr_scanned: bool = False,
    liteparse_bin: Path | None = None,
) -> ArtifactPayload:
    """Dispatch PDF or EPUB extraction based on file extension."""
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return extract_pdf_book(
            path,
            cache_dir=cache_dir,
            content_hash=content_hash,
            render_images=render_images,
            max_image_pages=max_image_pages,
            max_pages=max_pages,
            ocr_scanned=ocr_scanned,
            liteparse_bin=liteparse_bin,
        )
    if suffix == ".epub":
        return extract_epub_book(
            path,
            cache_dir=cache_dir,
            content_hash=content_hash,
            render_images=render_images,
            max_image_pages=max_image_pages,
        )
    raise ValueError(f"Unsupported book format '{path.suffix}' (expected .pdf or .epub)")
