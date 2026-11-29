"""PDF and EPUB extraction connector for E:\\Books (Alexandria Library)."""

from __future__ import annotations

import hashlib
import re
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path, PurePosixPath
from typing import Literal

import pypdfium2 as pdfium
from bs4 import BeautifulSoup

from rag_manager.xref import ArtifactPayload, ChunkInput, make_book_xref_id, slugify

RenderImageMode = Literal["auto", "all", "none"]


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


def _looks_like_diagram_page(page_text: str) -> bool:
    lowered = page_text.lower()
    if any(marker in lowered for marker in ("figure ", "fig.", "fig ", "circuit", "diagram")):
        return True
    stripped = " ".join(page_text.split())
    return 0 < len(stripped) < 280


def compute_file_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a file using 1 MiB streaming reads."""
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(1024 * 1024):
            hasher.update(block)
    return hasher.hexdigest()


def extract_pdf_book(
    path: Path,
    *,
    cache_dir: Path,
    content_hash: str | None = None,
    render_images: RenderImageMode = "auto",
    max_image_pages: int | None = 20,
    max_pages: int | None = None,
    dpi_scale: float = 1.25,
) -> ArtifactPayload:
    """Extract page text chunks and optional PNG page renders from a PDF book."""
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
    candidate_image_pages: list[tuple[int, str, bool]] = []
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
                candidate_image_pages.append(
                    (page_num, raw_text, _looks_like_diagram_page(raw_text))
                )

        if render_images == "all":
            selected = candidate_image_pages
        elif render_images == "auto":
            prioritized = [item for item in candidate_image_pages if item[2]]
            others = [item for item in candidate_image_pages if not item[2] and item[1].strip()]
            scanned = [item for item in candidate_image_pages if not item[1].strip()]
            if not chunks:
                # Scanned/image-only PDF (e.g. Bengali Board CQ): render all scanned pages first.
                selected = scanned + prioritized + others
            else:
                selected = prioritized + others + scanned
        else:
            selected = []

        if max_image_pages is not None and render_images != "all":
            selected = selected[:max_image_pages]

        if selected:
            page_img_dir.mkdir(parents=True, exist_ok=True)
            for page_num, raw_text, _ in sorted(selected, key=lambda item: item[0]):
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


def extract_epub_book(
    path: Path,
    *,
    content_hash: str | None = None,
) -> ArtifactPayload:
    """Extract ordered chapter text chunks from an EPUB book."""
    resolved = path.resolve()
    title, author = parse_book_filename(resolved)
    xref_id = make_book_xref_id(resolved, title=title)
    digest = content_hash or compute_file_sha256(resolved)

    chunks: list[ChunkInput] = []
    chunk_idx = 0
    with zipfile.ZipFile(resolved) as zf:
        spine_files = _epub_spine_paths(zf)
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

    return ArtifactPayload(
        xref_id=xref_id,
        source_app="books",
        source_uri=resolved.as_uri(),
        title=title,
        author=author,
        file_path=resolved,
        content_hash=digest,
        chunks=chunks,
        metadata={"format": "EPUB", "sections": len(spine_files)},
    )


def extract_book(
    path: Path,
    *,
    cache_dir: Path,
    content_hash: str | None = None,
    render_images: RenderImageMode = "auto",
    max_image_pages: int | None = 20,
    max_pages: int | None = None,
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
        )
    if suffix == ".epub":
        return extract_epub_book(path, content_hash=content_hash)
    raise ValueError(f"Unsupported book format '{path.suffix}' (expected .pdf or .epub)")
