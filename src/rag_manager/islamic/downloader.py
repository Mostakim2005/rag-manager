"""Resumable, checksum-verified downloader for Islamic datasets into E:\\Books\\Islam\\_datasets."""

from __future__ import annotations

import hashlib
import json
import zipfile
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

from rag_manager.islamic.catalog import DEFAULT_DATASETS_DIR, ISLAMIC_PACKS, DatasetAsset

DEFAULT_PACK_ORDER: tuple[str, ...] = (
    "quran",
    "tafsir",
    "hadith_core",
    "hadith_full",
    "lexicons",
    "dua_seerah",
    "starter_packs",
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _safe_extract_zip(zip_path: Path, dest_dir: Path) -> list[Path]:
    extracted: list[Path] = []
    dest_resolved = dest_dir.resolve()
    dest_resolved.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            member_name = Path(info.filename).name
            if not member_name:
                continue
            target = (dest_resolved / info.filename).resolve()
            if not target.is_relative_to(dest_resolved):
                raise ValueError(f"Unsafe zip member path rejected: {info.filename}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src, target.open("wb") as dst:
                while True:
                    buf = src.read(65536)
                    if not buf:
                        break
                    dst.write(buf)
            extracted.append(target)
    return extracted


def _download_binary(
    client: httpx.Client,
    url: str,
    dest: Path,
    *,
    force: bool = False,
    expected_sha256: str | None = None,
) -> dict[str, Any]:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 0 and not force:
        if expected_sha256:
            if _sha256_file(dest).lower() == expected_sha256.lower():
                return {
                    "path": str(dest),
                    "status": "skipped_existing",
                    "bytes": dest.stat().st_size,
                }
        else:
            return {"path": str(dest), "status": "skipped_existing", "bytes": dest.stat().st_size}

    tmp = dest.with_suffix(dest.suffix + ".part")
    with client.stream("GET", url, follow_redirects=True) as resp:
        resp.raise_for_status()
        with tmp.open("wb") as fh:
            for chunk in resp.iter_bytes(65536):
                if chunk:
                    fh.write(chunk)

    if expected_sha256:
        actual = _sha256_file(tmp)
        if actual.lower() != expected_sha256.lower():
            tmp.unlink(missing_ok=True)
            raise ValueError(
                f"SHA-256 mismatch for {dest.name}: expected {expected_sha256}, got {actual}"
            )
    tmp.replace(dest)
    return {"path": str(dest), "status": "downloaded", "bytes": dest.stat().st_size}


def _download_json_payload(client: httpx.Client, url: str) -> Any:
    resp = client.get(url, follow_redirects=True)
    resp.raise_for_status()
    return resp.json()


def _flatten_islamhouse_tree(node: Any, out: list[dict[str, Any]]) -> None:
    if isinstance(node, list):
        for item in node:
            _flatten_islamhouse_tree(item, out)
        return
    if isinstance(node, dict):
        cat_id = node.get("id")
        title = str(node.get("title") or "").strip()
        if cat_id is not None and title:
            out.append({"id": cat_id, "title": title})
        subs = node.get("sub_categories")
        if isinstance(subs, list):
            _flatten_islamhouse_tree(subs, out)


def _download_tafsir_pack(
    client: httpx.Client,
    root: Path,
    *,
    force: bool,
    editions: Sequence[str] | None,
    surahs: Sequence[int] | None,
    progress_cb: Callable[[str], None] | None,
) -> dict[str, Any]:
    cfg = ISLAMIC_PACKS["tafsir"]
    wanted_slugs = set(editions) if editions else {e["slug"] for e in cfg["editions"]}
    surah_list = list(surahs) if surahs else list(range(1, 115))
    downloaded = 0
    skipped = 0
    errors: list[str] = []

    for edition in cfg["editions"]:
        slug = str(edition["slug"])
        if slug not in wanted_slugs:
            continue
        ed_dir = root / "tafsir" / slug
        ed_dir.mkdir(parents=True, exist_ok=True)
        if progress_cb:
            progress_cb(f"tafsir:{slug} ({len(surah_list)} surahs)")
        for s_num in surah_list:
            dest = ed_dir / f"{s_num:03d}.json"
            url = cfg["url_template"].format(slug=slug, surah=s_num)
            fb_tmpl = str(cfg.get("fallback_url_template") or "")
            try:
                try:
                    res = _download_binary(client, url, dest, force=force)
                except httpx.HTTPStatusError:
                    if not fb_tmpl:
                        raise
                    fb_url = fb_tmpl.format(slug=slug, surah=s_num)
                    res = _download_binary(client, fb_url, dest, force=force)
                if res["status"] == "downloaded":
                    downloaded += 1
                else:
                    skipped += 1
            except Exception as exc:
                errors.append(f"{slug}/{s_num}: {exc}")
    return {"downloaded": downloaded, "skipped": skipped, "errors": errors}


def _download_hadith_full_pack(
    client: httpx.Client,
    root: Path,
    *,
    force: bool,
    languages: Sequence[str],
    progress_cb: Callable[[str], None] | None,
) -> dict[str, Any]:
    cfg = ISLAMIC_PACKS["hadith_full"]
    downloaded = 0
    skipped = 0
    errors: list[str] = []

    # 1. Static JSON backup (Bukhari + Muslim EN/AR)
    for asset in cfg["assets"]:
        if isinstance(asset, DatasetAsset):
            dest = root / asset.subdir / asset.filename
            try:
                res = _download_binary(client, asset.url, dest, force=force)
                if res["status"] == "downloaded":
                    downloaded += 1
                else:
                    skipped += 1
            except Exception as exc:
                errors.append(f"{asset.asset_id}: {exc}")

    # 2. Compressed FTS5 SQLite databases (ara, eng, ben)
    lang_map = {"ar": "ara", "ara": "ara", "en": "eng", "eng": "eng", "bn": "ben", "ben": "ben"}
    wanted_fts_langs = {lang_map[lg.lower()] for lg in languages if lg.lower() in lang_map}
    if not wanted_fts_langs:
        wanted_fts_langs = {"eng", "ben", "ara"}

    try:
        manifest = _download_json_payload(client, cfg["fts5_manifest_url"])
    except Exception as exc:
        errors.append(f"fts5_manifest: {exc}")
        return {"downloaded": downloaded, "skipped": skipped, "errors": errors}

    wanted_books = set(cfg["fts5_books"])
    fts_dir = root / "hadith_fts5"
    for lang_key in sorted(wanted_fts_langs):
        entries = manifest.get(lang_key, []) if isinstance(manifest, dict) else []
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            book_slug = str(entry.get("book") or "")
            short_name = book_slug.split("-", 1)[-1] if "-" in book_slug else book_slug
            if short_name not in wanted_books:
                continue
            zip_rel = str(entry.get("zip_path") or "")
            checksum = str(entry.get("checksum") or "") or None
            if not zip_rel:
                continue
            zip_url = f"{cfg['fts5_base_url']}/{zip_rel.lstrip('/')}"
            zip_dest = fts_dir / "zips" / Path(zip_rel).name
            sqlite_dir = fts_dir / lang_key
            if progress_cb:
                progress_cb(f"hadith_fts5:{book_slug}")
            try:
                res = _download_binary(client, zip_url, zip_dest, force=force)
                expected_sqlite = sqlite_dir / f"{book_slug}.sqlite"
                extracted: list[Path] = []
                if force or not expected_sqlite.is_file():
                    extracted = _safe_extract_zip(zip_dest, sqlite_dir)
                sqlite_target = (
                    expected_sqlite
                    if expected_sqlite.is_file()
                    else (extracted[0] if extracted else None)
                )
                if checksum and sqlite_target and sqlite_target.is_file():
                    zip_sha = _sha256_file(zip_dest).lower()
                    db_sha = _sha256_file(sqlite_target).lower()
                    if checksum.lower() not in (zip_sha, db_sha):
                        sqlite_target.unlink(missing_ok=True)
                        zip_dest.unlink(missing_ok=True)
                        raise ValueError(
                            f"SHA-256 mismatch for {book_slug}: expected {checksum}, "
                            f"got zip={zip_sha} sqlite={db_sha}"
                        )
                if res["status"] == "downloaded":
                    downloaded += 1
                else:
                    skipped += 1
            except Exception as exc:
                errors.append(f"{book_slug}: {exc}")

    return {"downloaded": downloaded, "skipped": skipped, "errors": errors}


def _download_starter_packs(
    client: httpx.Client,
    root: Path,
    *,
    force: bool,
    languages: Sequence[str],
    turath_book_ids: Sequence[int],
    progress_cb: Callable[[str], None] | None,
) -> dict[str, Any]:
    cfg = ISLAMIC_PACKS["starter_packs"]
    starter_dir = root / "starter_fiqh_politics"
    starter_dir.mkdir(parents=True, exist_ok=True)
    keywords = tuple(cfg["keywords"])
    downloaded = 0
    skipped = 0
    errors: list[str] = []

    supported_langs = [lg for lg in languages if lg in ("ar", "en", "bn")] or ["en", "bn", "ar"]

    for lang in supported_langs:
        # IslamHouse categories + selective items (Fiqh, Fatwa, History, Politics)
        ih_out = starter_dir / f"islamhouse_{lang}_starter.json"
        if ih_out.is_file() and not force:
            skipped += 1
        else:
            try:
                if progress_cb:
                    progress_cb(f"starter_packs:islamhouse_{lang}")
                tree = _download_json_payload(
                    client, cfg["islamhouse_tree_template"].format(lang=lang)
                )
                flat_cats: list[dict[str, Any]] = []
                _flatten_islamhouse_tree(tree, flat_cats)
                matched = [
                    c for c in flat_cats if any(kw in c["title"].lower() for kw in keywords)
                ][:8]
                if not matched:
                    matched = flat_cats[:5]
                items_by_cat: list[dict[str, Any]] = []
                for cat in matched:
                    try:
                        cat_items = _download_json_payload(
                            client,
                            cfg["islamhouse_items_template"].format(cat_id=cat["id"], lang=lang),
                        )
                        items_by_cat.append(
                            {"category": cat, "items": cat_items.get("data", cat_items)}
                        )
                    except Exception as exc:
                        errors.append(f"islamhouse_cat_{cat['id']}_{lang}: {exc}")
                ih_out.write_text(
                    json.dumps(
                        {"language": lang, "categories": items_by_cat},
                        ensure_ascii=False,
                        indent=2,
                    ),
                    encoding="utf-8",
                )
                downloaded += 1
            except Exception as exc:
                errors.append(f"islamhouse_{lang}: {exc}")

        # HadeethEnc selective categories + first page per category
        he_out = starter_dir / f"hadeethenc_{lang}_starter.json"
        if he_out.is_file() and not force:
            skipped += 1
        else:
            try:
                if progress_cb:
                    progress_cb(f"starter_packs:hadeethenc_{lang}")
                cats = _download_json_payload(
                    client, cfg["hadeethenc_cats_template"].format(lang=lang)
                )
                cat_rows = cats if isinstance(cats, list) else []
                picked = [
                    c
                    for c in cat_rows
                    if isinstance(c, dict)
                    and any(kw in str(c.get("title") or "").lower() for kw in keywords)
                ][:6]
                if not picked:
                    picked = [c for c in cat_rows[:5] if isinstance(c, dict)]
                bundle: list[dict[str, Any]] = []
                for cat in picked:
                    cid = cat.get("id")
                    if cid is None:
                        continue
                    try:
                        listing = _download_json_payload(
                            client,
                            cfg["hadeethenc_list_template"].format(lang=lang, cat_id=cid),
                        )
                        bundle.append(
                            {
                                "category": cat,
                                "hadeeths": listing.get("data", listing)
                                if isinstance(listing, dict)
                                else listing,
                            }
                        )
                    except Exception as exc:
                        errors.append(f"hadeethenc_cat_{cid}_{lang}: {exc}")
                he_out.write_text(
                    json.dumps(
                        {"language": lang, "categories": bundle},
                        ensure_ascii=False,
                        indent=2,
                    ),
                    encoding="utf-8",
                )
                downloaded += 1
            except Exception as exc:
                errors.append(f"hadeethenc_{lang}: {exc}")

    # Optional selective Turath / Shamela classical books by numeric ID
    for book_id in turath_book_ids:
        t_out = starter_dir / f"turath_book_{book_id}.json"
        if t_out.is_file() and not force:
            skipped += 1
            continue
        try:
            if progress_cb:
                progress_cb(f"starter_packs:turath_{book_id}")
            payload = _download_json_payload(
                client, cfg["turath_book_template"].format(book_id=book_id)
            )
            t_out.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            downloaded += 1
        except Exception as exc:
            errors.append(f"turath_{book_id}: {exc}")

    return {"downloaded": downloaded, "skipped": skipped, "errors": errors}


def download_islamic_packs(
    *,
    dest_root: Path | None = None,
    packs: Sequence[str] | None = None,
    languages: Sequence[str] = ("ar", "en", "bn"),
    tafsir_editions: Sequence[str] | None = None,
    tafsir_surahs: Sequence[int] | None = None,
    turath_book_ids: Sequence[int] = (),
    force: bool = False,
    client: httpx.Client | None = None,
    progress_cb: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Download selected Islamic datasets into ``E:\\Books\\Islam\\_datasets``."""
    root = (dest_root or DEFAULT_DATASETS_DIR).resolve()
    root.mkdir(parents=True, exist_ok=True)
    (root / "external_dbs").mkdir(parents=True, exist_ok=True)

    selected_packs = [p.strip().lower() for p in (packs or DEFAULT_PACK_ORDER) if p.strip()]
    for pack_name in selected_packs:
        if pack_name not in ISLAMIC_PACKS:
            valid = ", ".join(ISLAMIC_PACKS)
            raise ValueError(f"Unknown Islamic dataset pack '{pack_name}' (expected: {valid})")

    owns_client = client is None
    http = client or httpx.Client(
        timeout=httpx.Timeout(60.0, connect=15.0),
        headers={"User-Agent": "rag-manager-islamic-downloader/0.1"},
    )
    results: dict[str, Any] = {}
    try:
        for pack_name in selected_packs:
            if pack_name == "tafsir":
                results[pack_name] = _download_tafsir_pack(
                    http,
                    root,
                    force=force,
                    editions=tafsir_editions,
                    surahs=tafsir_surahs,
                    progress_cb=progress_cb,
                )
            elif pack_name == "hadith_full":
                results[pack_name] = _download_hadith_full_pack(
                    http,
                    root,
                    force=force,
                    languages=languages,
                    progress_cb=progress_cb,
                )
            elif pack_name == "starter_packs":
                results[pack_name] = _download_starter_packs(
                    http,
                    root,
                    force=force,
                    languages=languages,
                    turath_book_ids=turath_book_ids,
                    progress_cb=progress_cb,
                )
            else:
                cfg = ISLAMIC_PACKS[pack_name]
                downloaded = 0
                skipped = 0
                errors: list[str] = []
                for asset in cfg.get("assets", []):
                    if not isinstance(asset, DatasetAsset):
                        continue
                    dest = root / asset.subdir / asset.filename
                    if progress_cb:
                        progress_cb(f"{pack_name}:{asset.filename}")
                    try:
                        res = _download_binary(http, asset.url, dest, force=force)
                        if res["status"] == "downloaded":
                            downloaded += 1
                        else:
                            skipped += 1
                    except Exception as exc:
                        errors.append(f"{asset.asset_id}: {exc}")
                results[pack_name] = {
                    "downloaded": downloaded,
                    "skipped": skipped,
                    "errors": errors,
                }
    finally:
        if owns_client:
            http.close()

    manifest = {
        "updated_at": datetime.now(UTC).isoformat(),
        "datasets_root": str(root),
        "external_dbs_dir": str(root / "external_dbs"),
        "languages": list(languages),
        "packs": results,
    }
    (root / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return manifest
