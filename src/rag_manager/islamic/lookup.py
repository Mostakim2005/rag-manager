"""Read-only offline FTS5, dictionary, Dua, Seerah, and starter-pack lookup engine."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import httpx

from rag_manager.islamic.catalog import DEFAULT_DATASETS_DIR, ISLAMIC_PACKS


def _open_readonly_sqlite(path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True, timeout=5.0)
    conn.row_factory = sqlite3.Row
    return conn


def _table_names(conn: sqlite3.Connection) -> list[str]:
    rows = conn.execute(
        "SELECT name FROM sqlite_master WHERE type IN ('table', 'view') ORDER BY name"
    ).fetchall()
    return [str(r[0]) for r in rows]


def _table_columns(conn: sqlite3.Connection, table: str) -> list[str]:
    rows = conn.execute(f'PRAGMA table_info("{table}")').fetchall()
    return [str(r[1]) for r in rows]


def _fts_sanitize(query: str) -> str:
    tokens = [
        "".join(ch for ch in tok if ch.isalnum() or ch in ("_", "-"))
        for tok in query.strip().split()
    ]
    clean = [f'"{t}"' for t in tokens if len(t) >= 2]
    return " OR ".join(clean)


def _search_hadith_sqlite(
    datasets_root: Path,
    query: str,
    *,
    lang: str | None = None,
    limit: int = 8,
) -> list[dict[str, Any]]:
    fts_dir = datasets_root / "hadith_fts5"
    if not fts_dir.is_dir():
        return []
    lang_map = {"ar": "ara", "ara": "ara", "en": "eng", "eng": "eng", "bn": "ben", "ben": "ben"}
    lang_dirs = (
        [fts_dir / lang_map[lang.lower()]]
        if lang and lang.lower() in lang_map
        else sorted(d for d in fts_dir.iterdir() if d.is_dir() and d.name != "zips")
    )
    hits: list[dict[str, Any]] = []
    fts_q = _fts_sanitize(query)
    like_q = f"%{query.strip()}%"

    for ldir in lang_dirs:
        if not ldir.is_dir():
            continue
        for db_file in sorted(ldir.glob("*.sqlite")):
            try:
                conn = _open_readonly_sqlite(db_file)
            except sqlite3.Error:
                continue
            try:
                tables = _table_names(conn)
                fts_tables = [t for t in tables if "fts" in t.lower()]
                if fts_tables and fts_q:
                    ft = fts_tables[0]
                    cols = _table_columns(conn, ft)
                    sel = ", ".join(f'"{c}"' for c in cols[:6])
                    try:
                        rows = conn.execute(
                            f'SELECT {sel} FROM "{ft}" WHERE "{ft}" MATCH ? LIMIT ?',
                            (fts_q, limit),
                        ).fetchall()
                        for r in rows:
                            hits.append(
                                {
                                    "source": "hadith_fts5",
                                    "book": db_file.stem,
                                    "language": ldir.name,
                                    "data": dict(r),
                                }
                            )
                        continue
                    except sqlite3.Error:
                        pass
                # Fallback LIKE scan on main hadith table
                hadith_table = next(
                    (t for t in tables if "hadith" in t.lower() and "fts" not in t.lower()),
                    None,
                )
                if hadith_table:
                    cols = _table_columns(conn, hadith_table)
                    text_cols = [
                        c
                        for c in cols
                        if any(
                            k in c.lower() for k in ("en", "bn", "ar", "text", "body", "narrator")
                        )
                    ] or cols[:4]
                    where = " OR ".join(f'CAST("{c}" AS TEXT) LIKE ?' for c in text_cols[:4])
                    params: list[Any] = [like_q] * len(text_cols[:4]) + [limit]
                    sel = ", ".join(f'"{c}"' for c in cols[:6])
                    rows = conn.execute(
                        f'SELECT {sel} FROM "{hadith_table}" WHERE {where} LIMIT ?',
                        params,
                    ).fetchall()
                    for r in rows:
                        hits.append(
                            {
                                "source": "hadith_sqlite",
                                "book": db_file.stem,
                                "language": ldir.name,
                                "data": dict(r),
                            }
                        )
            finally:
                conn.close()
            if len(hits) >= limit * 2:
                break
    return hits[:limit]


def _search_lexicons(
    datasets_root: Path,
    query: str,
    *,
    limit: int = 8,
) -> list[dict[str, Any]]:
    lex_dir = datasets_root / "lexicons"
    if not lex_dir.is_dir():
        return []
    hits: list[dict[str, Any]] = []
    like_q = f"%{query.strip()}%"

    for db_file in sorted(lex_dir.glob("*.sqlite")):
        try:
            conn = _open_readonly_sqlite(db_file)
        except sqlite3.Error:
            continue
        try:
            tables = [
                t
                for t in _table_names(conn)
                if not t.startswith("sqlite_")
                and not t.endswith(("_data", "_idx", "_docsize", "_config"))
            ]
            for tbl in tables:
                cols = _table_columns(conn, tbl)
                search_cols = [
                    c
                    for c in cols
                    if any(
                        k in c.lower()
                        for k in (
                            "word",
                            "root",
                            "lemma",
                            "ar",
                            "en",
                            "def",
                            "meaning",
                            "entry",
                            "vocal",
                        )
                    )
                ]
                if not search_cols:
                    search_cols = cols[:3]
                if not search_cols:
                    continue
                where = " OR ".join(f'CAST("{c}" AS TEXT) LIKE ?' for c in search_cols[:4])
                params: list[Any] = [like_q] * len(search_cols[:4]) + [limit]
                sel = ", ".join(f'"{c}"' for c in cols[:6])
                try:
                    rows = conn.execute(
                        f'SELECT {sel} FROM "{tbl}" WHERE {where} LIMIT ?',
                        params,
                    ).fetchall()
                except sqlite3.Error:
                    continue
                for r in rows:
                    hits.append(
                        {
                            "source": f"lexicon:{db_file.stem}",
                            "table": tbl,
                            "data": dict(r),
                        }
                    )
                if len(hits) >= limit:
                    break
        finally:
            conn.close()
        if len(hits) >= limit:
            break

    # Also search cleaned Quran morphology TSV if present
    morph_file = lex_dir / "quran-morphology.txt"
    if len(hits) < limit and morph_file.is_file():
        needle = query.strip().lower()
        with morph_file.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if needle in line.lower():
                    hits.append(
                        {
                            "source": "lexicon:quran-morphology",
                            "line": line.strip(),
                        }
                    )
                    if len(hits) >= limit:
                        break
    return hits[:limit]


def _search_json_records(
    paths: list[Path],
    query: str,
    *,
    source_label: str,
    limit: int = 8,
) -> list[dict[str, Any]]:
    needle = query.strip().lower()
    hits: list[dict[str, Any]] = []

    def _walk(obj: Any, file_name: str) -> None:
        if len(hits) >= limit:
            return
        if isinstance(obj, list):
            for item in obj:
                _walk(item, file_name)
                if len(hits) >= limit:
                    return
            return
        if isinstance(obj, dict):
            # Leaf-ish dictionary match (include scalar values and list[str] fields like commentary)
            scalar_parts: list[str] = []
            compact_data: dict[str, Any] = {}
            for k, v in obj.items():
                if isinstance(v, (str, int, float)):
                    scalar_parts.append(str(v))
                    compact_data[k] = v
                elif isinstance(v, list) and v and all(isinstance(x, str) for x in v):
                    joined_list = " ".join(v)
                    scalar_parts.append(joined_list)
                    compact_data[k] = joined_list
            joined = " ".join(scalar_parts)
            if needle in joined.lower():
                hits.append(
                    {
                        "source": f"{source_label}:{file_name}",
                        "data": compact_data,
                    }
                )
                return
            for v in obj.values():
                if isinstance(v, (dict, list)):
                    _walk(v, file_name)
                    if len(hits) >= limit:
                        return

    for fp in paths:
        if not fp.is_file():
            continue
        try:
            raw = json.loads(fp.read_text(encoding="utf-8-sig"))
        except Exception:
            continue
        _walk(raw, fp.name)
        if len(hits) >= limit:
            break
    return hits[:limit]


def _search_tafsir_json(
    datasets_root: Path,
    query: str,
    *,
    lang: str | None = None,
    limit: int = 8,
) -> list[dict[str, Any]]:
    t_root = datasets_root / "tafsir"
    if not t_root.is_dir():
        return []
    needle = query.strip().lower()
    lang_clean = lang.strip().lower() if lang else None
    hits: list[dict[str, Any]] = []

    for ed_dir in sorted(d for d in t_root.iterdir() if d.is_dir()):
        ed_lang = (
            "bn"
            if ed_dir.name.startswith("bn")
            else ("ar" if ed_dir.name.startswith("ar") else "en")
        )
        if lang_clean and ed_lang != lang_clean:
            continue
        for s_file in sorted(ed_dir.glob("*.json")):
            try:
                raw = json.loads(s_file.read_text(encoding="utf-8-sig"))
            except Exception:
                continue
            ayahs = (
                raw
                if isinstance(raw, list)
                else (raw.get("ayahs") if isinstance(raw, dict) else [])
            )
            if not isinstance(ayahs, list):
                continue
            try:
                surah_num = int(s_file.stem)
            except ValueError:
                surah_num = 0
            for idx, entry in enumerate(ayahs, start=1):
                if not isinstance(entry, dict):
                    continue
                text = str(entry.get("text") or "").strip()
                pos = text.lower().find(needle)
                if pos == -1:
                    continue
                start = max(0, pos - 160)
                end = min(len(text), pos + len(needle) + 340)
                snippet = text[start:end].strip()
                ayah_num = int(entry.get("ayah") or idx)
                hits.append(
                    {
                        "source": f"tafsir:{ed_dir.name}",
                        "language": ed_lang,
                        "surah": surah_num or int(entry.get("surah") or 0),
                        "ayah": ayah_num,
                        "snippet": snippet,
                    }
                )
                if len(hits) >= limit:
                    return hits
    return hits[:limit]


def islamic_lookup(
    query: str,
    *,
    scope: str = "all",
    lang: str | None = None,
    limit: int = 10,
    datasets_root: Path | None = None,
) -> dict[str, Any]:
    """Query non-embedded SQLite FTS5 & JSON packs under ``E:\\Books\\Islam\\_datasets``."""
    root = (datasets_root or DEFAULT_DATASETS_DIR).resolve()
    cleaned_q = query.strip()
    if not cleaned_q:
        return {"query": query, "scope": scope, "count": 0, "hits": []}

    scope_clean = scope.strip().lower()
    valid_scopes = {"all", "hadith", "tafsir", "lexicon", "dua", "seerah", "starter"}
    if scope_clean not in valid_scopes:
        raise ValueError(
            f"Unknown lookup scope '{scope}' (expected: {', '.join(sorted(valid_scopes))})"
        )

    cap = max(1, min(limit, 50))
    hits: list[dict[str, Any]] = []

    if scope_clean in ("all", "hadith"):
        hits.extend(_search_hadith_sqlite(root, cleaned_q, lang=lang, limit=cap))
    if scope_clean in ("all", "tafsir"):
        hits.extend(_search_tafsir_json(root, cleaned_q, lang=lang, limit=cap))
    if scope_clean in ("all", "lexicon"):
        hits.extend(_search_lexicons(root, cleaned_q, limit=cap))
    if scope_clean in ("all", "dua"):
        dua_files = sorted((root / "dua").glob("*.json")) if (root / "dua").is_dir() else []
        hits.extend(_search_json_records(dua_files, cleaned_q, source_label="dua", limit=cap))
    if scope_clean in ("all", "seerah"):
        seerah_files = (
            sorted((root / "seerah").glob("*.json")) if (root / "seerah").is_dir() else []
        )
        hits.extend(_search_json_records(seerah_files, cleaned_q, source_label="seerah", limit=cap))
    if scope_clean in ("all", "starter"):
        starter_dir = root / "starter_fiqh_politics"
        starter_files = sorted(starter_dir.glob("*.json")) if starter_dir.is_dir() else []
        hits.extend(
            _search_json_records(starter_files, cleaned_q, source_label="starter", limit=cap)
        )

    trimmed = hits[:cap]
    return {
        "query": cleaned_q,
        "scope": scope_clean,
        "lang": lang,
        "datasets_root": str(root),
        "count": len(trimmed),
        "hits": trimmed,
    }


def remote_islamic_search(
    query: str,
    *,
    source: str = "all",
    lang: str = "en",
    limit: int = 10,
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Query live Turath (Shamela), HadeethEnc, and IslamHouse APIs without local DB bloat."""
    cleaned_q = query.strip()
    if not cleaned_q:
        return {"query": query, "source": source, "count": 0, "hits": []}
    src_clean = source.strip().lower()
    valid_sources = {"all", "turath", "hadeethenc", "islamhouse"}
    if src_clean not in valid_sources:
        raise ValueError(
            f"Unknown remote source '{source}' (expected: {', '.join(sorted(valid_sources))})"
        )
    cap = max(1, min(limit, 30))
    hits: list[dict[str, Any]] = []
    errors: list[str] = []
    owns_client = client is None
    http = client or httpx.Client(
        timeout=httpx.Timeout(12.0, connect=6.0),
        headers={"User-Agent": "rag-manager-islamic-remote/0.1"},
    )
    try:
        if src_clean in ("all", "turath"):
            try:
                resp = http.get(
                    "https://api.turath.io/search",
                    params={"q": cleaned_q, "ver": 3},
                )
                resp.raise_for_status()
                data = resp.json()
                for row in (data.get("data") or [])[:cap]:
                    if isinstance(row, dict):
                        hits.append(
                            {
                                "source": "turath.io",
                                "book_id": row.get("book_id"),
                                "page_id": row.get("page_id"),
                                "author_id": row.get("author_id"),
                                "text": row.get("text"),
                            }
                        )
            except Exception as exc:
                errors.append(f"turath: {exc}")

        if src_clean in ("all", "hadeethenc"):
            try:
                cats_url = ISLAMIC_PACKS["starter_packs"]["hadeethenc_cats_template"].format(
                    lang=lang
                )
                c_resp = http.get(cats_url)
                c_resp.raise_for_status()
                cats = c_resp.json()
                needle = cleaned_q.lower()
                if isinstance(cats, list):
                    for c in cats:
                        if isinstance(c, dict) and needle in str(c.get("title") or "").lower():
                            hits.append(
                                {
                                    "source": "hadeethenc",
                                    "type": "category",
                                    "language": lang,
                                    "id": c.get("id"),
                                    "title": c.get("title"),
                                }
                            )
                            if len(hits) >= cap * 2:
                                break
            except Exception as exc:
                errors.append(f"hadeethenc: {exc}")

        if src_clean in ("all", "islamhouse"):
            try:
                tree_url = ISLAMIC_PACKS["starter_packs"]["islamhouse_tree_template"].format(
                    lang=lang
                )
                ih_resp = http.get(tree_url)
                ih_resp.raise_for_status()
                needle = cleaned_q.lower()

                def _walk_ih(node: Any) -> None:
                    if len(hits) >= cap * 3:
                        return
                    if isinstance(node, list):
                        for item in node:
                            _walk_ih(item)
                    elif isinstance(node, dict):
                        title = str(node.get("title") or "")
                        if needle in title.lower():
                            hits.append(
                                {
                                    "source": "islamhouse",
                                    "type": "category",
                                    "language": lang,
                                    "id": node.get("id"),
                                    "title": title,
                                }
                            )
                        subs = node.get("sub_categories")
                        if isinstance(subs, list):
                            _walk_ih(subs)

                _walk_ih(ih_resp.json())
            except Exception as exc:
                errors.append(f"islamhouse: {exc}")
    finally:
        if owns_client:
            http.close()

    return {
        "query": cleaned_q,
        "source": src_clean,
        "lang": lang,
        "count": len(hits[:cap]),
        "hits": hits[:cap],
        "errors": errors,
    }
