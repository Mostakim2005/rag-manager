"""Declarative catalog of verified Islamic datasets and zero-build MCP servers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_DATASETS_DIR = Path(r"E:\Books\Islam\_datasets")

# Hard guard: only these core Hadith collections are ever vector-embedded locally.
CORE_HADITH_ALLOWED_FILES: frozenset[str] = frozenset(
    {
        "nawawi40.json",
        "riyad_assalihin.json",
    }
)


@dataclass(frozen=True, slots=True)
class DatasetAsset:
    """Single downloadable dataset file or edition template."""

    asset_id: str
    pack: str
    subdir: str
    filename: str
    url: str
    languages: tuple[str, ...]
    embed_policy: str  # "embed_curated" | "download_only"
    domain: str
    notes: str = ""


ISLAMIC_PACKS: dict[str, dict[str, Any]] = {
    "quran": {
        "description": "Quran Arabic Uthmani + Saheeh International (EN) + Muhiuddin Khan (BN)",
        "embed_policy": "embed_curated",
        "assets": [
            DatasetAsset(
                asset_id="quran_ar_uthmani",
                pack="quran",
                subdir="quran",
                filename="ara-quranuthmanienc.json",
                url="https://cdn.jsdelivr.net/gh/fawazahmed0/quran-api@1/editions/ara-quranuthmanienc.json",
                languages=("ar",),
                embed_policy="embed_curated",
                domain="Quran",
                notes="Tanzil-verified Uthmani Arabic script.",
            ),
            DatasetAsset(
                asset_id="quran_en_sahih",
                pack="quran",
                subdir="quran",
                filename="eng-ummmuhammad.json",
                url="https://cdn.jsdelivr.net/gh/fawazahmed0/quran-api@1/editions/eng-ummmuhammad.json",
                languages=("en",),
                embed_policy="embed_curated",
                domain="Quran",
                notes="Saheeh International English translation.",
            ),
            DatasetAsset(
                asset_id="quran_bn_muhiuddin",
                pack="quran",
                subdir="quran",
                filename="ben-muhiuddinkhan.json",
                url="https://cdn.jsdelivr.net/gh/fawazahmed0/quran-api@1/editions/ben-muhiuddinkhan.json",
                languages=("bn",),
                embed_policy="embed_curated",
                domain="Quran",
                notes="Muhiuddin Khan Bengali translation.",
            ),
        ],
    },
    "tafsir": {
        "description": "Key Tafsir (Ibn Kathir EN + Bengali Ibn Kathir) per surah JSON (1..114)",
        "embed_policy": "embed_curated",
        "editions": [
            {
                "slug": "en-tafisr-ibn-kathir",
                "language": "en",
                "title": "Tafsir Ibn Kathir (English)",
            },
            {
                "slug": "bn-tafseer-ibn-e-kaseer",
                "language": "bn",
                "title": "Tafseer Ibn Kathir (Bengali)",
            },
        ],
        "url_template": "https://cdn.jsdelivr.net/gh/spa5k/tafsir_api@main/tafsir/{slug}/{surah}.json",
        "fallback_url_template": (
            "https://raw.githubusercontent.com/spa5k/tafsir_api/main/tafsir/{slug}/{surah}.json"
        ),
    },
    "hadith_core": {
        "description": "Core Hadith subset ONLY for local embedding (40 Nawawi + Riyad as-Salihin)",
        "embed_policy": "embed_curated",
        "assets": [
            DatasetAsset(
                asset_id="hadith_nawawi40",
                pack="hadith_core",
                subdir="hadith_core",
                filename="nawawi40.json",
                url="https://raw.githubusercontent.com/AhmedBaset/hadith-json/main/db/by_book/forties/nawawi40.json",
                languages=("ar", "en"),
                embed_policy="embed_curated",
                domain="Hadith",
                notes="40 Hadith an-Nawawi (Arabic + English).",
            ),
            DatasetAsset(
                asset_id="hadith_riyad",
                pack="hadith_core",
                subdir="hadith_core",
                filename="riyad_assalihin.json",
                url="https://raw.githubusercontent.com/AhmedBaset/hadith-json/main/db/by_book/other_books/riyad_assalihin.json",
                languages=("ar", "en"),
                embed_policy="embed_curated",
                domain="Hadith",
                notes="Riyad as-Salihin (Arabic + English).",
            ),
        ],
    },
    "hadith_full": {
        "description": (
            "Download-ONLY full Kutub al-Sittah SQLite FTS5 databases (AR/EN/BN) + JSON backup; "
            "never vector-embedded locally."
        ),
        "embed_policy": "download_only",
        "fts5_manifest_url": "https://ismailhosenismailjames.github.io/compressed_hadith_sqlite/all_info.json",
        "fts5_base_url": "https://ismailhosenismailjames.github.io/compressed_hadith_sqlite",
        "fts5_languages": ("ara", "eng", "ben"),
        "fts5_books": ("bukhari", "muslim", "abudawud", "tirmidhi", "nasai", "ibnmajah"),
        "assets": [
            DatasetAsset(
                asset_id="hadith_json_bukhari",
                pack="hadith_full",
                subdir="hadith_json",
                filename="bukhari.json",
                url="https://raw.githubusercontent.com/AhmedBaset/hadith-json/main/db/by_book/the_9_books/bukhari.json",
                languages=("ar", "en"),
                embed_policy="download_only",
                domain="Hadith",
            ),
            DatasetAsset(
                asset_id="hadith_json_muslim",
                pack="hadith_full",
                subdir="hadith_json",
                filename="muslim.json",
                url="https://raw.githubusercontent.com/AhmedBaset/hadith-json/main/db/by_book/the_9_books/muslim.json",
                languages=("ar", "en"),
                embed_policy="download_only",
                domain="Hadith",
            ),
        ],
    },
    "lexicons": {
        "description": (
            "Download-ONLY Arabic dictionaries & morphology (Hans Wehr, Lane's Lexicon, "
            "Arramooz, Quran Morphology, plus Bangla word-by-word Quran SQL)"
        ),
        "embed_policy": "download_only",
        "assets": [
            DatasetAsset(
                asset_id="lex_hanswehr",
                pack="lexicons",
                subdir="lexicons",
                filename="hanswehr.sqlite",
                url="https://github.com/GibreelAbdullah/HansWehrDictionary/releases/latest/download/hanswehr.sqlite",
                languages=("ar", "en"),
                embed_policy="download_only",
                domain="Arabic Lexicon",
                notes="Hans Wehr Arabic-English Dictionary SQLite (~16.7 MB).",
            ),
            DatasetAsset(
                asset_id="lex_lane",
                pack="lexicons",
                subdir="lexicons",
                filename="lanelexicon.sqlite",
                url="https://github.com/GibreelAbdullah/LaneLexicon/releases/latest/download/lanelexicon.sqlite",
                languages=("ar", "en"),
                embed_policy="download_only",
                domain="Arabic Lexicon",
                notes="Lane's Classical Arabic-English Lexicon SQLite (~101.5 MB).",
            ),
            DatasetAsset(
                asset_id="lex_arramooz",
                pack="lexicons",
                subdir="lexicons",
                filename="arabicdictionary.sqlite",
                url="https://raw.githubusercontent.com/linuxscout/arramooz-pysqlite/master/arramooz/data/arabicdictionary.sqlite",
                languages=("ar",),
                embed_policy="download_only",
                domain="Arabic Lexicon",
                notes="Arramooz Alwaseet Arabic morphological dictionary SQLite (~17.4 MB).",
            ),
            DatasetAsset(
                asset_id="lex_quran_morphology",
                pack="lexicons",
                subdir="lexicons",
                filename="quran-morphology.txt",
                url="https://raw.githubusercontent.com/mustafa0x/quran-morphology/master/quran-morphology.txt",
                languages=("ar",),
                embed_policy="download_only",
                domain="Arabic Lexicon",
                notes="Cleaned Quranic Arabic Corpus v0.4 morphology + roots (~6.3 MB).",
            ),
            DatasetAsset(
                asset_id="lex_quran_wbw_bn_sql",
                pack="lexicons",
                subdir="lexicons",
                filename="quranapp_combined_result.sql",
                url="https://raw.githubusercontent.com/oazabir/QuranApp/master/sql/Combined%20Result.sql",
                languages=("ar", "en", "bn"),
                embed_policy="download_only",
                domain="Arabic Lexicon",
                notes="QuranApp SQL helper / reference for Bangla word-by-word meanings.",
            ),
        ],
    },
    "dua_seerah": {
        "description": "Download-ONLY Duas (Hisn al-Muslim AR/EN) and chronological Seerah JSON",
        "embed_policy": "download_only",
        "assets": [
            DatasetAsset(
                asset_id="dua_hisn_ar",
                pack="dua_seerah",
                subdir="dua",
                filename="hisn.json",
                url="https://raw.githubusercontent.com/asellam/HisnElMuslim/master/hisn.json",
                languages=("ar",),
                embed_policy="download_only",
                domain="Dua",
            ),
            DatasetAsset(
                asset_id="dua_hisn_en",
                pack="dua_seerah",
                subdir="dua",
                filename="husn_en.json",
                url="https://raw.githubusercontent.com/wafaaelmaandy/Hisn-Muslim-Json/master/husn_en.json",
                languages=("ar", "en"),
                embed_policy="download_only",
                domain="Dua",
            ),
            DatasetAsset(
                asset_id="dua_hisn_xml",
                pack="dua_seerah",
                subdir="dua",
                filename="hisnul.xml",
                url="https://raw.githubusercontent.com/khalid-hussain/hisnulMuslimDB/master/hisnul.xml",
                languages=("ar", "en"),
                embed_policy="download_only",
                domain="Dua",
            ),
            DatasetAsset(
                asset_id="seerah_timeline",
                pack="dua_seerah",
                subdir="seerah",
                filename="seerah.json",
                url="https://raw.githubusercontent.com/OpenIslam/seerah-timeline/master/data/seerah.json",
                languages=("en",),
                embed_policy="download_only",
                domain="Seerah",
            ),
        ],
    },
    "starter_packs": {
        "description": (
            "Download-ONLY selective Fiqh, Fatwa, Islamic History & Islamic Politics starter pack "
            "(IslamHouse v3 + HadeethEnc v1 + optional Turath classical book IDs)"
        ),
        "embed_policy": "download_only",
        "islamhouse_tree_template": "https://api3.islamhouse.com/v3/paV29H2gm56kvLP/main/get-categories-tree/{lang}/json",
        "islamhouse_items_template": (
            "https://api3.islamhouse.com/v3/paV29H2gm56kvLP/main/get-category-items/"
            "{cat_id}/showall/{lang}/showall/1/25/json"
        ),
        "hadeethenc_cats_template": "https://hadeethenc.com/api/v1/categories/list/?language={lang}",
        "hadeethenc_list_template": (
            "https://hadeethenc.com/api/v1/hadeeths/list/?language={lang}&category_id={cat_id}&page=1&per_page=25"
        ),
        "turath_book_template": "https://api.turath.io/book?id={book_id}&include=indexes&ver=3",
        "keywords": (
            "fiqh",
            "jurisprudence",
            "fatwa",
            "history",
            "seerah",
            "biography",
            "politic",
            "governance",
            "state",
            "caliph",
            "economics",
            "aqeedah",
            "creed",
        ),
    },
}


def describe_islamic_packs() -> list[dict[str, Any]]:
    """Return human- and JSON-friendly metadata for each downloadable Islamic pack."""
    out: list[dict[str, Any]] = []
    for name, cfg in ISLAMIC_PACKS.items():
        assets = cfg.get("assets", [])
        out.append(
            {
                "pack": name,
                "description": cfg["description"],
                "embed_policy": cfg["embed_policy"],
                "asset_count": len(assets),
                "assets": [
                    {
                        "asset_id": a.asset_id,
                        "subdir": a.subdir,
                        "filename": a.filename,
                        "languages": list(a.languages),
                        "domain": a.domain,
                    }
                    for a in assets
                ],
            }
        )
    return out


def build_external_mcp_bundle(
    *,
    rag_manager_url: str = "http://127.0.0.1:27130/mcp",
    rag_manager_token: str = "<RAG_MANAGER_BEARER_TOKEN>",
) -> dict[str, Any]:
    """Generate ready-to-wire MCP server entries for verified Islamic MCPs & APIs."""
    return {
        "mcpServers": {
            "rag-manager": {
                "type": "http",
                "url": rag_manager_url,
                "headers": {"Authorization": f"Bearer {rag_manager_token}"},
                "notes": (
                    "Local curated cluster='islamic' + offline rag_islamic_lookup "
                    "(E:\\Books\\Islam\\_datasets) + live rag_islamic_remote_search "
                    "(Turath/Shamela, HadeethEnc, IslamHouse)"
                ),
            },
            "quran-official": {
                "serverUrl": "https://mcp.quran.ai",
                "notes": (
                    "Verified live Quran.com Streamable HTTP MCP "
                    "(50+ translations, morphology, Mushaf, Tafsir)."
                ),
            },
        },
        "live_rest_apis": {
            "turath": "https://api.turath.io/search?q=<query>&ver=3",
            "hadeethenc": "https://hadeethenc.com/api/v1/categories/list/?language=<ar|en|bn>",
            "islamhouse": (
                "https://api3.islamhouse.com/v3/paV29H2gm56kvLP/main/"
                "get-categories-tree/<ar|en|bn>/json"
            ),
        },
        "optional_manual_repos": {
            "dorar-hadith-mcp": (
                "https://github.com/ibnsaleem29/dorar-hadith-mcp (Claude .mcpb bundle)"
            ),
            "islamqa-mcp": (
                "https://github.com/ovehbe/islamqa-mcp (requires OpenAI embeddings build)"
            ),
        },
        "separate_external_dbs_dir": str(DEFAULT_DATASETS_DIR / "external_dbs"),
        "notes": (
            "External pre-embedded databases (HuggingFace or OpenAI-embedded SQLite DBs) "
            "go in separate_external_dbs_dir and never merge into rag_manager.sqlite3."
        ),
    }
