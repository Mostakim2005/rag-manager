"""Curated Islamic dataset downloader, importer, and offline FTS5/lexicon lookup."""

from __future__ import annotations

from rag_manager.islamic.catalog import (
    CORE_HADITH_ALLOWED_FILES,
    DEFAULT_DATASETS_DIR,
    ISLAMIC_PACKS,
    build_external_mcp_bundle,
    describe_islamic_packs,
)
from rag_manager.islamic.downloader import download_islamic_packs
from rag_manager.islamic.importer import ingest_curated_islamic
from rag_manager.islamic.lookup import islamic_lookup

__all__ = [
    "CORE_HADITH_ALLOWED_FILES",
    "DEFAULT_DATASETS_DIR",
    "ISLAMIC_PACKS",
    "build_external_mcp_bundle",
    "describe_islamic_packs",
    "download_islamic_packs",
    "ingest_curated_islamic",
    "islamic_lookup",
]
