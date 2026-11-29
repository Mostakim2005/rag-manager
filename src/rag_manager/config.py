"""Ecosystem discovery, configuration, and secret loading for RAG Manager."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


def _default_registry_candidates() -> list[Path]:
    candidates: list[Path] = []
    env_path = os.environ.get("LOCAL_ECOSYSTEM_REGISTRY")
    if env_path:
        candidates.append(Path(env_path))
    home = Path.home()
    candidates.append(home / ".local" / "share" / "ecosystem-registry.json")
    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        candidates.append(Path(local_app_data) / "SharedLibraries" / "ecosystem-registry.json")
    return candidates


def _default_secrets_candidates() -> list[Path]:
    candidates: list[Path] = []
    env_path = os.environ.get("LOCAL_ECOSYSTEM_SECRETS")
    if env_path:
        candidates.append(Path(env_path))
    candidates.append(Path.home() / ".local" / "share" / "ecosystem-secrets.json")
    return candidates


def load_ecosystem_registry(path: Path | None = None) -> dict[str, Any]:
    """Load ecosystem-registry.json in discovery priority order, returning {} if absent."""
    candidates = [path] if path is not None else _default_registry_candidates()
    for candidate in candidates:
        if candidate.is_file():
            data = json.loads(candidate.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
    return {}


def load_ecosystem_secrets(path: Path | None = None) -> dict[str, str]:
    """Load service tokens from ecosystem-secrets.json without exposing values in logs."""
    candidates = [path] if path is not None else _default_secrets_candidates()
    for candidate in candidates:
        if candidate.is_file():
            data = json.loads(candidate.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                tokens = data.get("tokens", {})
                if isinstance(tokens, dict):
                    return {str(k): str(v) for k, v in tokens.items()}
    return {}


@dataclass(slots=True)
class RagConfig:
    """Resolved runtime configuration for RAG Manager."""

    project_root: Path
    db_path: Path
    cache_dir: Path
    ollama_url: str = "http://127.0.0.1:11434"
    primary_embedding_model: str = "embeddinggemma-2:440m"
    fallback_embedding_model: str = "embeddinggemma-2:270m"
    embed_num_thread: int = 2
    embed_batch_size: int = 4
    embed_delay_ms: int = 650
    embed_image_delay_ms: int = 1500
    books_root: Path | None = None
    obsidian_vault_path: Path | None = None
    registry: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_environment(cls, project_root: Path | None = None) -> RagConfig:
        """Build configuration from environment overrides and ecosystem-registry.json."""
        root = project_root or Path.cwd()
        registry = load_ecosystem_registry()
        services = registry.get("services", {})
        paths = registry.get("paths", {})
        apps = registry.get("apps", {})

        ollama_cfg = services.get("ollama", {}) if isinstance(services, dict) else {}
        ollama_url = os.environ.get(
            "RAG_MANAGER_OLLAMA_URL",
            str(ollama_cfg.get("url", "http://127.0.0.1:11434")),
        ).rstrip("/")
        primary_model = os.environ.get(
            "RAG_MANAGER_EMBED_MODEL",
            str(ollama_cfg.get("primaryEmbeddingModel", "embeddinggemma-2:440m")),
        )
        models = ollama_cfg.get("models", [])
        fallback_model = (
            str(models[1])
            if isinstance(models, list) and len(models) > 1
            else "embeddinggemma-2:270m"
        )

        db_env = os.environ.get("RAG_MANAGER_DB_PATH")
        db_path = Path(db_env) if db_env else (root / "data" / "rag_manager.sqlite3")

        cache_env = os.environ.get("RAG_MANAGER_CACHE_DIR")
        cache_dir = Path(cache_env) if cache_env else (root / "cache")

        books_raw = paths.get("alexandriaBooks") if isinstance(paths, dict) else None
        books_root = Path(str(books_raw)) if books_raw else None

        obs_cfg = apps.get("obsidian", {}) if isinstance(apps, dict) else {}
        obs_raw = obs_cfg.get("vaultPath") if isinstance(obs_cfg, dict) else None
        obsidian_vault_path = Path(str(obs_raw)) if obs_raw else None

        num_thread = max(1, int(os.environ.get("RAG_MANAGER_OLLAMA_NUM_THREAD", "2")))
        batch_size = max(1, int(os.environ.get("RAG_MANAGER_EMBED_BATCH_SIZE", "4")))
        delay_ms = max(0, int(os.environ.get("RAG_MANAGER_EMBED_DELAY_MS", "650")))
        image_delay_ms = max(0, int(os.environ.get("RAG_MANAGER_IMAGE_EMBED_DELAY_MS", "1500")))

        return cls(
            project_root=root,
            db_path=db_path,
            cache_dir=cache_dir,
            ollama_url=ollama_url,
            primary_embedding_model=primary_model,
            fallback_embedding_model=fallback_model,
            embed_num_thread=num_thread,
            embed_batch_size=batch_size,
            embed_delay_ms=delay_ms,
            embed_image_delay_ms=image_delay_ms,
            books_root=books_root,
            obsidian_vault_path=obsidian_vault_path,
            registry=registry,
        )
