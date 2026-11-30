"""Ecosystem discovery, configuration, and secret loading for RAG Manager."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

ThermalProfileName = Literal["cool", "balanced"]


@dataclass(frozen=True, slots=True)
class ThermalProfile:
    """Thermal and CPU pacing preset for Ollama embedding runs."""

    name: ThermalProfileName
    num_thread: int
    batch_size: int
    delay_ms: int
    image_delay_ms: int
    target_max_freq_mhz: int
    description: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize profile into a JSON-safe dictionary."""
        return {
            "name": self.name,
            "num_thread": self.num_thread,
            "batch_size": self.batch_size,
            "delay_ms": self.delay_ms,
            "image_delay_ms": self.image_delay_ms,
            "target_max_freq_mhz": self.target_max_freq_mhz,
            "description": self.description,
        }


THERMAL_PROFILES: dict[ThermalProfileName, ThermalProfile] = {
    "cool": ThermalProfile(
        name="cool",
        num_thread=6,
        batch_size=4,
        delay_ms=25,
        image_delay_ms=0,
        target_max_freq_mhz=3850,
        description=(
            "Default ~55 C profile: 6 threads, micro-batch 4, 25ms text / 0ms image cooldown."
        ),
    ),
    "balanced": ThermalProfile(
        name="balanced",
        num_thread=6,
        batch_size=8,
        delay_ms=0,
        image_delay_ms=0,
        target_max_freq_mhz=3950,
        description=("Faster <65 C profile: 6 threads, batch 8, zero artificial sleep cooldowns."),
    ),
}


def get_thermal_profile(name: str) -> ThermalProfile:
    """Look up a thermal profile by name, raising ValueError if unknown."""
    key = name.strip().lower()
    for prof_name, profile in THERMAL_PROFILES.items():
        if prof_name == key:
            return profile
    valid = ", ".join(THERMAL_PROFILES)
    raise ValueError(f"Unknown thermal profile '{name}' (expected: {valid})")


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
    fallback_embedding_model: str = ""
    thermal_profile: ThermalProfileName = "cool"
    embed_num_thread: int = 6
    embed_batch_size: int = 4
    embed_delay_ms: int = 25
    embed_image_delay_ms: int = 0
    books_root: Path | None = None
    obsidian_vault_path: Path | None = None
    database_manager_dir: Path | None = None
    anki_connect_url: str = "http://127.0.0.1:8765"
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
        fallback_model = str(models[1]) if isinstance(models, list) and len(models) > 1 else ""

        db_env = os.environ.get("RAG_MANAGER_DB_PATH")
        db_path = Path(db_env) if db_env else (root / "data" / "rag_manager.sqlite3")

        cache_env = os.environ.get("RAG_MANAGER_CACHE_DIR")
        cache_dir = Path(cache_env) if cache_env else (root / "cache")

        books_raw = paths.get("alexandriaBooks") if isinstance(paths, dict) else None
        books_root = Path(str(books_raw)) if books_raw else None

        obs_cfg = apps.get("obsidian", {}) if isinstance(apps, dict) else {}
        obs_raw = obs_cfg.get("vaultPath") if isinstance(obs_cfg, dict) else None
        obsidian_vault_path = Path(str(obs_raw)) if obs_raw else None

        dm_env = os.environ.get("RAG_MANAGER_DB_MANAGER_DIR")
        dm_cfg = apps.get("databaseManager", {}) if isinstance(apps, dict) else {}
        dm_raw = dm_env or (dm_cfg.get("repo") if isinstance(dm_cfg, dict) else None)
        database_manager_dir = Path(str(dm_raw)) if dm_raw else None

        anki_cfg = services.get("ankiConnect", {}) if isinstance(services, dict) else {}
        anki_connect_url = os.environ.get(
            "RAG_MANAGER_ANKICONNECT_URL",
            str(anki_cfg.get("url", "http://127.0.0.1:8765")),
        ).rstrip("/")

        profile = get_thermal_profile(os.environ.get("RAG_MANAGER_THERMAL_PROFILE", "cool"))
        num_thread = max(
            1, int(os.environ.get("RAG_MANAGER_OLLAMA_NUM_THREAD", str(profile.num_thread)))
        )
        batch_size = max(
            1, int(os.environ.get("RAG_MANAGER_EMBED_BATCH_SIZE", str(profile.batch_size)))
        )
        delay_ms = max(0, int(os.environ.get("RAG_MANAGER_EMBED_DELAY_MS", str(profile.delay_ms))))
        image_delay_ms = max(
            0,
            int(os.environ.get("RAG_MANAGER_IMAGE_EMBED_DELAY_MS", str(profile.image_delay_ms))),
        )

        return cls(
            project_root=root,
            db_path=db_path,
            cache_dir=cache_dir,
            ollama_url=ollama_url,
            primary_embedding_model=primary_model,
            fallback_embedding_model=fallback_model,
            thermal_profile=profile.name,
            embed_num_thread=num_thread,
            embed_batch_size=batch_size,
            embed_delay_ms=delay_ms,
            embed_image_delay_ms=image_delay_ms,
            books_root=books_root,
            obsidian_vault_path=obsidian_vault_path,
            database_manager_dir=database_manager_dir,
            anki_connect_url=anki_connect_url,
            registry=registry,
        )
