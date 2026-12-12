"""Ecosystem discovery, configuration, and secret loading for RAG Manager."""

from __future__ import annotations

import json
import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

ThermalProfileName = Literal["cool", "balanced"]
EffortLevel = Literal["none", "low", "medium", "high"]
KgRouteName = Literal["cliproxy", "harness"]
VectorBackendMode = Literal["ram", "ssd", "auto"]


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


def find_liteparse_binary(registry: dict[str, Any] | None = None) -> Path | None:
    """Locate LiteParse ``lit.exe`` via env, ecosystem-registry.json, or PATH."""
    env_bin = os.environ.get("RAG_MANAGER_LITEPARSE_BIN", "").strip()
    if env_bin:
        cand = Path(env_bin)
        if cand.is_file():
            return cand

    reg = registry if registry is not None else load_ecosystem_registry()
    if isinstance(reg, dict):
        toolchains = reg.get("toolchains", {})
        if isinstance(toolchains, dict):
            raw_lit = str(toolchains.get("liteparse") or "").strip()
            if raw_lit and Path(raw_lit).is_file():
                return Path(raw_lit)
        py_pkgs = reg.get("pythonPackages", {})
        if isinstance(py_pkgs, dict):
            doc_pipe = py_pkgs.get("documentMediaPipeline", {})
            if isinstance(doc_pipe, dict):
                uv_tools = doc_pipe.get("uvTools", {})
                if isinstance(uv_tools, dict):
                    raw_uv = str(uv_tools.get("liteparse") or "").strip()
                    if raw_uv and Path(raw_uv).is_file():
                        return Path(raw_uv)

    for cmd in ("lit", "lit.exe"):
        found = shutil.which(cmd)
        if found:
            return Path(found)

    exe_name = "lit.exe" if os.name == "nt" else "lit"
    local_cand = Path.home() / ".local" / "bin" / exe_name
    return local_cand if local_cand.is_file() else None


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
    server_manager_url: str = "http://127.0.0.1:8790"
    llm_provider: Literal["openai", "gemini"] = "openai"
    llm_base_url: str = "http://127.0.0.1:8317/v1"
    llm_model: str = "gemini-3-flash"
    llm_raptor_model: str = ""
    llm_ontology_model: str = ""
    llm_raptor_effort: EffortLevel = "low"
    llm_ontology_effort: EffortLevel = "high"
    llm_raptor_route: KgRouteName = "cliproxy"
    llm_ontology_route: KgRouteName = "cliproxy"
    harness_cmd: str = ""
    llm_api_key: str = ""
    llm_timeout_seconds: float = 60.0
    llm_max_chars_per_chunk: int = 4000
    reranker_enabled: bool = False
    reranker_mode: Literal["http", "local_lexical"] = "local_lexical"
    reranker_url: str = ""
    reranker_model: str = "BAAI/bge-reranker-v2-m3"
    reranker_api_key: str = ""
    reranker_top_n: int = 40
    vector_backend: VectorBackendMode = "auto"
    vector_ssd_threshold_chunks: int = 50_000
    registry: dict[str, Any] = field(default_factory=dict)

    def vector_status(self) -> dict[str, Any]:
        """Describe Tier 2 RAM vs. SSD float16 mmap vector backend configuration."""
        return {
            "backend": self.vector_backend,
            "ssd_threshold_chunks": self.vector_ssd_threshold_chunks,
        }

    def llm_status(self) -> dict[str, Any]:
        """Describe the cloud LLM endpoint without ever exposing its API key."""
        return {
            "provider": self.llm_provider,
            "base_url": self.llm_base_url,
            "model": self.llm_model,
            "raptor_model": self.llm_raptor_model or self.llm_model,
            "ontology_model": self.llm_ontology_model or self.llm_model,
            "api_key_present": bool(self.llm_api_key),
            "local_ollama_llm": False,
        }

    def reranker_status(self) -> dict[str, Any]:
        """Describe the Stage 2 reranker configuration without exposing any API key."""
        return {
            "enabled": self.reranker_enabled,
            "mode": self.reranker_mode,
            "url": self.reranker_url,
            "model": self.reranker_model,
            "api_key_present": bool(self.reranker_api_key),
            "top_n": self.reranker_top_n,
        }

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

        sm_cfg = services.get("serverManager", {}) if isinstance(services, dict) else {}
        server_manager_url = os.environ.get(
            "RAG_MANAGER_SERVER_MANAGER_URL",
            str(sm_cfg.get("url", "http://127.0.0.1:8790")),
        ).rstrip("/")

        cli_cfg = services.get("cliProxyApi", {}) if isinstance(services, dict) else {}
        llm_base_url = os.environ.get(
            "RAG_MANAGER_LLM_BASE_URL",
            str(cli_cfg.get("openaiBase", "http://127.0.0.1:8317/v1")),
        ).rstrip("/")
        provider_raw = os.environ.get("RAG_MANAGER_LLM_PROVIDER", "openai").strip().lower()
        llm_provider: Literal["openai", "gemini"] = (
            "gemini" if provider_raw == "gemini" else "openai"
        )
        llm_model = os.environ.get("RAG_MANAGER_LLM_MODEL", "gemini-3-flash")
        llm_raptor_model = os.environ.get("RAG_MANAGER_RAPTOR_MODEL", "").strip()
        llm_ontology_model = os.environ.get("RAG_MANAGER_ONTOLOGY_MODEL", "").strip()
        raptor_eff_raw = os.environ.get("RAG_MANAGER_RAPTOR_EFFORT", "low").strip().lower()
        llm_raptor_effort: EffortLevel = (
            raptor_eff_raw if raptor_eff_raw in ("none", "low", "medium", "high") else "low"  # type: ignore[assignment]
        )
        onto_eff_raw = os.environ.get("RAG_MANAGER_ONTOLOGY_EFFORT", "high").strip().lower()
        llm_ontology_effort: EffortLevel = (
            onto_eff_raw if onto_eff_raw in ("none", "low", "medium", "high") else "high"  # type: ignore[assignment]
        )
        harness_cmd = os.environ.get("RAG_MANAGER_HARNESS_CMD", "").strip()
        secret_tokens = load_ecosystem_secrets()
        llm_api_key = (
            os.environ.get("RAG_MANAGER_LLM_API_KEY")
            or os.environ.get("GEMINI_API_KEY")
            or secret_tokens.get("cliProxyApi")
            or secret_tokens.get("gemini")
            or ""
        )
        try:
            llm_timeout = float(os.environ.get("RAG_MANAGER_LLM_TIMEOUT", "60"))
        except ValueError:
            llm_timeout = 60.0
        try:
            llm_max_chars = max(500, int(os.environ.get("RAG_MANAGER_LLM_MAX_CHARS", "4000")))
        except ValueError:
            llm_max_chars = 4000

        reranker_enabled = os.environ.get("RAG_MANAGER_RERANKER_ENABLED", "").strip().lower() in {
            "1",
            "true",
            "yes",
        }
        reranker_mode_raw = (
            os.environ.get("RAG_MANAGER_RERANKER_MODE", "local_lexical").strip().lower()
        )
        reranker_mode: Literal["http", "local_lexical"] = (
            "http" if reranker_mode_raw == "http" else "local_lexical"
        )
        reranker_url = os.environ.get("RAG_MANAGER_RERANKER_URL", "").strip().rstrip("/")
        reranker_model = os.environ.get(
            "RAG_MANAGER_RERANKER_MODEL", "BAAI/bge-reranker-v2-m3"
        ).strip()
        reranker_api_key = os.environ.get("RAG_MANAGER_RERANKER_API_KEY", "").strip()
        try:
            reranker_top_n = max(5, int(os.environ.get("RAG_MANAGER_RERANKER_TOP_N", "40")))
        except ValueError:
            reranker_top_n = 40

        vec_backend_raw = os.environ.get("RAG_MANAGER_VECTOR_BACKEND", "auto").strip().lower()
        vector_backend: VectorBackendMode = (
            vec_backend_raw  # type: ignore[assignment]
            if vec_backend_raw in ("ram", "ssd", "auto")
            else "auto"
        )
        try:
            vector_ssd_threshold = max(
                1, int(os.environ.get("RAG_MANAGER_VECTOR_SSD_THRESHOLD", "50000"))
            )
        except ValueError:
            vector_ssd_threshold = 50_000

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
            server_manager_url=server_manager_url,
            llm_provider=llm_provider,
            llm_base_url=llm_base_url,
            llm_model=llm_model,
            llm_raptor_model=llm_raptor_model,
            llm_ontology_model=llm_ontology_model,
            llm_raptor_effort=llm_raptor_effort,
            llm_ontology_effort=llm_ontology_effort,
            harness_cmd=harness_cmd,
            llm_api_key=llm_api_key,
            llm_timeout_seconds=llm_timeout,
            llm_max_chars_per_chunk=llm_max_chars,
            reranker_enabled=reranker_enabled,
            reranker_mode=reranker_mode,
            reranker_url=reranker_url,
            reranker_model=reranker_model,
            reranker_api_key=reranker_api_key,
            reranker_top_n=reranker_top_n,
            vector_backend=vector_backend,
            vector_ssd_threshold_chunks=vector_ssd_threshold,
            registry=registry,
        )
