"""Model-agnostic Stage 3 / Stage 4 book selector backed by Database Manager AAII.

Classifies pending books by structure (`conceptual_dense`, `massive_or_drill`,
`concise`, `islamic_verse`) and matches any current or future model using
Database Manager's AA Intelligence Index + model-specific quirk guards in
``scripts/kg_model_routing.json``. When a model's preferred bucket is empty (or
its AAII / quirks disqualify remaining books), it stops cleanly rather than
routing unsuitable books.

Usage:
  uv run python scripts/select_kg_books.py --stage summary_ontology --model opencode:muse-ember-1.1 --effort xhigh --limit 5 --json
  uv run python scripts/select_kg_books.py --stage summary_ontology --model antigravity:gemini-4-hydrogen --effort high --limit 5
  uv run python scripts/select_kg_books.py --stage summary_ontology --model deepseek-harness:subq-savant-1.4 --effort high --limit 5
  uv run python scripts/select_kg_books.py --stage raptor --model opencode:hy-4-flash --effort high --limit 10
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from rag_manager.clusters import parse_cluster_filter
from rag_manager.config import RagConfig
from rag_manager.kg_pipeline import KgPipelineManager
from rag_manager.service import RagService

ROUTING_CONFIG_PATH = Path(__file__).resolve().with_name("kg_model_routing.json")
EFFORT_ORDER = {"none": 0, "low": 1, "medium": 2, "high": 3, "xhigh": 4, "max": 5, "default": 2}
CLUSTER_ORDER = {"academic": 0, "cognition": 1, "general": 2, "islamic": 3}


def _load_routing_config(path: Path = ROUTING_CONFIG_PATH) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _resolve_db_manager_root() -> Path | None:
    env_dir = os.environ.get("DATABASE_MANAGER_DIR")
    if env_dir and Path(env_dir).is_dir():
        return Path(env_dir)

    reg_path = Path.home() / ".local" / "share" / "ecosystem-registry.json"
    if reg_path.is_file():
        try:
            reg = json.loads(reg_path.read_text(encoding="utf-8"))
            repo = ((reg.get("apps") or {}).get("databaseManager") or {}).get("repo")
            if repo and Path(repo).is_dir():
                return Path(repo)
        except Exception:
            pass

    default_dir = Path.home() / "Documents" / "Agentic Harness" / "Database Manager"
    return default_dir if default_dir.is_dir() else None


def lookup_aa_index(
    model_name: str,
    effort: str,
    routing_cfg: dict[str, Any],
) -> tuple[float | None, str]:
    """Query Database Manager's ai_explorer for AA Intelligence Index, with JSON fallback."""
    model_norm = model_name.strip().lower()
    effort_norm = effort.strip().lower() or "default"
    model_entry = (routing_cfg.get("models") or {}).get(model_norm, {})

    aliases: list[str] = list(model_entry.get("db_manager_aliases") or [])
    bare = model_norm.split(":", 1)[-1]
    for candidate in (model_norm, bare, bare.replace("-", " ")):
        if candidate and candidate not in aliases:
            aliases.append(candidate)

    db_root = _resolve_db_manager_root()
    if db_root is not None and (db_root / "src" / "ai_explorer.py").is_file():
        src_dir = str(db_root / "src")
        if src_dir not in sys.path:
            sys.path.insert(0, src_dir)
        try:
            import ai_explorer  # type: ignore[import-not-found]

            catalog = ai_explorer.load_catalog(ai_explorer.AI_JSON)
            models = catalog.get("models") or []
            variants = ai_explorer.flatten_variants(models, include_synthetic=False)

            eff_target = ai_explorer.normalize_effort_name(effort_norm)
            for alias in aliases:
                al = alias.lower()
                # Prefer exact model_id or name match + exact effort match
                exact = [
                    v
                    for v in variants
                    if (v.get("model_id", "").lower() == al or v.get("name", "").lower() == al)
                    and ai_explorer.normalize_effort_name(v.get("effort")) == eff_target
                    and v.get("aa_index") is not None
                ]
                if not exact:
                    exact = [
                        v
                        for v in variants
                        if (al in v.get("model_id", "").lower() or al in v.get("name", "").lower())
                        and ai_explorer.normalize_effort_name(v.get("effort")) == eff_target
                        and v.get("aa_index") is not None
                    ]
                if not exact:
                    # Try default variant for non-tiered models (e.g. hy4-flash)
                    exact = [
                        v
                        for v in variants
                        if (al in v.get("model_id", "").lower() or al in v.get("name", "").lower())
                        and ai_explorer.normalize_effort_name(v.get("effort")) == "default"
                        and v.get("aa_index") is not None
                    ]
                if exact:
                    best = max(exact, key=lambda x: float(x["aa_index"]))
                    return float(best["aa_index"]), f"database_manager ({best.get('display_label')})"
        except Exception:
            pass

    fb_map = model_entry.get("fallback_aa_index_by_effort") or {}
    if effort_norm in fb_map:
        return float(fb_map[effort_norm]), "kg_model_routing.json (fallback)"
    if fb_map:
        first_eff = next(iter(fb_map))
        return float(fb_map[first_eff]), f"kg_model_routing.json (fallback:{first_eff})"
    return None, "unlisted"


def classify_book_profile(book: dict[str, Any], routing_cfg: dict[str, Any]) -> str:
    """Classify a pending book into a model-agnostic structural profile."""
    cluster = str(book.get("cluster") or "general").strip().lower()
    if cluster == "islamic":
        return "islamic_verse"
    l0 = int(book.get("raptor_nodes") or 0)
    if l0 <= 15:
        return "concise"
    title_l = str(book.get("title") or "").lower()
    drill_kws = tuple(routing_cfg.get("drill_or_massive_keywords") or ())
    if l0 >= 55 or any(kw in title_l for kw in drill_kws):
        return "massive_or_drill"
    return "conceptual_dense"


def resolve_model_policy(
    *,
    stage: str,
    model_name: str,
    effort: str,
    profile_override: str,
    routing_cfg: dict[str, Any],
) -> dict[str, Any]:
    """Determine allowed book profiles, AAII verdict, and quirk warnings for any model."""
    model_norm = model_name.strip().lower()
    effort_norm = effort.strip().lower() or "default"
    models = routing_cfg.get("models") or {}
    entry = models.get(model_norm)
    if entry is None:
        # Also allow bare model name lookup (e.g. "muse-ember-1.1")
        bare = model_norm.split(":", 1)[-1]
        for k, v in models.items():
            if k.split(":", 1)[-1] == bare:
                entry = v
                model_norm = k
                break
    is_known = entry is not None
    entry = entry or {}

    aa_index, aa_source = lookup_aa_index(model_norm, effort_norm, routing_cfg)

    if stage == "raptor":
        min_aa = float((routing_cfg.get("stage3") or {}).get("min_aa_index", 22.0))
        avoid_map = (routing_cfg.get("stage3") or {}).get("avoid_variants") or {}
        variant_key = f"{model_norm}:{effort_norm}"
        if variant_key in avoid_map:
            return {
                "eligible": False,
                "stop_reason": avoid_map[variant_key],
                "aa_index": aa_index,
                "aa_source": aa_source,
                "allowed_profiles": [],
                "max_l0": None,
                "quirks": entry.get("quirks", ""),
                "is_known": is_known,
            }
        if aa_index is not None and aa_index < min_aa:
            return {
                "eligible": False,
                "stop_reason": f"{model_norm} ({effort_norm}) AA Index {aa_index:.1f} is below Stage 3 floor ({min_aa:.1f}).",
                "aa_index": aa_index,
                "aa_source": aa_source,
                "allowed_profiles": [],
                "max_l0": None,
                "quirks": entry.get("quirks", ""),
                "is_known": is_known,
            }
        return {
            "eligible": True,
            "stop_reason": None,
            "aa_index": aa_index,
            "aa_source": aa_source,
            "allowed_profiles": ["all"],
            "max_l0": None,
            "quirks": entry.get("quirks", ""),
            "is_known": is_known,
        }

    # Stage 4 (summary_ontology)
    min_effort = str(entry.get("min_effort") or "").lower()
    if min_effort and EFFORT_ORDER.get(effort_norm, 0) < EFFORT_ORDER.get(min_effort, 0):
        return {
            "eligible": False,
            "stop_reason": (
                f"{model_norm} at effort='{effort_norm}' is blocked for Stage 4 "
                f"(minimum required effort='{min_effort}': {entry.get('quirks', '')})."
            ),
            "aa_index": aa_index,
            "aa_source": aa_source,
            "allowed_profiles": [],
            "max_l0": entry.get("max_l0"),
            "quirks": entry.get("quirks", ""),
            "is_known": is_known,
        }

    s4_profiles = routing_cfg.get("stage4_profiles") or {}
    high_tier = float(routing_cfg.get("high_tier_aa_threshold", 48.0))

    if profile_override != "auto":
        if profile_override == "all":
            allowed = ["conceptual_dense", "massive_or_drill", "concise"]
        else:
            allowed = [p.strip() for p in profile_override.split(",") if p.strip()]
    elif is_known:
        allowed = list(entry.get("stage4_profiles") or [])
    elif aa_index is not None:
        # Model-agnostic AA Intelligence Index routing for any future model
        if aa_index >= high_tier:
            allowed = ["conceptual_dense", "massive_or_drill", "concise"]
        else:
            allowed = [
                pname
                for pname in ("conceptual_dense", "massive_or_drill", "concise")
                if aa_index >= float(s4_profiles[pname]["min_aa_index"])
            ]
    else:
        # Brand-new unknown model not yet in Database Manager -> safe trial on concise/conceptual
        allowed = ["concise", "conceptual_dense"]

    # Enforce per-profile minimum AA Index when AA Index is known
    if aa_index is not None and allowed:
        filtered: list[str] = []
        for pname in allowed:
            p_min = float((s4_profiles.get(pname) or {}).get("min_aa_index", 0.0))
            if aa_index >= p_min:
                filtered.append(pname)
        allowed = filtered

    if not allowed:
        reason = (
            f"{model_norm} ({effort_norm}, AA={aa_index if aa_index is not None else 'unknown'}) "
            f"has no eligible Stage 4 profiles. {entry.get('quirks', '')}".strip()
        )
        return {
            "eligible": False,
            "stop_reason": reason,
            "aa_index": aa_index,
            "aa_source": aa_source,
            "allowed_profiles": [],
            "max_l0": entry.get("max_l0"),
            "quirks": entry.get("quirks", ""),
            "is_known": is_known,
        }

    return {
        "eligible": True,
        "stop_reason": None,
        "aa_index": aa_index,
        "aa_source": aa_source,
        "allowed_profiles": allowed,
        "max_l0": entry.get("max_l0"),
        "quirks": entry.get("quirks", ""),
        "is_known": is_known,
        "unlisted_warning": (
            "Model not found in Database Manager or kg_model_routing.json; "
            "defaulting to concise/conceptual trial. Register AAII via llm upsert for exact routing."
            if not is_known and aa_index is None
            else None
        ),
    }


def select_next_kg_books(
    *,
    stage: str,
    model_name: str,
    effort: str = "high",
    cluster: str = "",
    profile: str = "auto",
    limit: int = 1,
    svc: RagService | None = None,
) -> dict[str, Any]:
    """Select the next pending Stage 3 or Stage 4 books suited to the active model."""
    routing_cfg = _load_routing_config()
    policy = resolve_model_policy(
        stage=stage,
        model_name=model_name,
        effort=effort,
        profile_override=profile,
        routing_cfg=routing_cfg,
    )

    owns_svc = svc is None
    if svc is None:
        svc = RagService(RagConfig.from_environment())
    try:
        mgr = KgPipelineManager(svc)
        books = mgr.list_books()
    finally:
        if owns_svc:
            svc.close()

    allowed_clusters = parse_cluster_filter(cluster or None)
    if allowed_clusters is not None:
        cset = set(allowed_clusters)
        books = [b for b in books if str(b.get("cluster") or "general").lower() in cset]

    if stage == "raptor":
        pending = [
            b
            for b in books
            if b.get("text_quality") == "ok" and int(b.get("raptor_nodes") or 0) == 0
        ]
        pending.sort(
            key=lambda b: (
                CLUSTER_ORDER.get(str(b.get("cluster") or "general").lower(), 9),
                0 if int(b.get("text_chunks") or 0) >= 200 else 1,
                -int(b.get("text_chunks") or 0),
                str(b.get("title") or ""),
            )
        )
        if not policy["eligible"]:
            return {
                "ok": True,
                "stage": stage,
                "model": model_name,
                "effort": effort,
                "policy": policy,
                "selected": [],
                "pending_total": len(pending),
                "message": policy["stop_reason"],
            }
        chosen = pending[: max(1, limit)]
        return {
            "ok": True,
            "stage": stage,
            "model": model_name,
            "effort": effort,
            "policy": policy,
            "selected": chosen,
            "pending_total": len(pending),
            "message": "Selected Stage 3 books." if chosen else "All clean Stage 3 books complete!",
        }

    # Stage 4: summary_ontology
    pending = [
        b
        for b in books
        if int(b.get("raptor_nodes") or 0) > 0 and int(b.get("ontology_done") or 0) == 0
    ]

    profile_counts: dict[str, int] = {}
    for b in pending:
        bp = classify_book_profile(b, routing_cfg)
        b["_book_profile"] = bp
        profile_counts[bp] = profile_counts.get(bp, 0) + 1

    if not policy["eligible"]:
        return {
            "ok": True,
            "stage": stage,
            "model": model_name,
            "effort": effort,
            "policy": policy,
            "selected": [],
            "pending_by_profile": profile_counts,
            "message": policy["stop_reason"],
        }

    allowed_profiles = list(policy["allowed_profiles"])
    # Include islamic_verse ONLY if user explicitly filtered to islamic cluster
    if allowed_clusters is not None and "islamic" in allowed_clusters:
        if "islamic_verse" not in allowed_profiles:
            allowed_profiles.append("islamic_verse")

    max_l0 = policy.get("max_l0")
    eligible_books: list[dict[str, Any]] = []
    for b in pending:
        bp = b["_book_profile"]
        if bp not in allowed_profiles:
            continue
        if max_l0 is not None and int(b.get("raptor_nodes") or 0) > int(max_l0):
            continue
        eligible_books.append(b)

    prof_rank = {p: i for i, p in enumerate(allowed_profiles)}
    eligible_books.sort(
        key=lambda b: (
            prof_rank.get(b["_book_profile"], 99),
            CLUSTER_ORDER.get(str(b.get("cluster") or "general").lower(), 9),
            -int(b.get("text_chunks") or 0),
            str(b.get("title") or ""),
        )
    )

    chosen = eligible_books[: max(1, limit)]
    if not chosen:
        msg = (
            f"STOP: No pending Stage 4 books remain in preferred bucket(s) {allowed_profiles} "
            f"for {model_name} ({effort}). Remaining pending counts by profile: {profile_counts}."
        )
    else:
        msg = f"Selected {len(chosen)} book(s) matching {allowed_profiles}."

    return {
        "ok": True,
        "stage": stage,
        "model": model_name,
        "effort": effort,
        "policy": policy,
        "selected": chosen,
        "eligible_total": len(eligible_books),
        "pending_by_profile": profile_counts,
        "message": msg,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Select next Stage 3/4 books matched to model capability & AAII."
    )
    parser.add_argument("--stage", choices=("raptor", "summary_ontology"), default="summary_ontology")
    parser.add_argument("--model", required=True, help="e.g. opencode:muse-ember-1.1")
    parser.add_argument("--effort", default="high")
    parser.add_argument("--cluster", default="")
    parser.add_argument("--profile", default="auto", help="auto | conceptual_dense | massive_or_drill | concise | all")
    parser.add_argument("--limit", type=int, default=5)
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args()

    res = select_next_kg_books(
        stage=args.stage,
        model_name=args.model,
        effort=args.effort,
        cluster=args.cluster,
        profile=args.profile,
        limit=args.limit,
    )
    if args.as_json:
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0

    pol = res["policy"]
    print(f"Stage: {res['stage']} | Model: {res['model']} ({res['effort']}) | AAII: {pol['aa_index']} [{pol['aa_source']}]")
    print(f"Allowed Profiles: {pol['allowed_profiles']} | Max L0: {pol.get('max_l0')}")
    if pol.get("unlisted_warning"):
        print(f"WARNING: {pol['unlisted_warning']}")
    if pol.get("quirks"):
        print(f"Quirks: {pol['quirks']}")
    print(res["message"])
    if res.get("pending_by_profile"):
        print("Pending Queue:", res["pending_by_profile"])
    for i, b in enumerate(res["selected"], 1):
        print(
            f"  {i}. [{b['artifact_id']}] ({b.get('cluster')}/{b.get('domain')}) "
            f"profile={b.get('_book_profile', 'raptor')} L0={b.get('raptor_nodes')} | {b['title']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
