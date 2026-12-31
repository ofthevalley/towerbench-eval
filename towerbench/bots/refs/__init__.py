"""Registry and builder for self-contained TowerBench reference opponent adapters."""
from __future__ import annotations

import importlib
import inspect
from pathlib import Path
from typing import Any

REF_ADAPTERS: dict[str, str] = {
    "crforge-onnx": "towerbench.bots.refs.crforge_onnx:make",
    "ss-bban-1p5": "towerbench.bots.refs.crforge_onnx:make",
    "cryptonite-v0-5": "towerbench.bots.refs.cryptonite_v05:make",
    "cryptonite-v0-6": "towerbench.bots.refs.cryptonite_v05:make_v06",
    "ji-1-0": "towerbench.bots.refs.ji_1_0:make",
    "golemsmash-v1": "towerbench.bots.refs.golemsmash_v1:make",
    "golemsmash-v3": "towerbench.bots.refs.golemsmash_v3:make",
    "kylmaro-u280": "towerbench.bots.refs.planc_entity:make_u280",
    "kylmaro-entityv2": "towerbench.bots.refs.planc_entity:make_entityv2",
    "crrl-ppo-724m-v1": "towerbench.bots.refs.crrl_ppo_724m:make",
    "royalefish-general-12m-v424k-r2": "towerbench.bots.refs.royalefish_12m:make",
    "mastermind-v1": "towerbench.bots.refs.mastermind_v1:make",
    "hog26-specialist-v0-2": "towerbench.bots.refs.hog26_specialist:make_v02",
    "hog26-specialist-v0-1": "towerbench.bots.refs.hog26_specialist:make_v01",
}

__all__ = ["REF_ADAPTERS", "build_reference_roster_entry"]


def build_reference_roster_entry(
    ref_spec: dict[str, Any],
    *,
    tables: str | Path,
    cache_dir: Path | None = None,
    weights_dir: str | Path | None = None,
    offline: bool = False,
) -> dict[str, Any]:
    """Instantiate a reference opponent from its snapshot manifest entry and return a runner roster entry."""
    raw_adapter = str(ref_spec["adapter"])
    adapter = REF_ADAPTERS.get(raw_adapter, raw_adapter)
    mod_name, _, fn_name = adapter.partition(":")
    factory = getattr(importlib.import_module(mod_name), fn_name)
    sig = inspect.signature(factory)
    accepts_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())

    kwargs: dict[str, Any] = {
        "weights_url": ref_spec["weights_url"],
        "sha256": ref_spec.get("weights_sha256"),
        "cache_dir": cache_dir,
        "weights_dir": weights_dir,
        "offline": offline,
    }
    if ref_spec.get("fallback_urls") and (accepts_varkw or "fallback_urls" in sig.parameters):
        kwargs["fallback_urls"] = tuple(ref_spec["fallback_urls"])
    if ref_spec.get("id") and (accepts_varkw or "ref_id" in sig.parameters):
        kwargs["ref_id"] = str(ref_spec["id"])
    if ref_spec.get("source_url"):
        kwargs["source_url"] = ref_spec["source_url"]
    if ref_spec.get("source_sha256"):
        kwargs["source_sha256"] = ref_spec["source_sha256"]
    if ref_spec.get("needs_tables", False):
        kwargs["tables"] = str(tables)
    extra_kwargs = ref_spec.get("adapter_kwargs")
    if isinstance(extra_kwargs, dict):
        for k, v in extra_kwargs.items():
            if accepts_varkw or k in sig.parameters:
                kwargs[k] = v

    bot = factory(**kwargs)
    entry: dict[str, Any] = {
        "id": str(ref_spec["id"]),
        "bot": bot,
        "needs_fields": bool(getattr(bot, "needs_fields", ref_spec.get("needs_fields", False))),
        "hidden_reads": list(getattr(bot, "hidden_reads", ref_spec.get("hidden_reads", ()))),
    }
    if ref_spec.get("native_vocabulary"):
        entry["vocabulary"] = str(ref_spec["native_vocabulary"])
    return entry
