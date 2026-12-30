"""Declarative wave recipe expander (`research_cli.py wave pack`).

Replaces ad-hoc `/tmp/gen_w*.py` generator scripts with a fast, deterministic,
zero-HTTP spec builder that:
1. Enforces 3-line falsifiable hypotheses (`proposition`, `expected`, `proxy`) or explicit
   `economic_relation` per block;
2. Resolves either explicit field `bindings` or catalog-verified `auto_fields` (`uu=True`,
   `coverage`, `dateCoverage`, `type`) directly from local `catalog_fields.sqlite`;
3. Expands compact `templates` x `params` x `settings_grid` with built-in clone caps;
4. Runs unified `presim_gate.gate_and_rank_document` + `fast_wave.preflight_and_pack` to
   verify 0 lint errors and report exact homogeneous multi-sim batch packing.
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path
import re
from typing import Any

import cache_store
import machine_lib as ml
import research_paths

from . import capabilities, fast_wave, presim_gate
from .runtime import CliError, protect_output

_PLACEHOLDER_RE = re.compile(r"\{([a-zA-Z_][a-zA-Z0-9_]*)\}")

_DEFAULT_REGION_UNIVERSE: dict[str, str] = {
    "USA": "TOP3000",
    "EUR": "TOP2500",
    "CHN": "TOP2000U",
    "GLB": "MINVOL1M",
    "ASI": "MINVOL1M",
    "JPN": "TOP1600",
    "IND": "TOP500",
    "AMR": "TOP600",
    "GBR": "TOP700",
    "DEU": "TOP500",
}


def _format_hypothesis(block: dict[str, Any], top_idea: str) -> tuple[str, str]:
    """Validate and render `(idea, economic_relation)` from a block's 3-line hypothesis."""
    hyp = block.get("hypothesis")
    econ = str(block.get("economic_relation") or block.get("mechanism") or "").strip()
    idea = str(block.get("idea") or top_idea or "").strip()
    if isinstance(hyp, dict):
        prop = str(hyp.get("proposition") or hyp.get("claim") or "").strip()
        exp = str(hyp.get("expected") or hyp.get("direction") or "").strip()
        prx = str(hyp.get("proxy") or hyp.get("rationale") or "").strip()
        missing = [
            name
            for name, val in (("proposition", prop), ("expected", exp), ("proxy", prx))
            if not val
        ]
        if missing:
            raise CliError(
                "INVALID_INPUT",
                f"block {block.get('prefix') or block.get('dataset') or '?'} hypothesis missing {', '.join(missing)}",
                "supply all 3 lines in `hypothesis`: `proposition`, `expected`, and `proxy`",
            )
        rendered_idea = f"1) {prop} | 2) {exp} | 3) {prx}"
        return rendered_idea, econ or f"{prop} ({prx})"
    if isinstance(hyp, str) and hyp.strip():
        return hyp.strip(), econ or hyp.strip()
    if econ or idea:
        return idea or econ, econ or idea
    raise CliError(
        "INVALID_INPUT",
        f"block {block.get('prefix') or block.get('dataset') or '?'} lacks a falsifiable `hypothesis` or `economic_relation`",
        'add `"hypothesis": {"proposition": "...", "expected": "...", "proxy": "..."}` to every block',
    )


def _is_underutilized_record(row: dict[str, Any]) -> bool:
    """Return True if a cached catalog field record carries underutilized / Power Pool eligibility."""
    if row.get("underutilized") is True:
        return True
    for th in row.get("themes") or ():
        tid = th.get("id") if isinstance(th, dict) else str(th)
        tname = (th.get("name") if isinstance(th, dict) else str(th)).lower()
        if tid == "EygJeO4" or "underutilized" in tname or "power pool" in tname:
            return True
    ac = row.get("alphaCount") if "alphaCount" in row else row.get("alpha_count")
    if isinstance(ac, (int, float)) and ac <= 250 and row.get("underutilized") is not False:
        return True
    return False


def _resolve_auto_bindings(
    auto_cfg: dict[str, Any],
    *,
    scope_settings: dict[str, Any],
    default_dataset: str | None,
) -> list[dict[str, Any]]:
    """Select verified fields from local cached catalog scope and build template bindings."""
    ds_target = str(auto_cfg.get("dataset") or default_dataset or "").strip().lower()
    want_type = str(auto_cfg.get("type") or "").strip().upper()
    min_cov = float(auto_cfg.get("min_cov", 0.75) if auto_cfg.get("min_cov") is not None else 0.75)
    min_dcov = float(auto_cfg.get("min_date_cov", 0.90) if auto_cfg.get("min_date_cov") is not None else 0.90)
    req_uu = bool(auto_cfg.get("require_uu", False))
    max_ac = auto_cfg.get("max_ac")
    min_ac = auto_cfg.get("min_ac")
    pattern = re.compile(str(auto_cfg["pattern"]), re.IGNORECASE) if auto_cfg.get("pattern") else None
    exclude_re = re.compile(str(auto_cfg["exclude"]), re.IGNORECASE) if auto_cfg.get("exclude") else None
    limit = max(1, int(auto_cfg.get("limit", 8) or 8))

    scoped = capabilities.cached_field_scope(scope_settings)
    records = scoped.get("records") or ()
    matched: list[str] = []
    for row in records:
        if not isinstance(row, dict):
            continue
        fid = str(row.get("id") or "").strip()
        if not fid:
            continue
        ds_raw = row.get("dataset")
        ds_id = (ds_raw.get("id") if isinstance(ds_raw, dict) else str(ds_raw or "")).strip().lower()
        if ds_target and ds_id != ds_target:
            continue
        ftype = str(row.get("type") or "").strip().upper()
        if want_type and ftype != want_type:
            continue
        cov = row.get("coverage")
        if isinstance(cov, (int, float)) and float(cov) < min_cov:
            continue
        dcov = row.get("dateCoverage") if "dateCoverage" in row else row.get("date_coverage")
        if isinstance(dcov, (int, float)) and float(dcov) < min_dcov:
            continue
        ac = row.get("alphaCount") if "alphaCount" in row else row.get("alpha_count")
        if max_ac is not None and isinstance(ac, (int, float)) and int(ac) > int(max_ac):
            continue
        if min_ac is not None and isinstance(ac, (int, float)) and int(ac) < int(min_ac):
            continue
        if req_uu and not _is_underutilized_record(row):
            continue
        if pattern and not pattern.search(fid):
            continue
        if exclude_re and exclude_re.search(fid):
            continue
        if fid not in matched:
            matched.append(fid)
        if len(matched) >= limit:
            break

    if not matched:
        raise CliError(
            "NOT_FOUND",
            f"auto_fields found 0 cached fields matching dataset={ds_target or '*'} type={want_type or '*'} "
            f"in {scope_settings.get('region')}/{scope_settings.get('universe')}/D{scope_settings.get('delay')}",
            "populate catalog cache with `catalog fields <DATASET> --region ... --universe ...` or relax filters",
        )

    if bool(auto_cfg.get("pair", False)):
        if len(matched) < 2:
            raise CliError(
                "NOT_FOUND",
                f"auto_fields with pair=true needs >=2 matching fields (found {len(matched)}: {matched})",
                "increase `limit` or relax field filters so at least 2 fields match",
            )
        pair_limit = max(1, int(auto_cfg.get("max_pairs", limit) or limit))
        return [{"A": a, "B": b} for a, b in itertools.islice(itertools.combinations(matched, 2), pair_limit)]

    var_name = str(auto_cfg.get("var") or "F").strip()
    return [{var_name: fid, "F": fid} for fid in matched]


def _cartesian_dicts(grid: dict[str, Any] | None) -> list[dict[str, Any]]:
    if not grid:
        return [{}]
    if not isinstance(grid, dict):
        raise CliError("INVALID_INPUT", "params / settings_grid must be a JSON object", "use {key: [v1, v2]}")
    keys = list(grid.keys())
    value_lists = [v if isinstance(v, list) else [v] for v in (grid[k] for k in keys)]
    if any(len(vl) == 0 for vl in value_lists):
        return []
    return [dict(zip(keys, combo)) for combo in itertools.product(*value_lists)]


def _render_template(template: str, ctx: dict[str, Any]) -> str:
    def _sub(match: re.Match[str]) -> str:
        key = match.group(1)
        if key not in ctx:
            raise CliError(
                "INVALID_INPUT",
                f"template placeholder {{{key}}} missing from bindings/params in {template!r}",
                f"available keys: {sorted(ctx.keys())}",
            )
        return str(ctx[key])

    return _PLACEHOLDER_RE.sub(_sub, template)


def expand_recipe_document(recipe: dict[str, Any], *, research_dir: Path | None = None) -> dict[str, Any]:
    """Expand a declarative wave recipe dictionary into a raw `{name, track, arms}` spec document."""
    if not isinstance(recipe, dict):
        raise CliError("INVALID_INPUT", "wave recipe must be a JSON object", "pass a recipe with `blocks`")
    blocks = recipe.get("blocks")
    if not isinstance(blocks, list) or not blocks:
        raise CliError(
            "INVALID_INPUT",
            "wave recipe must contain a non-empty `blocks` list",
            'example: {"name": "w710", "track": "PYRAMID", "blocks": [{"prefix": "b1", ...}]}',
        )

    name = str(recipe.get("name") or "declarative_wave").strip()
    top_track = str(recipe.get("track") or "PYRAMID").strip().upper()
    top_idea = str(recipe.get("idea") or "").strip()
    top_settings = dict(recipe.get("settings") or {}) if isinstance(recipe.get("settings"), dict) else {}

    arms: list[dict[str, Any]] = []
    for b_idx, block in enumerate(blocks, 1):
        if not isinstance(block, dict):
            raise CliError("INVALID_INPUT", f"block #{b_idx} must be a JSON object", "fix recipe block structure")
        reg = str(block.get("region") or top_settings.get("region") or "USA").upper()
        univ = str(
            block.get("universe")
            or top_settings.get("universe")
            or _DEFAULT_REGION_UNIVERSE.get(reg, "TOP3000")
        ).upper()
        delay = int(block.get("delay") if block.get("delay") is not None else top_settings.get("delay", 1))
        dataset = str(block.get("dataset") or "").strip() or None
        prefix = str(block.get("prefix") or dataset or f"{reg.lower()}_b{b_idx}").strip()
        idea_txt, econ_txt = _format_hypothesis(block, top_idea)

        base_settings: dict[str, Any] = {
            "instrumentType": "EQUITY",
            "region": reg,
            "universe": univ,
            "delay": delay,
            "neutralization": "SUBINDUSTRY",
            "decay": 6,
            "truncation": 0.08,
            "pasteurization": "ON",
            "unitHandling": "VERIFY",
            "nanHandling": "OFF",
            "testPeriod": "P1Y",
            **top_settings,
            **(block.get("settings") if isinstance(block.get("settings"), dict) else {}),
        }
        base_settings["region"] = reg
        base_settings["universe"] = univ
        base_settings["delay"] = delay

        raw_templates = block.get("templates") if "templates" in block else (
            [block["template"]] if "template" in block else []
        )
        if not isinstance(raw_templates, list) or not raw_templates or not all(isinstance(t, str) and t.strip() for t in raw_templates):
            raise CliError(
                "INVALID_INPUT",
                f"block {prefix!r} must define `template` or non-empty `templates`",
                'example: `"templates": ["group_zscore(-{F}, {grp})"]`',
            )

        if "bindings" in block:
            raw_bindings = block["bindings"]
            if not isinstance(raw_bindings, list) or not raw_bindings or not all(isinstance(x, dict) for x in raw_bindings):
                raise CliError("INVALID_INPUT", f"block {prefix!r} `bindings` must be a non-empty list of objects", "use `[{\"A\": \"...\"}]`")
            bindings = list(raw_bindings)
        elif "fields" in block:
            flist = [str(f).strip() for f in (block.get("fields") or ()) if str(f).strip()]
            if not flist:
                raise CliError("INVALID_INPUT", f"block {prefix!r} `fields` list is empty", "supply one or more field IDs")
            if bool(block.get("pair_fields", False)):
                bindings = [{"A": a, "B": b} for a, b in itertools.combinations(flist, 2)]
            else:
                bindings = [{"F": f} for f in flist]
        elif isinstance(block.get("auto_fields"), dict):
            bindings = _resolve_auto_bindings(
                block["auto_fields"],
                scope_settings=base_settings,
                default_dataset=dataset,
            )
        else:
            bindings = [{}]

        param_combos = _cartesian_dicts(block.get("params"))
        setting_combos = _cartesian_dicts(block.get("settings_grid"))
        block_cap = int(block["max_arms"]) if block.get("max_arms") is not None else None

        block_arms: list[dict[str, Any]] = []
        seq = 0
        for b_map in bindings:
            for tpl in raw_templates:
                for p_map in param_combos:
                    expr = _render_template(tpl.strip(), {**b_map, **p_map})
                    for s_override in setting_combos:
                        seq += 1
                        eff_settings = {**base_settings, **s_override}
                        arm_doc: dict[str, Any] = {
                            "label": f"{prefix}_{seq:02d}",
                            "expression": expr,
                            "idea": idea_txt,
                            "economic_relation": econ_txt,
                            "settings": eff_settings,
                        }
                        if dataset:
                            arm_doc["dataset"] = dataset
                        if block.get("track"):
                            arm_doc["track"] = str(block["track"]).strip().upper()
                        if block.get("category"):
                            arm_doc["category"] = block["category"]
                        if block.get("family"):
                            arm_doc["family"] = block["family"]
                        block_arms.append(arm_doc)
                        if block_cap is not None and len(block_arms) >= block_cap:
                            break
                    if block_cap is not None and len(block_arms) >= block_cap:
                        break
                if block_cap is not None and len(block_arms) >= block_cap:
                    break
            if block_cap is not None and len(block_arms) >= block_cap:
                break
        arms.extend(block_arms)

    out_doc: dict[str, Any] = {
        "name": name,
        "track": top_track,
        "design": str(recipe.get("design") or "explore"),
        "idea": top_idea or (arms[0]["idea"] if arms else name),
        "arms": arms,
    }
    return out_doc


def cmd_wave_pack(args, _sink=None) -> dict[str, Any]:
    """Expand a declarative recipe JSON, gate/rank offline, verify chunk packing, and emit a ready spec."""
    rdir = Path(getattr(args, "research_dir", None) or research_paths.research_dir()).expanduser().resolve()
    recipe_path = research_paths.resolve_request_path(args.recipe)
    if not recipe_path.is_file():
        raise CliError(
            "NOT_FOUND",
            f"wave recipe not found: {recipe_path}",
            "pass a valid declarative JSON recipe file to `wave pack RECIPE.json`",
        )
    try:
        recipe_doc = json.loads(recipe_path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as exc:
        raise CliError("INVALID_INPUT", f"failed to parse recipe JSON: {exc}", "check UTF-8 JSON syntax") from exc

    expanded = expand_recipe_document(recipe_doc, research_dir=rdir)
    cli_track = getattr(args, "track", None)
    max_ops = int(getattr(args, "max_ops", 8) if getattr(args, "max_ops", None) is not None else 8)
    max_clones_raw = getattr(args, "max_clones", 3)
    max_clones = 3 if max_clones_raw is None else max(0, int(max_clones_raw))
    max_cold_raw = getattr(args, "max_cold_arms", 4)
    max_cold = 4 if max_cold_raw is None else max(0, int(max_cold_raw))
    ignore_beliefs = bool(getattr(args, "ignore_beliefs", False))
    respect_leases = bool(getattr(args, "respect_leases", False))
    lease_owner = getattr(args, "lease_owner", None)

    gate_rep = presim_gate.gate_and_rank_document(
        expanded,
        spec_dir=recipe_path.parent,
        research_dir=rdir,
        track=cli_track,
        max_ops=max_ops,
        require_economic_relation=True,
        block_lit_pyramids=bool(getattr(args, "block_lit", False)),
        check_prior_gate=True,
        check_beliefs=not ignore_beliefs,
        respect_leases=respect_leases,
        lease_owner=lease_owner,
        rank_by_prior=not bool(getattr(args, "no_rank", False)),
        top=getattr(args, "top", None),
        max_clones_per_mechanism=max_clones,
        max_cold_dataset_arms=max_cold,
    )
    gated_doc = gate_rep["gated_document"]
    loaded_arms = fast_wave.load_wave_spec(recipe_path, document=gated_doc) if gate_rep["allowed_arms"] else []
    pack_plan = (
        fast_wave.preflight_and_pack(
            loaded_arms,
            track=cli_track,
            ignore_beliefs=ignore_beliefs,
            respect_leases=respect_leases,
            lease_owner=lease_owner,
            research_dir=rdir,
        )
        if loaded_arms
        else {"scheduled_arms": 0, "batches": [], "lint_rejected": [], "lint_warnings": []}
    )

    out_arg = getattr(args, "emit", None)
    out_written = None
    if out_arg:
        out_path = Path(out_arg).expanduser().resolve()
        protect_output(args, recipe_path)
        if out_path == recipe_path.resolve():
            raise CliError("INVALID_INPUT", "--emit must not overwrite input recipe", "choose a separate spec path")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cache_store.write_json_atomic(out_path, gated_doc, indent=2)
        out_written = str(out_path)

    return {
        "recipe": str(recipe_path),
        "emitted": out_written,
        "expanded_arms": len(expanded["arms"]),
        **gate_rep["summary"],
        "scheduled_arms": pack_plan["scheduled_arms"],
        "batch_count": len(pack_plan["batches"]),
        "batches": [
            {
                "batch_id": b["batch_id"],
                "region": b["region"],
                "universe": b["universe"],
                "tier": b["tier"],
                "arm_count": len(b["arms"]),
            }
            for b in pack_plan["batches"]
        ],
        "ranked": gate_rep["ranked"][:25],
        "rejected": gate_rep["rejected"][:25],
        "warnings": gate_rep["warnings"][:25],
    }
