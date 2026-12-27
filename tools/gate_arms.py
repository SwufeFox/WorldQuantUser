#!/usr/bin/env python3
"""Split a proposed batch using the offline prior and cached-PnL gate."""

from argparse import ArgumentTypeError
from collections import Counter
from datetime import datetime, UTC
from html import escape
import json
from pathlib import Path
import re
import sys
from types import SimpleNamespace

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cache_store
from cli_contract import EXIT_CODES, OfflineArgumentParser, run_offline
import machine_lib
import prior_gate
from research_app import book_marginal
from research_app.runtime import protect_output
import research_paths


_JSON_SPACE = re.compile(r"[ \t\r\n]*")
_DECODER = json.JSONDecoder()


def _reason(value):
    value = value.strip()
    if not value:
        raise ArgumentTypeError("override requires a nonempty reason")
    return value


def _cell(value):
    return escape(str(value), quote=False).replace("|", "&#124;").replace("\n", "<br>")


def _evidence(verdict):
    prior_hits = verdict["prior"].get("matches", {})
    if prior_hits:
        return ", ".join(f"{key} ({record['arms']} arms)" for key, record in prior_hits.items())
    dedup = verdict["dedup"]
    if dedup["state"] == "duplicate":
        nearest = dedup["nearest"]
        peer = nearest.get("alpha_id") or f"batch arm {nearest['label']}"
        return f"{peer}, r={nearest['r']:.4f}, {nearest['n_days']} shared days"
    return dedup["state"]


def _report(event, verdicts):
    rows = ["# Batch gate", "", "| Item | Value |", "|---|---|",
            f"| Input | {_cell(event['arms_file'])} |",
            f"| Time (UTC) | {event['recorded_at']} |",
            f"| Arms | {event['arms']} |",
            f"| Allowed | {event['allowed']} |",
            f"| Skipped | {event['skipped']} |",
            f"| Prior hits | {event['prior_only']} |",
            f"| PnL duplicates | {event['dedup_only']} |",
            f"| Override reason | {_cell(event['override'] or '—')} |", "",
            "| Arm | Gate verdict | Final decision | Reason | Evidence |", "|---|---|---|---|---|"]
    for verdict in verdicts:
        decided = "allow (override)" if event["override"] and verdict["decision"] == "skip" else verdict["decision"]
        cells = (verdict["label"], verdict["decision"], decided, verdict["reason"], _evidence(verdict))
        rows.append("| " + " | ".join(map(_cell, cells)) + " |")
    return "\n".join(rows) + "\n"


def _check_inputs(batch, settings):
    if not isinstance(settings, dict):
        raise ValueError("batch settings must be an object")
    shared = machine_lib.normalize_setting_keys(settings)
    inputs = []
    for index, arm in enumerate(batch, 1):
        if not isinstance(arm, dict) or not isinstance(arm.get("settings", {}), dict):
            raise ValueError(f"arm {index} must be an object with optional settings object")
        if "expr" in arm and "expression" in arm and arm["expr"] != arm["expression"]:
            raise ValueError(f"arm {index} has conflicting expr and expression")
        effective = {**shared, **machine_lib.normalize_setting_keys(arm.get("settings", {}))}
        if "decay" in arm:
            effective["decay"] = arm["decay"]
        inputs.append({"label": arm.get("label"), "expr": arm.get("expression", arm.get("expr")),
                       "settings": effective})
    return inputs


def _member_spans(text):
    # Scan a validated JSON object so uninterpreted checkpoint metadata stays byte-exact.
    spans = {}
    pos = _JSON_SPACE.match(text).end() + 1
    while True:
        pos = _JSON_SPACE.match(text, pos).end()
        if text[pos] == "}":
            return spans
        name, pos = _DECODER.raw_decode(text, pos)
        colon = _JSON_SPACE.match(text, pos).end()
        start = _JSON_SPACE.match(text, colon + 1).end()
        _, end = _DECODER.raw_decode(text, start)
        if name in ("arms", "arm_order"):
            if name in spans:
                raise ValueError(f"batch has duplicate {name!r} members")
            spans[name] = (start, end)
        pos = _JSON_SPACE.match(text, end).end()
        if text[pos] == "}":
            return spans
        pos += 1


def _subset_text(text, document, spans, arms):
    if isinstance(document, list):
        return text if arms == document else json.dumps(arms, ensure_ascii=False, indent=2) + "\n"
    replacements = {"arms": arms}
    if "arm_order" in spans:
        labels = {arm["label"] for arm in arms}
        replacements["arm_order"] = [label for label in document["arm_order"] if label in labels]
    patches = sorted((spans[key], value) for key, value in replacements.items() if value != document[key])
    for (start, end), value in reversed(patches):
        rendered = json.dumps(value, ensure_ascii=False, indent=2).replace("\n", "\n  ")
        text = text[:start] + rendered + text[end:]
    return text


def _proposal(document, arms, name):
    if isinstance(document, list):
        result = {"name": name}
        if not any(arm.get("design") for arm in arms):
            result["design"] = "explore"
        return {**result, "arms": arms}
    if document.get("format") != "probe-batch":
        return {**{key: value for key, value in document.items() if key != "arm_order"}, "arms": arms}

    context = ("name", "track", "settings", "idea", "mechanism", "note", "quick_source", "breeding_source")
    result = {"name": name, **{key: document[key] for key in context if key in document}}
    design = document.get("design")
    if isinstance(design, dict):
        if design.get("mode") == "explore":
            result["design"] = "explore"
        elif design.get("mode") != "controlled":
            raise ValueError("cannot export a proposal from an unknown archived design")
    elif design is not None:
        result["design"] = design
    # A checkpoint carries computed fields that the new-spec parser rejects.
    result["arms"] = [{key: value for key, value in arm.items()
                       if key not in {"arm_index", "ops"} and (key != "role" or value is not None)} for arm in arms]
    return result


def _output_path(root, path):
    resolved = (root / path.expanduser()).resolve()
    if not resolved.is_relative_to(root):
        raise ValueError(f"output path must be under {root}: {resolved}")
    return resolved


def _gate(source, target, root, override, dispatch_spec):
    allowed_path = target / "arms.allowed.json"
    skipped_path = target / "arms.skipped.json"
    report_path = target / "gate-report.md"
    generated = {path.resolve() for path in (allowed_path, skipped_path, report_path)}
    if source in generated or dispatch_spec == source:
        raise ValueError("the gate output directory would overwrite the input")
    log = _output_path(root, Path("derived/gate-log.jsonl"))
    if dispatch_spec in generated | {log.resolve(), log.with_suffix(".lock").resolve()}:
        raise ValueError("--dispatch-spec must have a separate output path")
    prior_files = (log.parent / name for name in ("prior-state.sqlite3", "prior_table.json", "prior-report.json",
                   "would-skip-batches.json", "pnl-calendar.json", "dedup_index.jsonl", "migration-report.md"))
    protected = (source, *prior_files)
    outputs = (*generated, dispatch_spec) if dispatch_spec else generated
    for output in outputs:
        _output_path(root, output)
        protect_output(SimpleNamespace(save=output, research_dir=root), *protected)
    text = source.read_bytes().decode("utf-8")
    document = json.loads(text)
    batch = document.get("arms") if isinstance(document, dict) else document
    if not isinstance(batch, list):
        raise ValueError("batch must be a JSON array or an object with an arms array")
    settings = document.get("settings", {}) if isinstance(document, dict) else {}
    spans = _member_spans(text) if isinstance(document, dict) else {}
    if "arm_order" in spans:
        order = document["arm_order"]
        if not isinstance(order, list) or not all(isinstance(label, str) for label in order):
            raise ValueError("arm_order must be an array of labels")
    inputs = _check_inputs(batch, settings)
    verdicts = prior_gate.check_batch(inputs, root)["arms"] if inputs else []
    allowed, skipped, hits = [], [], []
    for arm, verdict in zip(batch, verdicts, strict=True):
        blocked = verdict["decision"] == "skip"
        if blocked:
            hits.append({"label": verdict["label"], "reason": verdict["reason"]})
        (skipped if blocked and override is None else allowed).append(arm)
    reasons = Counter(hit["reason"] for hit in hits)
    path_name = source.parent.name if source.name == "arms.json" else source.stem
    batch_name = (document.get("name") or path_name) if isinstance(document, dict) else path_name
    pyr_buckets = Counter()
    try:
        bm_ctx = book_marginal.load_book_context(root, include_pnl_panel=False)
        for arm in allowed:
            if not isinstance(arm, dict):
                continue
            eff = {**settings, **(arm.get("settings") or {})}
            p_info = book_marginal.resolve_pyramid_status(
                eff.get("region"),
                arm.get("category"),
                bm_ctx.get("pyramid_snapshot"),
                delay=int(eff.get("delay", 1) or 1),
                explicit_pyramid=arm.get("pyramid"),
            )
            pyr_buckets[p_info["status"]] += 1
    except Exception:
        pyr_buckets = Counter()
    summary = {"batch": batch_name, "arms": len(batch), "allowed": len(allowed), "skipped": len(skipped),
               "prior_only": reasons["prior_zero_promising"], "dedup_only": reasons["pnl_duplicate"],
               **({"pyramid_gap_targets": dict(pyr_buckets)} if pyr_buckets else {}),
               "override": override}
    event = {**summary, "recorded_at": datetime.now(UTC).isoformat(timespec="seconds"),
             "arms_file": str(source), "would_skip": len(hits), "hits": hits, "report": str(report_path)}
    proposal = _proposal(document, allowed, batch_name) if dispatch_spec else None
    if dispatch_spec:
        event["dispatch_spec"] = str(dispatch_spec)
    with cache_store.file_lock(log.with_suffix(".lock")):
        cache_store.write_text_atomic(skipped_path, _subset_text(text, document, spans, skipped))
        cache_store.write_text_atomic(report_path, _report(event, verdicts))
        previous = log.read_bytes().decode("utf-8") if log.exists() else ""
        separator = "\n" if previous and not previous.endswith("\n") else ""
        cache_store.write_text_atomic(log, previous + separator + json.dumps(event, ensure_ascii=False) + "\n")
        cache_store.write_text_atomic(allowed_path, _subset_text(text, document, spans, allowed))
        if dispatch_spec:
            cache_store.write_json_atomic(dispatch_spec, proposal, indent=2)
    return summary


def main(argv=None):
    """Run the pre-simulation gate and return its process exit status."""
    parser = OfflineArgumentParser(description=__doc__)
    parser.add_argument("arms", type=Path, help="Arm array, spec, or saved probe batch")
    parser.add_argument("--out-dir", type=Path, help="Output directory inside the research workspace")
    parser.add_argument("--fail-on-skip", action="store_true", help="Exit 8 if any arm remains skipped")
    parser.add_argument("--override", type=_reason, metavar="REASON", help="Keep all arms and audit the reason")
    parser.add_argument("--dispatch-spec", type=Path, metavar="PATH", help="Also export a new proposal spec")
    def operation():
        args = parser.parse_args(argv)
        source = args.arms.expanduser().resolve()
        root = Path(research_paths.research_dir()).resolve()
        if args.out_dir:
            target = _output_path(root, args.out_dir)
        elif source.is_relative_to(root):
            target = source.parent / "gate"
        else:
            name = source.parent.name if source.name == "arms.json" else source.stem
            target = root / "derived" / "gate" / name
        dispatch_spec = _output_path(root, args.dispatch_spec) if args.dispatch_spec else None
        summary = _gate(source, target, root, args.override, dispatch_spec)
        status = "GATE_SKIPPED" if args.fail_on_skip and summary["skipped"] else "OK"
        return summary, EXIT_CODES[status]

    return run_offline("gate_arms", operation)


if __name__ == "__main__":
    raise SystemExit(main())
