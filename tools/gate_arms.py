#!/usr/bin/env python3
"""Split a proposed batch using the offline prior and cached-PnL gate."""

import argparse
from collections import Counter
from datetime import datetime, timezone
from html import escape
import json
import os
from pathlib import Path
import sqlite3
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cache_store
import prior_gate
import research_paths


def _reason(value):
    value = value.strip()
    if not value:
        raise argparse.ArgumentTypeError("override requires a nonempty reason")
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


def _gate(source, target, root, override):
    allowed_path = target / "arms.allowed.json"
    skipped_path = target / "arms.skipped.json"
    report_path = target / "gate-report.md"
    if any(source == path.resolve() for path in (allowed_path, skipped_path, report_path)):
        raise ValueError("the gate output directory would overwrite the input")
    with source.open(encoding="utf-8") as handle:
        batch = json.load(handle)
    if not isinstance(batch, list):
        raise ValueError("batch must be an array of {label, expr, settings} objects")
    verdicts = prior_gate.check_batch(batch, root)["arms"] if batch else []
    allowed, skipped, hits = [], [], []
    for arm, verdict in zip(batch, verdicts, strict=True):
        blocked = verdict["decision"] == "skip"
        if blocked:
            hits.append({"label": verdict["label"], "reason": verdict["reason"]})
        (skipped if blocked and override is None else allowed).append(arm)
    reasons = Counter(hit["reason"] for hit in hits)
    batch_name = source.parent.name if source.name == "arms.json" else source.stem
    summary = {"batch": batch_name, "arms": len(batch), "allowed": len(allowed), "skipped": len(skipped),
               "prior_only": reasons["prior_zero_promising"], "dedup_only": reasons["pnl_duplicate"],
               "override": override}
    event = {**summary, "recorded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
             "arms_file": str(source), "would_skip": len(hits), "hits": hits, "report": str(report_path)}
    log = root / "derived" / "gate-log.jsonl"
    with cache_store.file_lock(log.with_suffix(".lock")):
        cache_store.write_json_atomic(skipped_path, skipped, indent=2)
        cache_store.write_text_atomic(report_path, _report(event, verdicts))
        with log.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event, ensure_ascii=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        cache_store.write_json_atomic(allowed_path, allowed, indent=2)
    return summary


def main(argv=None):
    """Run the pre-simulation gate and return its process exit status."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arms", type=Path, help="Input batch as a JSON arm array")
    parser.add_argument("--out-dir", type=Path, help="Output directory (default: gate/ next to the input)")
    parser.add_argument("--fail-on-skip", action="store_true", help="Exit 2 if any arm remains skipped")
    parser.add_argument("--override", type=_reason, metavar="REASON", help="Keep all arms and audit the reason")
    args = parser.parse_args(argv)
    source = args.arms.expanduser().resolve()
    target = args.out_dir.expanduser().resolve() if args.out_dir else source.parent / "gate"
    root = Path(research_paths.research_dir()).resolve()
    try:
        summary = _gate(source, target, root, args.override)
    except (OSError, TypeError, ValueError, sqlite3.Error, cache_store.CacheError) as exc:
        parser.exit(1, f"gate_arms: {exc}\n")
    print(json.dumps(summary, ensure_ascii=False))
    return 2 if args.fail_on_skip and summary["skipped"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
