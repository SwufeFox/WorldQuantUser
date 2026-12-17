---
name: wq-field-scout
description: >-
  Specialized Field Scout subagent workflow for WorldQuant BRAIN: discovering
  low-crowding blank-pyramid datasets and verified MATRIX/VECTOR fields via
  research_cli.py catalog scout/fields/unused/field-audit, filtering out
  model/other and known-bad datasets, writing 3-line falsifiable hypotheses,
  and outputting gate_arms.py-approved Stage-1 wave specs. Activate when
  scouting fields or drafting new exploration specs.
---

# WorldQuant Field Scout (`wq-field-scout`)

Deliver clean, falsifiable, quota-free Stage-1 wave specs targeting blank D1
pyramids (`GLB` / `EUR` / `CHN`) without touching simulation slots.

## 1. Core Scout Commands (CLI-Only, Zero Raw HTTP)

```bash
cd /srv/work/src/WorldQuantUser

# One-shot blank-pyramid scout + ready-to-gate Stage-1 lean spec
# (Automatically excludes model/other, crowded-fields.json, and known bad datasets)
/srv/work/venv/bin/python research_cli.py catalog scout \
  --region GLB --universe MINVOL1M --delay 1 \
  --categories analyst sentiment institutions insiders \
  --type-filter MATRIX --min-ac 20 --max-ac 500 --min-cov 0.60 \
  --neutralization SUBINDUSTRY \
  --emit-spec /srv/work/data/worldquant-research/specs/<batch>_scout_spec.json

# Inspect specific dataset fields with ready-to-use wrappers
/srv/work/venv/bin/python research_cli.py catalog fields fundamental6 \
  --region CHN --universe TOP2000U --expressions --limit 30

# Audit field contracts (period, unit, coverage, sign) before finalizing
/srv/work/venv/bin/python research_cli.py catalog field-audit <field_ids...>
/srv/work/venv/bin/python research_cli.py catalog unused --region EUR --universe TOP2500
```

## 2. Hard Field & Expression Invariants

- **Pure `1pyr` (`effective == 1`)**: Never mix PV fields (`close`, `vwap`, `volume`, `returns`, `adv20`) into non-PV categories.
- **Avoid crowded/broken families**: Skip `model`/`other` unless explicitly requested; never use `china_funda_data` (`LOW_DURATION`), `techindi_model` (excluded from GLB Cluster Theme), `fundamental17` on GLB (`PROD ~0.80`), or `mdl291`/`freeturnover`.
- **Stage-1 lean shape (`/srv/work/RESEARCHER.md`)**: `<=2` fields, `<=4` ops, single economic leg. Always center negative/sparse ranks symmetrically (`group_rank(-x, industry) - 0.5`, NEVER `-rank(x)`).
- **Prefer `MATRIX` on `GLB MINVOL1M`**: Avoid `vec_avg` on GLB exploration unless testing a specific high-value vector dataset in tiny chunks.
- **Prioritize signal provenance over blind zero-alphaCount**: Check both output history (`--min-ac`) and crowding ceiling (`--max-ac`).

## 3. Mandatory Offline Gate & Handoff Contract

Before returning to the coordinator, validate every emitted spec offline:
```bash
/srv/work/venv/bin/python tools/gate_arms.py <spec.json> --out-dir /srv/work/data/worldquant-research/specs/<batch>_gate
/srv/work/venv/bin/python research_cli.py wave run /srv/work/data/worldquant-research/specs/<batch>_gate/arms.allowed.json --dry-run
```
Return concisely:
1. Target `(region, universe, category)` and pyramid/theme rationale.
2. Three-line falsifiable hypothesis (what beats what + timeframe, expected direction/magnitude, proxy fields & why).
3. Path to `arms.allowed.json`, count of allowed/rejected arms, and any newly discovered data gaps to record in `/srv/work/memory/`.
