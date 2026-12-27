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

# 0) Inspect official BRAIN pyramid gaps (GAP_2/3 > GAP_1/3 > BLANK) & data-intrinsic dataset fertility
/srv/work/venv/bin/python research_cli.py pyramids status
/srv/work/venv/bin/python research_cli.py prior datasets --region USA --gaps-only --top 20

# 1) One-shot blank/gap-pyramid scout + ready-to-gate Stage-1 lean spec
# (Automatically weights userCount, alpha/user fertility, official pyramid gaps, and excludes crowded/bad datasets)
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
/srv/work/venv/bin/python research_cli.py catalog field-audit --fields <field_id1,field_id2,...>
/srv/work/venv/bin/python research_cli.py catalog unused --top 20
```

## 2. Hard Field & Expression Invariants

- **Pure `1pyr` (`effective == 1`)**: Never mix PV fields (`close`, `vwap`, `volume`, `returns`, `adv20`) into non-PV categories.
- **Avoid crowded/broken families**: Skip `model`/`other` unless explicitly requested; never use `china_funda_data` (`LOW_DURATION`), `techindi_model` (excluded from GLB Cluster Theme), `fundamental17` on GLB (`PROD ~0.80`), or `mdl291`/`freeturnover`.
- **Stage-1 lean shape (`/srv/work/RESEARCHER.md`)**: `<=2` fields, `<=4` ops, single economic leg. Always center negative/sparse ranks symmetrically (`group_rank(-x, industry) - 0.5`, NEVER `-rank(x)`).
- **Enable 10-year `VECTOR` (`vec_avg`/`vec_stddev`) on `CHN` & `EUR`**: Keep `MATRIX`-first on `GLB MINVOL1M` (timeout sensitive), but actively scout verified 10-year `VECTOR` datasets on `CHN` & `EUR` (e.g., `cn_stock_sentiment`, `fundamental27`, `fundamental72`, `analyst45`, `shortinterest3`), wrapping every vector with `ts_backfill(vec_avg(x), W)` before `ts_*`.
- **Field-level `dateCoverage` & numeric audit**: Never trust a dataset-level `dcov=1.0` header—verify **each field's** `dateCoverage >= 0.90` and numeric semantics (reject `EUR/sentiment27` `dcov=0.4871`, timestamp-only `EUR/news59`, and ID/code-only `CHN/other592`/`other370`).
- **CHN `TOP2000U` Hard Guardrails**:
  - **NEVER flip negative CHN Sharpe** (`~2.4` Sharpe/side built-in short-borrow drag under `STATISTICAL`/`SLOW`; even `-5.06` flips only to `+0.28`). Only polish positive CHN seeds (`S >= +1.5`).
  - **NEVER apply `63D` `ts_delta` to quarterly fundamentals** (~75% zero days → negative drift). Use cross-sectional levels (`group_rank`), `252D` YoY `ts_delta`, or `ts_zscore(..., 252)`.
- **Prioritize signal provenance over blind zero-alphaCount**: Check both output history (`--min-ac`) and crowding ceiling (`--max-ac`).

## 3. Mandatory Offline Gate & Handoff Contract

Before returning to the coordinator, ensure every emitted arm includes **both** `"label"`, `"expr"`, `"expression"` (identical to `"expr"`), and nests all simulation parameters under `"settings": {"region", "universe", "delay": 1, "neutralization", "decay", "truncation", "testPeriod": "P1Y"}` (flat top-level keys silently default to `USA/TOP3000`). Validate offline:
```bash
/srv/work/venv/bin/python tools/gate_arms.py <spec.json> --out-dir /srv/work/data/worldquant-research/specs/<batch>_gate
/srv/work/venv/bin/python research_cli.py wave run /srv/work/data/worldquant-research/specs/<batch>_gate/arms.allowed.json --dry-run
```
Verify `--dry-run` reports expected regions/neutralizations and `0` lint warnings/rejections. Return concisely:
1. Target `(region, universe, category)` and pyramid/theme rationale.
2. Three-line falsifiable hypothesis (what beats what + timeframe, expected direction/magnitude, proxy fields & why).
3. Path to `arms.allowed.json`, count of allowed/rejected arms, and any newly discovered data gaps to record in `/srv/work/memory/`.
