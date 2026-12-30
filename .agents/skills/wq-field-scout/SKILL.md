---
name: wq-field-scout
description: >-
  Specialized Field Scout subagent workflow for WorldQuant BRAIN: discovering
  low-crowding blank-pyramid datasets and verified MATRIX/VECTOR fields via
  research_cli.py catalog scout/fields/mine/field-audit, filtering out
  model/other and known-bad datasets, writing 3-line falsifiable hypotheses,
  and outputting wave gate-verified Stage-1 wave specs. Activate when
  scouting fields or drafting new exploration specs.
---

# WorldQuant Field Scout (`wq-field-scout`)

Deliver clean, falsifiable, quota-free Stage-1 wave specs targeting blank D1
pyramids (`GLB` / `EUR` / `CHN`) without touching simulation slots.

## 1. Core Scout Commands (CLI-Only, Zero Raw HTTP)

Run from the repository root (passing `--research-dir PATH` consistently when using a non-default research directory):

```bash
# 0) Inspect official BRAIN pyramid gaps, data-intrinsic fertility & closed epistemic beliefs/leases
python research_cli.py book pyramids status
python research_cli.py gm prior datasets --region USA --gaps-only --top 20
python research_cli.py ledger beliefs list --region GLB
python research_cli.py ledger leases list --region GLB

# 1) One-shot blank/gap-pyramid scout with TTL scope lease (prevents parallel Scout collisions!)
# (Automatically skips closed SQLite `beliefs` and peer-leased datasets; pass --no-fields when ranking datasets only)
python research_cli.py catalog scout \
  --region GLB --universe MINVOL1M --delay 1 \
  --categories analyst sentiment institutions insiders \
  --type-filter MATRIX --min-ac 20 --max-ac 500 --min-cov 0.60 \
  --neutralization SUBINDUSTRY \
  --lease-ttl 1800 --lease-owner scout-glb-1 \
  --emit-spec <research_dir>/specs/<batch>_scout_spec.json

# Inspect specific dataset fields with ready-to-use wrappers
python research_cli.py catalog fields fundamental6 \
  --region CHN --universe TOP2000U --expressions --limit 30

# Audit field contracts (period, unit, coverage, sign) and untouched cached fields before finalizing
python research_cli.py catalog field-audit --fields <field_id1,field_id2,...>
python research_cli.py catalog mine --unused-only --top 20
```

## 2. Hard Field & Expression Invariants (Statically Enforced by `physics_lint.py`)

- **Pure `1pyr` (`effective == 1`, `--track pyramid`)**: Never mix PV fields (`close`, `vwap`, `volume`, `returns`, `adv20`) into non-PV categories, cross `>=3` categories, or use `<=1.1x` low-multiplier pyramids.
- **Avoid crowded/broken families**: Skip `model`/`other` unless explicitly requested; never use `china_funda_data` (`LOW_DURATION`), `techindi_model` (excluded from GLB Cluster Theme), `fundamental17` on GLB (`PROD ~0.80`), or `mdl291`/`freeturnover`.
- **Stage-1 lean shape**: `<=2` fields, `<=4` ops, single economic leg. Always center negative/sparse ranks symmetrically (`group_rank(-x, industry) - 0.5`, NEVER `-rank(x)`). On `--track pp`, avoid unranked `signed_power(x, p>1)` on dense heavy-tail legacy datasets.
- **Enable 10-year `VECTOR` (`vec_avg`/`vec_stddev`) on `CHN` & `EUR`**: Keep `MATRIX`-first on `GLB MINVOL1M` (timeout sensitive), but actively scout verified 10-year `VECTOR` datasets on `CHN` & `EUR` (e.g., `cn_stock_sentiment`, `fundamental27`, `fundamental72`, `analyst45`, `shortinterest3`), wrapping every vector with `ts_backfill(vec_avg(x), W)` before `ts_*`.
- **Field-level `dateCoverage` & numeric audit**: Never trust a dataset-level `dcov=1.0` header—verify **each field's** `dateCoverage >= 0.90` and numeric semantics (reject `EUR/sentiment27` `dcov=0.4871`, timestamp-only `EUR/news59`, and ID/code-only `CHN/other592`/`other370`).
- **CHN `TOP2000U` & Cadence × Window Hard Guardrails**:
  - **NEVER flip negative CHN Sharpe** (`~2.4` Sharpe/side built-in short-borrow drag under `STATISTICAL`/`SLOW`; even `-5.06` flips only to `+0.28`). Only polish positive CHN seeds (`S >= +1.5`).
  - **NEVER apply short rolling-change windows (`<20D`, or `63D` on CHN) to `quarterly` / `annual` fundamentals** (~75% zero days → negative drift; `physics_lint.py` rejects `cadence_window_mismatch` at compile time). Use cross-sectional levels (`group_rank`), `252D` YoY `ts_delta`, or `ts_zscore(..., 252)`.
- **Prioritize signal provenance over blind zero-alphaCount**: Check both output history (`--min-ac`) and crowding ceiling (`--max-ac`).

## 3. Declarative Wave Packing & Diversity Caps (Zero `/tmp/gen_*.py` Scripts)

Never write throwaway `/tmp/gen_w*.py` Python scripts to assemble wave specs. Author a compact declarative JSON recipe (`{name, track, blocks: [...]}`) where every block specifies a 3-line `hypothesis` (`proposition`, `expected`, `proxy`), `templates`, and `bindings` (or `auto_fields` reading `catalog_fields.sqlite` directly), then build and gate in one zero-HTTP step:
```bash
python research_cli.py wave pack <recipe.json> \
  --track PYRAMID --max-ops 6 --max-clones 3 --max-cold-arms 4 \
  --respect-leases --lease-owner scout-glb-1 \
  --emit <research_dir>/specs/<batch>_gated.json
```
Or gate an existing spec JSON directly:
```bash
python research_cli.py wave gate <spec.json> --track pyramid --max-ops 6 --max-clones 3 --max-cold-arms 4 --respect-leases --lease-owner scout-glb-1 --emit <research_dir>/specs/<batch>_gated.json
python research_cli.py wave run <research_dir>/specs/<batch>_gated.json --track pyramid --dry-run
```
- **Hard diversity rules enforced by `wave pack` / `wave gate`**:
  - `--max-clones 3`: At most 3 arms per `(region, field_set, skeleton)` per wave (no 18-window micro-sweeps).
  - `--max-cold-arms 4`: At most 4 canary arms on any unproven `(region, dataset)` scope lacking historical `|S| >= 0.90` proof.
  - On continuous tail-carry datasets (`option23`, `fundamental94`, `shortinterest3`), prefer `group_zscore` + concave `signed_power` over uniform `group_rank - 0.5` (`tail_signal_uniform_rank_compression`).

Verify `batch_count` and `0` lint rejections. Return concisely:
1. Target `(region, universe, category)`, lease owner/TTL, and pyramid/theme rationale.
2. Three-line falsifiable hypothesis (what beats what + timeframe, expected direction/magnitude, proxy fields & why).
3. Path to `<batch>_gated.json`, count of kept/rejected arms, and any newly discovered data gaps to record in `<research_dir>/memory/`.
