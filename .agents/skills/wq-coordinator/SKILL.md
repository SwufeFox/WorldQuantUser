---
name: wq-coordinator
description: >-
  Main coordinator workflow for WorldQuant BRAIN alpha research: keeping 8/8
  simulation slots busy via research_cli.py wave run --gate, orchestrating
  parallel Field Scout, Forum/Literature Hunter, and Red-Team Auditor subagents,
  enforcing pre-submit double gates (alpha preflight + alpha describe),
  and persisting durable memory writebacks. Activate for end-to-end BRAIN
  research orchestration or submission workflows.
---

# WorldQuant Research Coordinator (`wq-coordinator`)

Own simulation throughput, final GO/NO-GO arbitration, and pre-submit hard gates.
Delegate field discovery, forum/paper mining, and crowding audits to specialized
subagents so the 8-slot simulator never sits idle.

## 1. One-Shot Grounding After Start or Compaction

1. Run `python research_cli.py daemon start`, `python research_cli.py brief --sync`, and `python research_cli.py inbox` (`brief` reports active SQLite `beliefs`, TTL `scope_leases`, and pending `GATE_*` / `AUTO_*` runs; `daemon` and `wave run` automatically share the unified weighted 8-slot broker).
2. Or refresh Consultant grounding standalone via CLI (never raw HTTP):
   ```bash
   python research_cli.py auth sync
   python research_cli.py alpha list --order=-dateCreated --limit 15 --compact
   ```
   `auth sync` pulls official BRAIN pyramids (`pyramid-alphas` + `pyramid-multipliers` -> `pyramid-gaps-live.json`), Consultant `stage=OS` scope (`consultant-state.json`, automatically excluding pre-Consultant Challenge/IQC alphas and `REGION_AGNOSTIC` parent containers across book/correlation/SVD/prior analytics), Consultant leaderboard factors, income readiness, and observed themes in one session.

## 2. Parallel Multi-Agent Division of Labor

| Subagent Role | Skill to Load | Responsibility | Artifact Handed Back |
| :--- | :--- | :--- | :--- |
| Field Scout | `wq-field-scout` | `catalog scout --lease-ttl 1800` / `wave pack` | Lease-isolated, diversity-capped `spec.json` (`<=3` clones/mech, `<=4` cold-dataset canaries) |
| Forum & Literature Hunter | `wq-forum-literature` | `forum digest` / `docs` + native web search | Structural patterns + rule updates in `<research_dir>/intel/` |
| Red-Team Auditor | `wq-redteam-auditor` | `alpha preflight --offline --min-retention 0.60` / `alpha preflight --shelve` / `shelf plan` | SQLite-shelved GO winners & MWIS conflict-free schedule |

## 3. Unified L0/L1/L2 Funnel Dispatch (`wave run --gate --promote-top`)

1. Inspect blank/gap pyramid fertility, active epistemic `beliefs`, and optionally calibrate gate recall on historical survivors:
   ```bash
   python research_cli.py gm prior datasets --region EUR --gaps-only --top 15
   python research_cli.py ledger beliefs list
   python research_cli.py ledger benchmark --replay-gates
   python research_cli.py wave gate SPEC.json --track pyramid --top 25
   ```
2. Launch **one unified single-process L0 -> L1 -> L2 wave** with built-in `--gate --top N` and optional `--promote-top K` (`--workers 8`). `wave run` shares `simulation_slots.py` (`GLB=2`, `FAST=1`, automatically yielding 2 slots when high-priority daemon `AUTO_FULL_VALIDATE` runs are active), runs L0 Track-Aware Physics + SQLite `beliefs`/`scope_leases` + `prior_gate`/`prior_ranker`, enforces strict L1 Train-split masking (never reading combined `is` or `_fetch_ba` before freeze), and promotes top qualifying L1 candidates into L2 state-machine runs (`GATE_APPROVE_FULL` or frozen `AUTO_FULL_VALIDATE` when `--auto-approve-full` is passed):
   ```bash
   python -u research_cli.py wave run SPEC.json \
     --track pyramid --gate --max-clones 3 --max-cold-arms 4 --top 25 \
     --promote-top 3 \
     --ledger <research_dir>/specs/<batch>_ledger.jsonl \
     --workers 8 --chunk-size 10 --corr-min-sharpe 1.2
   ```
   To harvest 0-FAIL / Cluster-passing leads across completed workspace runs, run `python research_cli.py wave harvest --prefix <prefix> --min-fitness 2.0`, then shelve verified FULL winners directly into SQLite `workspace.db` **without re-simulating or maintaining external JSON vaults**:
   ```bash
   python research_cli.py alpha preflight <id1> <id2> --shelve --min-retention 0.60 --idea "<3-line hypothesis>"
   python research_cli.py shelf plan --max-correlation 0.70 --daily-quota 4
   python research_cli.py daemon gc --apply
   ```
3. Maintain pure `1pyr` (`effective == 1`, zero PV fields in non-PV alphas, enforced statically via `--track pyramid`) and lean Stage-1 arms (`<=2` fields, `<=4` ops, symmetric `group_rank(-x, industry) - 0.5`). For `GLB` `COUNTRY`/`MARKET` multi-pillar or `252D` waves, pass `--chunk-size 2` to prevent `603s` timeout bisects.

### Daily Quota & Osmosis Hygiene
- Target per day: `1–2` `GLB 3.0x–3.4x` (`SINGLE_DATA_SET + UNDERUTILIZED + CLUSTER`) + `2–3` pure `1pyr` `CHN`/`EUR` (`F >= 2.0`, `S >= 2.0`, `PROD < 0.55` preferred / `< 0.65` hard ceiling for blank-pyramid or `CAC 2026` milestones, `SELF < 0.35`). Never pad quota with `F < 1.8` or broken-pyramid (`effective != 1`) candidates.
- Before Sunday `23:59 EST` Osmosis lock: run `python research_cli.py book osmosis --text status` and `python research_cli.py book osmosis --text plan` (applying via `python research_cli.py book osmosis apply --yes`) to verify `>=3` scopes (`USA/GLB/EUR/CHN`) each hold exact `100,000` points across `>=10` high-IC-retention Consultant alphas (`turnover <= 20%`, clearing evicted/non-Consultant alphas via `{"osmosisPoints": null}` first).

### SuperAlpha Runbook (`research_cli.py super`)
- Before spending `SUPER` simulation quota, run the offline projected crowding-constrained combo solver (`SphericalProdModel` + turnover & HHI constraints on `pnl_panel.py`):
  ```bash
  python research_cli.py super readiness EUR CHN GLB --optimize --target-prod 0.65 --max-turnover 0.25
  python research_cli.py super selection --region <REG> --offline --optimize --target-prod 0.65
  python research_cli.py super selection --region <REG> --optimize --target-prod 0.65 --apply-tag sa_opt_<reg>
  ```
- Inspect `selected_subset_equal_weight` / `selected_subset_inverse_vol` alongside `optimized_metrics`, sync `sa_opt_<reg>` onto the selected subset via `--apply-tag`, and verify `python research_cli.py super selection --region <REG> --delay 1 --selection-limit 100 --selection 'own && in(tags, "sa_opt_<reg>")'` returns `total_count >= 10` before simulating (default `selectionLimit=10` hides real pool size).
- `generate_stats(alpha)` `COMBO` quirks: **`stats.turnover` is all `NaN`** (yields `S=0.0, TO=0.0`; never use in denominator); `ts_ir`/`hump_decay`/`ts_kurtosis` are unavailable. Use **`stats.drawdown`**, **`hump(w, hump=0.02..0.03)`**, **`combo_a(alpha, mode='algo1', nlength=250)`**, and `max(1 - reduce_max(ic), 0.1)`.
- Crowding lever: On `EUR`, `CROWDING` neutralization cuts live `PROD` by `~0.05` vs `SUBINDUSTRY`. Use `--max-wait-seconds 540` for `GLB` SuperAlphas.
- Write BOTH `--selection-description` and `--combo-description` (`>=100` chars each) via `alpha describe` BEFORE running `alpha check` so BRAIN does not fail description length or skip `PROD`.

## 4. Pre-Submit Double Hard Gate (Explicit Verbal `提交 <ID>` Only)

Never submit without explicit verbal `提交 <ID>`, and never edit `ALLOW_AGENT_SUBMIT=0` in `.env`.
1. Run unified preflight (optionally composing and applying the verified catalog-backed 3-part Power Pool description in the same step via `--idea "..." --apply-description`) and paste full output (exit `0`=GO, `1`=strict NO-GO, `2`=BLOCKED; `HT_*` are informational unless `--high-turnover`):
   ```bash
   python research_cli.py alpha preflight <alpha_id> \
     --track pyramid --require-1pyr --require-description \
     --idea "<economic_hypothesis>" --apply-description
   ```
2. Ensure structured `name` and `tags` (`1pyr`, region, universe, category, `low_prod`, `lgtm`, plus `cac2026` for CHN) are set via `alpha describe`:
   ```bash
   python research_cli.py alpha describe <alpha_id> \
     --name "<structured_name>" \
     --tags 1pyr <region> <universe> <category> low_prod lgtm
   ```
3. Submit via `python research_cli.py alpha submit <alpha_id> --yes` and verify live read-back with `python research_cli.py alpha get <alpha_id>`.

## 5. Durable Epistemic Memory Writeback

For every falsified or crowded `(scope, dataset, skeleton_hash)` direction, record a compile-time SQLite belief via `python research_cli.py ledger beliefs add --region <REG> --dataset <DS> --expression "<expr>" --verdict falsified|saturated --reason "..." [--reopen-when '{"labs_ticket_resolved":"..."}']` (also recorded automatically on `act RUN_ID drop --verdict falsified|no_go`), keep concise 3–5 bullet notes under `<research_dir>/memory/<slug>.md`, and update `<research_dir>/open-threads.md`.
