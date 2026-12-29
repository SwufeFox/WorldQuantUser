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

1. Run `python research_cli.py brief --sync` and `python research_cli.py inbox` (checking `<research_dir>/open-threads.md` and ensuring no competing `AUTO_*` simulation runs are holding the 8 account slots before launching `wave run`).
2. Or refresh Consultant grounding standalone via CLI (never raw HTTP):
   ```bash
   python research_cli.py auth sync
   python research_cli.py alpha list --order=-dateCreated --limit 15 --compact
   ```
   `auth sync` pulls official BRAIN pyramids (`pyramid-alphas` + `pyramid-multipliers` -> `pyramid-gaps-live.json`), Consultant `stage=OS` scope (`consultant-state.json`, automatically excluding pre-Consultant Challenge/IQC alphas and `REGION_AGNOSTIC` parent containers across book/correlation/SVD/prior analytics), Consultant leaderboard factors, income readiness, and observed themes in one session.

## 2. Parallel Multi-Agent Division of Labor

| Subagent Role | Skill to Load | Responsibility | Artifact Handed Back |
| :--- | :--- | :--- | :--- |
| Field Scout | `wq-field-scout` | `catalog scout` / `field-audit` / `wave gate` | Offline-gated `spec.json` + 3-line hypotheses |
| Forum & Literature Hunter | `wq-forum-literature` | `forum digest` / `docs` + native web search | Structural patterns + rule updates in `<research_dir>/intel/` |
| Red-Team Auditor | `wq-redteam-auditor` | `alpha preflight --offline` / `book impact` / `alpha preflight` | Ranked GO/NO-GO table with net Sharpe & live check gates |

## 3. One-Step High-Throughput Wave Dispatch (`wave run --gate`)

1. Inspect blank/gap pyramid fertility and optionally preview offline gating + Book-Marginal Value ($\Delta V_{\text{book}}$: official `GAP_2/3 > GAP_1/3 > BLANK > LIT` pyramids, data-intrinsic `userCount`/`yield_per_user`/`valueScore` & IS/OS retention priors, and Consultant `meanProdCorrelation` pull):
   ```bash
   python research_cli.py gm prior datasets --region EUR --gaps-only --top 15
   python research_cli.py wave gate SPEC.json --top 25
   ```
2. Launch **one unified single-process wave** with built-in `--gate --top N` (`--workers 8`, no intermediate `arms.allowed.json` needed). `wave run` automatically runs in-memory GM guard + `prior_gate` dedup + `prior_ranker` GBDT/$\Delta V_{\text{book}}$ ranking (preserving `"design": "control"` arms), bridges completed runs into `workspace.db` (under `daemon/state.lock`) and `alpha-registry.jsonl`, enforces the Train/Test Firewall (redacting holdout `TE` unless `--show-test` is passed and audited), and ranks candidates by `dV_book`:
   ```bash
   python -u research_cli.py wave run SPEC.json \
     --gate --top 25 \
     --ledger <research_dir>/specs/<batch>_ledger.jsonl \
     --workers 8 --chunk-size 10 --corr-min-sharpe 1.2
   ```
   To harvest 0-FAIL / Cluster-passing leads across completed workspace runs in parallel, run `python research_cli.py wave harvest --prefix <prefix> --min-fitness 2.0`.
3. Maintain pure `1pyr` (`effective == 1`, zero PV fields in non-PV alphas) and lean Stage-1 arms (`<=2` fields, `<=4` ops, symmetric `group_rank(-x, industry) - 0.5`). For `GLB` `COUNTRY`/`MARKET` multi-pillar or `252D` waves, pass `--chunk-size 2` to prevent `603s` timeout bisects.

### Daily Quota & Osmosis Hygiene
- Target per day: `1–2` `GLB 3.0x–3.4x` (`SINGLE_DATA_SET + UNDERUTILIZED + CLUSTER`) + `2–3` pure `1pyr` `CHN`/`EUR` (`F >= 2.0`, `S >= 2.0`, `PROD < 0.55` preferred / `< 0.65` hard ceiling for blank-pyramid or `CAC 2026` milestones, `SELF < 0.35`). Never pad quota with `F < 1.8` or broken-pyramid (`effective != 1`) candidates.
- Before Sunday `23:59 EST` Osmosis lock: run `python research_cli.py book osmosis --text status` and `python research_cli.py book osmosis --text plan` (applying via `python research_cli.py book osmosis apply --yes`) to verify `>=3` scopes (`USA/GLB/EUR/CHN`) each hold exact `100,000` points across `>=10` high-IC-retention Consultant alphas (`turnover <= 20%`, clearing evicted/non-Consultant alphas via `{"osmosisPoints": null}` first).

### SuperAlpha Runbook (`research_cli.py super`)
- Always verify `python research_cli.py super selection --region <REG> --delay 1 --selection-limit 100 --selection "<expr>"` returns `total_count >= 10` before simulating (default `selectionLimit=10` hides real pool size).
- `generate_stats(alpha)` `COMBO` quirks: **`stats.turnover` is all `NaN`** (yields `S=0.0, TO=0.0`; never use in denominator); `ts_ir`/`hump_decay`/`ts_kurtosis` are unavailable. Use **`stats.drawdown`**, **`hump(w, hump=0.02..0.03)`**, **`combo_a(alpha, mode='algo1', nlength=250)`**, and `max(1 - reduce_max(ic), 0.1)`.
- Crowding lever: On `EUR`, `CROWDING` neutralization cuts live `PROD` by `~0.05` vs `SUBINDUSTRY`. Use `--max-wait-seconds 540` for `GLB` SuperAlphas.
- Write BOTH `--selection-description` and `--combo-description` (`>=100` chars each) via `alpha describe` BEFORE running `alpha check` so BRAIN does not fail description length or skip `PROD`.

## 4. Pre-Submit Double Hard Gate (Explicit Verbal `提交 <ID>` Only)

Never submit without explicit verbal `提交 <ID>`, and never edit `ALLOW_AGENT_SUBMIT=0` in `.env`.
1. Run unified preflight (optionally composing and applying the verified catalog-backed 3-part Power Pool description in the same step via `--idea "..." --apply-description`) and paste full output (exit `0`=GO, `1`=strict NO-GO, `2`=BLOCKED; `HT_*` are informational unless `--high-turnover`):
   ```bash
   python research_cli.py alpha preflight <alpha_id> \
     --require-1pyr --require-description \
     --idea "<economic_hypothesis>" --apply-description
   ```
2. Ensure structured `name` and `tags` (`1pyr`, region, universe, category, `low_prod`, `lgtm`, plus `cac2026` for CHN) are set via `alpha describe`:
   ```bash
   python research_cli.py alpha describe <alpha_id> \
     --name "<structured_name>" \
     --tags 1pyr <region> <universe> <category> low_prod lgtm
   ```
3. Submit via `python research_cli.py alpha submit <alpha_id> --yes` and verify live read-back with `python research_cli.py alpha get <alpha_id>`.

## 5. Durable Memory Writeback

For every permanent platform finding (`LOW_DURATION`, crowding blacklists, NaN operator edge cases, theme/timeout limits): record concise 3–5 bullet notes under `<research_dir>/memory/<slug>.md`, update `<research_dir>/closed-families.json` when a direction is permanently blocked, and update `<research_dir>/open-threads.md`.
