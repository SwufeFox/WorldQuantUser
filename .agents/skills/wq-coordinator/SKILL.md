---
name: wq-coordinator
description: >-
  Main coordinator workflow for WorldQuant BRAIN alpha research: keeping 8/8
  simulation slots busy via research_cli.py wave run, orchestrating parallel
  Field Scout, Forum/Literature Hunter, and Red-Team Auditor subagents,
  enforcing pre-submit double gates (alpha preflight + alpha describe),
  and persisting durable memory writebacks. Activate for end-to-end BRAIN
  research orchestration or submission workflows.
---

# WorldQuant Research Coordinator (`wq-coordinator`)

Own simulation throughput, final GO/NO-GO arbitration, and pre-submit hard gates.
Delegate field discovery, forum/paper mining, and crowding audits to specialized
subagents so the 8-slot simulator never sits idle.

## 1. Grounding After Start or Compaction

1. Run `python research_cli.py brief` and `python research_cli.py inbox` (checking `<research_dir>/open-threads.md` and ensuring no competing `AUTO_*` simulation runs are holding the 8 account slots before launching `wave run`).
2. Check official Consultant pyramids, active themes, quotas, and latest alphas via CLI (never raw HTTP):
   ```bash
   python research_cli.py pyramids sync
   python research_cli.py themes list
   python research_cli.py leaderboard --compact
   python research_cli.py alpha list --order=-dateCreated --limit 15 --compact
   ```
   When on a Consultant account, `consultant-state.json` automatically excludes pre-Consultant Challenge/IQC alphas and `REGION_AGNOSTIC` parent containers across book/correlation/SVD/prior analytics, and `pyramid-gaps-live.json` reflects official BRAIN `/users/self/activities/pyramid-alphas` + `pyramid-multipliers`.

## 2. Parallel Multi-Agent Division of Labor

| Subagent Role | Skill to Load | Responsibility | Artifact Handed Back |
| :--- | :--- | :--- | :--- |
| Field Scout | `wq-field-scout` | `catalog scout` / `field-audit` / `gate_arms.py` | Gated `arms.allowed.json` + 3-line hypotheses |
| Forum & Literature Hunter | `wq-forum-literature` | `forum digest` / `docs` + native web search | Structural patterns + rule updates in `<research_dir>/intel/` |
| Red-Team Auditor | `wq-redteam-auditor` | `alpha audit` / `corr --vs-book` / `crowd-proxy` / `alpha preflight` | Ranked GO/NO-GO table with net Sharpe & live check gates |

## 3. High-Throughput Wave Dispatch (`wave run`)

1. Always rank/gate new specs offline by unified Book-Marginal Value ($\Delta V_{\text{book}}$: official `GAP_2/3 > GAP_1/3 > BLANK > LIT` pyramids, data-intrinsic `userCount`/`yield_per_user`/`valueScore` & IS/OS retention priors, and Consultant `meanProdCorrelation` pull) before spending quota:
   ```bash
   python research_cli.py prior datasets --region EUR --gaps-only --top 15
   python research_cli.py prior score-spec SPEC.json --top 25
   python tools/gate_arms.py SPEC.json --out-dir <research_dir>/specs/<batch>_gate
   python research_cli.py wave run <research_dir>/specs/<batch>_gate/arms.allowed.json --dry-run
   ```
2. Launch **one unified single-process wave** (`--workers 8`). `wave run` automatically bridges completed runs into `workspace.db` (under `daemon/state.lock`) and `alpha-registry.jsonl`, enforces the Train/Test Firewall (redacting holdout `TE` unless `--show-test` is passed and audited), captures `investabilityConstrained` retention, and ranks candidates by `dV_book`:
   ```bash
   python -u research_cli.py wave run \
     <research_dir>/specs/<batch>_gate/arms.allowed.json \
     --ledger <research_dir>/specs/<batch>_ledger.jsonl \
     --workers 8 --chunk-size 10 --corr-min-sharpe 1.2
   ```
3. Maintain pure `1pyr` (`effective == 1`, zero PV fields in non-PV alphas) and lean Stage-1 arms (`<=2` fields, `<=4` ops, symmetric `group_rank(-x, industry) - 0.5`). For `GLB` `COUNTRY`/`MARKET` multi-pillar or `252D` waves, pass `--chunk-size 2` to prevent `603s` timeout bisects.

### Daily Quota & Osmosis Hygiene
- Target per day: `1–2` `GLB 3.0x–3.4x` (`SINGLE_DATA_SET + UNDERUTILIZED + CLUSTER`) + `2–3` pure `1pyr` `CHN`/`EUR` (`F >= 2.0`, `S >= 2.0`, `PROD < 0.55` preferred / `< 0.65` hard ceiling for blank-pyramid or `CAC 2026` milestones, `SELF < 0.35`). Never pad quota with `F < 1.8` or broken-pyramid (`effective != 1`) candidates.
- Before Sunday `23:59 EST` Osmosis lock: run `python research_cli.py osmosis --text status` and `python research_cli.py osmosis --text plan` (applying via `python research_cli.py osmosis apply --yes`) to verify `>=3` scopes (`USA/GLB/EUR/CHN`) each hold exact `100,000` points across `>=10` high-IC-retention Consultant alphas (`turnover <= 20%`, clearing evicted/non-Consultant alphas via `{"osmosisPoints": null}` first).

### SuperAlpha Runbook (`research_cli.py super`)
- Always verify `python research_cli.py super selection --region <REG> --delay 1 --selection-limit 100 --selection "<expr>"` returns `total_count >= 10` before simulating (default `selectionLimit=10` hides real pool size).
- `generate_stats(alpha)` `COMBO` quirks: **`stats.turnover` is all `NaN`** (yields `S=0.0, TO=0.0`; never use in denominator); `ts_ir`/`hump_decay`/`ts_kurtosis` are unavailable. Use **`stats.drawdown`**, **`hump(w, hump=0.02..0.03)`**, **`combo_a(alpha, mode='algo1', nlength=250)`**, and `max(1 - reduce_max(ic), 0.1)`.
- Crowding lever: On `EUR`, `CROWDING` neutralization cuts live `PROD` by `~0.05` vs `SUBINDUSTRY`. Use `--max-wait-seconds 540` for `GLB` SuperAlphas.
- Write BOTH `--selection-description` and `--combo-description` (`>=100` chars each) via `alpha describe` BEFORE running `alpha check` so BRAIN does not fail description length or skip `PROD`.

## 4. Pre-Submit Double Hard Gate (Explicit Verbal `提交 <ID>` Only)

Never submit without explicit verbal `提交 <ID>`, and never edit `ALLOW_AGENT_SUBMIT=0` in `.env`.
1. Run `python research_cli.py alpha preflight <alpha_id> --require-1pyr` and paste full output (exit `0`=GO, `1`=strict NO-GO, `2`=BLOCKED; `HT_*` are informational unless `--high-turnover`).
2. Write structured `name`, `tags` (`1pyr`, region, universe, category, `low_prod`, `lgtm`, plus `cac2026` for CHN), and the official 3-part Power Pool description (`Idea:`, `Rationale for data used:`, `Rationale for operators used:`):
   ```bash
   python research_cli.py alpha describe <alpha_id> \
     --name "<structured_name>" \
     --tags 1pyr <region> <universe> <category> low_prod lgtm \
     --description $'Idea:\n- ...\n\nRationale for data used:\n- ...\n\nRationale for operators used:\n- ...'
   ```
3. Submit via `python research_cli.py alpha submit <alpha_id> --yes` and verify live read-back with `python research_cli.py alpha get <alpha_id>`.

## 5. Durable Memory Writeback

For every permanent platform finding (`LOW_DURATION`, crowding blacklists, NaN operator edge cases, theme/timeout limits): record concise 3–5 bullet notes under `<research_dir>/memory/<slug>.md`, update `<research_dir>/closed-families.json` when a direction is permanently blocked, and update `<research_dir>/open-threads.md`.
