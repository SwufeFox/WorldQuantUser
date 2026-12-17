---
name: wq-coordinator
description: >-
  Main coordinator workflow for WorldQuant BRAIN alpha research: keeping 8/8
  simulation slots busy via research_cli.py wave run, orchestrating parallel
  Field Scout, Forum/Literature Hunter, and Red-Team Auditor subagents,
  enforcing pre-submit double gates (preflight_submit.py + alpha describe),
  and persisting durable memory writebacks. Activate for end-to-end BRAIN
  research orchestration or submission workflows.
---

# WorldQuant Research Coordinator (`wq-coordinator`)

Own simulation throughput, final GO/NO-GO arbitration, and pre-submit hard gates.
Delegate field discovery, forum/paper mining, and crowding audits to specialized
subagents so the 8-slot simulator never sits idle.

## 1. Grounding After Start or Compaction

1. Read `/srv/work/MEMORY.md` and `/srv/work/RESEARCHER.md`.
2. Check active themes, quotas, and latest alphas via CLI (never raw HTTP):
   ```bash
   cd /srv/work/src/WorldQuantUser
   /srv/work/venv/bin/python research_cli.py themes
   /srv/work/venv/bin/python research_cli.py alpha list --order=-dateCreated --limit 15 --compact
   ```

## 2. Parallel Multi-Agent Division of Labor

| Subagent Role | Skill to Load | Responsibility | Artifact Handed Back |
| :--- | :--- | :--- | :--- |
| Field Scout | `wq-field-scout` | `catalog scout` / `field-audit` / `gate_arms.py` | Gated `arms.allowed.json` + 3-line hypotheses |
| Forum & Literature Hunter | `wq-forum-literature` | `forum digest` / `paper` / `docs` | Structural patterns + rule updates in `intel/` & `memory/` |
| Red-Team Auditor | `wq-redteam-auditor` | `alpha audit` / `corr --vs-book` / `crowd-proxy` / `preflight_submit.py` | Ranked GO/NO-GO table with net Sharpe & live check gates |

## 3. High-Throughput Wave Dispatch (`wave run`)

1. Always gate new specs offline before spending quota:
   ```bash
   /srv/work/venv/bin/python tools/gate_arms.py SPEC.json --out-dir /srv/work/data/worldquant-research/specs/<batch>_gate
   /srv/work/venv/bin/python research_cli.py wave run <batch>_gate/arms.allowed.json --dry-run
   ```
2. Launch **one unified single-process wave** (`--workers 8`). `fast_wave.py` now auto-caps batch sizes by `(region, neutralization)` (`CHN/EUR SUBINDUSTRY=10`, `EUR FAST/STATISTICAL=6`, `GLB SUBINDUSTRY=4`, `GLB STATISTICAL/FAST=3`, `GLB heavy=2`):
   ```bash
   /srv/work/venv/bin/python -u research_cli.py wave run \
     <batch>_gate/arms.allowed.json \
     --ledger /srv/work/data/worldquant-research/specs/<batch>_ledger.jsonl \
     --workers 8 --chunk-size 10 --corr-min-sharpe 1.2
   ```
3. Maintain pure `1pyr` (`effective == 1`, zero PV fields in non-PV alphas) and lean Stage-1 arms (`<=2` fields, `<=4` ops, symmetric `group_rank(-x, industry) - 0.5`).

## 4. Pre-Submit Double Hard Gate (Explicit Verbal `提交 <ID>` Only)

Never submit without explicit verbal `提交 <ID>`, and never edit `ALLOW_AGENT_SUBMIT=0` in `.env`.
1. Run `/srv/work/bin/preflight_submit.py <alpha_id>` and paste full output (exit `1` = strict NO-GO; `HT_*` are informational unless `--high-turnover`).
2. Write structured `name`, `tags` (`1pyr`, region, universe, category, `low_prod`, `lgtm`, plus `cac2026` for CHN), and the official 3-part Power Pool description (`Idea:`, `Rationale for data used:`, `Rationale for operators used:`):
   ```bash
   /srv/work/venv/bin/python research_cli.py alpha describe <alpha_id> \
     --name "<structured_name>" \
     --tags 1pyr <region> <universe> <category> low_prod lgtm \
     --description $'Idea:\n- ...\n\nRationale for data used:\n- ...\n\nRationale for operators used:\n- ...'
   ```
3. Submit via `research_cli.py alpha submit <alpha_id> --yes` and verify live read-back with `research_cli.py alpha get <alpha_id>`.

## 5. Durable Memory Writeback

For every permanent platform finding (`LOW_DURATION`, crowding blacklists, NaN operator edge cases, theme/timeout limits): `grep /srv/work/memory`, write `/srv/work/memory/<slug>.md` (3–5 bullets), and index in `/srv/work/MEMORY.md`.
