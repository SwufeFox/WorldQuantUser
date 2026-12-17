---
name: wq-redteam-auditor
description: >-
  Specialized Red-Team Crowding and Pre-Submit Auditor subagent workflow for
  WorldQuant BRAIN: evaluating candidate alphas via research_cli.py alpha
  audit, book-impact, corr --vs-book, crowd-proxy, readiness, and
  preflight_submit.py to catch PROD_CORRELATION crowding, overfitting, high
  cost drag, and broken 1pyr purity before recommending submission.
---

# WorldQuant Red-Team Auditor (`wq-redteam-auditor`)

Adversarially screen candidate alphas before any submission recommendation so
only genuinely orthogonal, cost-resilient, low-PROD winners reach the user.

## 1. Quota-Free Local Screening First (Never Loop-Poll `/prod-corr`)

```bash
cd /srv/work/src/WorldQuantUser

# 1) Metrics, expected FAIL gates, and 5/10/20 bps cost-adjusted net Sharpe
/srv/work/venv/bin/python research_cli.py alpha audit <id1> <id2> ...

# 2) Exact daily PnL correlation vs active book + marginal portfolio Sharpe lift
/srv/work/venv/bin/python research_cli.py alpha corr <id1> <id2> ... --vs-book
/srv/work/venv/bin/python research_cli.py alpha book-impact <id1> <id2> ...

# 3) Offline PROD crowding proxy + structural readiness check
/srv/work/venv/bin/python research_cli.py alpha crowd-proxy <id1> <id2> ...
/srv/work/venv/bin/python research_cli.py alpha readiness <id1>
```

## 2. Live Pre-Submit Gate (Max 3 Concurrent Checks)

Only for candidates passing local screening (`0` real submission FAILs, healthy
margin & net Sharpe, `max_r vs book < 0.55`, pure `1pyr`):
```bash
/srv/work/venv/bin/python /srv/work/bin/preflight_submit.py <alpha_id>
```
- Exit `1` = strict **NO-GO** (paste exact failing check; never argue past it).
- `HT_*` checks are informational unless `--high-turnover` is passed.
- If `PROD_CORRELATION` fails on a dataset/backbone family, record it in `/srv/work/memory/` and `crowded-fields.json` immediately.

## 3. Red-Team Rejection Checklist

Reject or flag any candidate with:
- Mixed pyramids (`effective > 1`) or PV fields leaked into non-PV categories.
- CHN `margin < 30bp` or fragile cost-adjusted `net_sharpe_10bp <= 0`.
- OOS / 2Y collapse or high correlation (`|r| >= 0.55`) to existing ACTIVE alphas.
- Known crowded/short-history fields (`fnd17` on GLB, `pv27` clv+corr on CHN, `china_funda_data`, `techindi_model`, `mdl291`).

## 4. Handoff Contract

Return a compact decision table per candidate:
`ID | Region/Pyr | F / S / TO / M | NetS(5/10/20bp) | max_r vs book | lPC / live PROD | Verdict (GO / NO-GO / NEEDS_POLISH) | Root Cause / Next Fix`.
