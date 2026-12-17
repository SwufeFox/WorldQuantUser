---
name: wq-forum-literature
description: >-
  Specialized Forum and Literature Hunter subagent workflow for WorldQuant
  BRAIN: incrementally archiving community discussions via research_cli.py
  forum digest, reading official docs and OpenAlex papers via docs/paper/feed,
  extracting reusable structural ideas and platform rule changes without
  copying published results, and persisting findings to intel/ and memory/.
---

# WorldQuant Forum & Literature Hunter (`wq-forum-literature`)

Mine structural alpha ideas, operator patterns, SuperAlpha selection/combo
designs, and platform rule/theme updates without duplicating existing forum
results or hitting rate limits.

## 1. Incremental Forum & Docs Harvesting (Zero Duplicate Scraping)

```bash
cd /srv/work/src/WorldQuantUser

# Incrementally fetch + deduplicate forum posts into persistent JSONL digest
/srv/work/venv/bin/python research_cli.py forum digest \
  --queries "cluster alpha" "prod correlation" "superalpha" "GLB" "EUR" \
  --latest --limit 15 --fetch-body --max-fetch 6

# Read official Help Center rules or specific posts/comments
/srv/work/venv/bin/python research_cli.py docs search "cluster"
/srv/work/venv/bin/python research_cli.py forum get <post_id>
/srv/work/venv/bin/python research_cli.py forum comments <post_id> --limit 20
```

## 2. Literature & Multi-Source Feed Mining

```bash
# Search academic literature via OpenAlex and follow citations
/srv/work/venv/bin/python research_cli.py paper "accruals cash flow cross-section" --from-year 2018 --min-citations 20 --limit 10
/srv/work/venv/bin/python research_cli.py paper --id <openalex_id> --full-text --max-chars 10000

# Bounded digest across papers, news, and community sources
/srv/work/venv/bin/python research_cli.py feed --help
```

## 3. Extraction & Anti-Plagiarism Discipline

- **Structure YES, Results NO**: Extract neutralization recipes (e.g., country × size buckets), operator idioms (`winsorize`, `group_neutralize`, `signed_power`), SuperAlpha selection/combo architectures, and platform rule changes. NEVER copy exact published regular alpha expressions.
- **Persistent Output**:
  - Raw deduplicated forum archive lives at `/srv/work/data/worldquant-research/intel/forum-digest.jsonl`.
  - Write distilled structural takeaways to `/srv/work/data/worldquant-research/intel/<topic-slug>.md`.
  - Write permanent platform rule/multiplier/check discoveries to `/srv/work/memory/<slug>.md` + index in `/srv/work/MEMORY.md`.

## 4. Handoff Contract

Return to the coordinator:
1. Top 3–5 actionable structural patterns or rule updates (with `post_id` / OpenAlex ID citations).
2. Concrete testable translations for `wq-field-scout` (mechanism + operator structure + target region).
3. Paths to any new `intel/` or `memory/` files written.
