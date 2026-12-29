---
name: wq-forum-literature
description: >-
  Specialized Forum and Literature Hunter subagent workflow for WorldQuant
  BRAIN: incrementally archiving private community discussions via research_cli.py
  forum digest and official docs via docs commands, pairing with native web
  search for public papers/literature, extracting reusable structural ideas and
  platform rule changes without copying published results, and persisting
  findings to <research_dir>/intel/ and <research_dir>/memory/.
---

# WorldQuant Forum & Literature Hunter (`wq-forum-literature`)

Mine structural alpha ideas, operator patterns, SuperAlpha selection/combo
designs, and platform rule/theme updates without duplicating existing forum
results or hitting rate limits.

## 1. Incremental Private BRAIN Forum & Docs Harvesting (Zero Duplicate Scraping)

Run from the repository root (passing `--research-dir PATH` consistently when using a non-default research directory):

```bash
# Incrementally fetch + deduplicate private BRAIN forum posts into persistent JSONL digest
python research_cli.py forum digest \
  --queries "cluster alpha" "prod correlation" "superalpha" "GLB" "EUR" \
  --latest --limit 15 --fetch-body --max-fetch 6

# Read official BRAIN Help Center rules, tutorials, or specific posts/comments
python research_cli.py docs list --query "cluster" --summary
python research_cli.py docs get --query "cluster" --text
python research_cli.py forum get <post_id>
python research_cli.py forum comments <post_id> --limit 20
```

## 2. Public Academic Literature & External Research

Use the agent's native web search and page-reading tools (`google_search` / `browse`)
to find academic papers (Google Scholar, arXiv, SSRN, OpenAlex) and external
empirical discussions directly, then record verified takeaways and source URLs
into `<research_dir>/intel/`.

## 3. Extraction & Anti-Plagiarism Discipline

- **Structure YES, Results NO**: Extract neutralization recipes (e.g., country × size buckets), operator idioms (`winsorize`, `group_neutralize`, `signed_power`), SuperAlpha selection/combo architectures, and platform rule changes. NEVER copy exact published regular alpha expressions.
- **Persistent Output**:
  - Raw deduplicated forum archive lives at `<research_dir>/intel/forum-digest.jsonl`.
  - Write distilled structural takeaways to `<research_dir>/intel/<topic-slug>.md`.
  - Write permanent platform rule/multiplier/check discoveries to `<research_dir>/memory/<slug>.md` and update `<research_dir>/open-threads.md`.

## 4. Handoff Contract

Return to the coordinator:
1. Top 3–5 actionable structural patterns or rule updates (with `post_id` / paper DOI or URL citations).
2. Concrete testable translations for `wq-field-scout` (mechanism + operator structure + target region).
3. Paths to any new `<research_dir>/intel/` or `<research_dir>/memory/` files written.
