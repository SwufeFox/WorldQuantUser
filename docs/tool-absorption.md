# Candidate Gates, Submission Planning, Descriptions and Rule Snapshots

Four modules under `research_app/` handle structural Power Pool checks,
multi-candidate submission ordering, structured description assembly and
observed platform-rule persistence. Each module is built directly on the
repository's FASTEXPR AST, check normalization (`check_evidence.py`) and atomic
cache primitives (`cache_store.py`).

| Capability | Module | Responsibility | Live Integration |
| --- | --- | --- | --- |
| Power Pool structural budget | `research_app/pp_budget.py` | Count charged vs. exempt operators (`ts_backfill`, `group_backfill`), data fields (excluding grouping keys) and dataset provenance; combine with observed platform checks. | `alpha get` (`power_pool_budget`), `alpha readiness` (`power_pool_budget`), `promote` (`power_pool_budget`) |
| Independent subset & order | `research_app/submission_planner.py` | Maximize total weight subject to pairwise conflicts (`\|rho\| >= threshold`) and missing measurements. | `triage`, `shelf list`, `shelf plan --max-correlation 0.70` |
| Description assembly & check | `research_app/description.py` | Assemble the official three-section Power Pool description (`Idea:`, `Rationale for data used:`, `Rationale for operators used:`) strictly from supplied catalog notes; verify exact headings, `-` bullet lists, length and near-duplicate ratio against existing seeds. | `alpha readiness`, `alpha describe`, `buffer add` (`description_review`), `promote` (`description_review`) |
| Scoped rule snapshots | `research_app/rules_snapshot.py` | Persist observed check limits, submission quotas and theme multipliers with `source`, UTC `observed_at` and `scope` in SQLite WAL `workspace.db` (`rules_snapshots`, auto-importing legacy `rules-snapshot.jsonl`). | `alpha readiness`, `promote`, `buffer add`, and `themes list` |

## Invariants

All four modules enforce deterministic computation and explicit uncertainty:

* **Power Pool budget (`pp_budget`)**:
  * Counts every function call and infix/unary/ternary operator from `fastexpr_ast`,
    exempting `ts_backfill` and `group_backfill` from the charged count.
  * Prefers the platform's integer `regular.operatorCount` when present (`operator_count_source: "platform"`)
    and labels local counts as `"ast"`.
  * Treats missing field-to-dataset mappings as unresolved issues rather than assuming
    single-dataset membership.
  * In `gate_summary`, formal platform `FAIL` / `ERROR` verdicts always block, Power Pool
    correlation enforces `< 0.5` strictly (`0.5` blocks even if a Regular exception passed),
    and `PENDING` or missing checks remain `unknown` rather than `pass`.
* **Submission planner (`submission_planner`)**:
  * Treats strongly negative correlations (`|rho| >= threshold`) as conflicts (same exposure with opposite sign).
  * Never treats an unmeasured pair as independent: pairs without finite measured correlations
    are listed in `unknown_pairs` and cannot be co-selected into the same independent subset.
  * Operates strictly on caller-supplied train weights and train-period daily PnL correlations.
  * `shelf plan` uses the earlier recorded test start for each pair. It compares the unrounded absolute correlation over at least 120 shared training days with the requested limit in `(0, 1]`.
  * `optimal` is true when the search proves the maximum weight. If the search reaches its budget, the plan still respects every conflict and reports `optimal` as false.
* **Description compiler (`description`)**:
  * Refuses to produce a draft when `idea`, `fields`, or any referenced field/operator note is missing.
  * Uses the exact headings from `getting-started-power-pool-alphas`: `Idea:`,
    `Rationale for data used:` and `Rationale for operators used:`. Each heading must be on its
    own line and followed by at least one `- ` bullet; the old all-caps `IDEA:` / `RATIONALE:`
    form is rejected.
  * Synthesizes default data and operator rationale text solely from the supplied inputs without inventing
    polarity or neutralization claims.
  * `alpha describe`, `buffer add`, `promote`, the seed store and new submissions require a valid
    official template. `buffer add` also requires the platform `regular.description` to match
    `--description`, so writing the description remotely is a real prerequisite rather than an
    optional convention. Near-duplicate similarity remains visible in `description_review`.
* **Rule snapshots (`rules_snapshot`)**:
  * Extracts only check limits, submission quotas, and theme multipliers actually present in
    platform check payloads, tagging each record with `source: "platform_check"`, UTC `observed_at`,
    and `scope`.
  * Persists changed `(name, scope)` observations atomically into the workspace SQLite WAL
    `rules_snapshots` table via `workspace_db.record_observed_rules` (auto-importing any legacy
    `rules-snapshot.jsonl`), and readers query stored rows via `workspace_db.list_rules_snapshots`.
