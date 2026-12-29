# AGENTS.md

## Follow one execution path

```bash
python research_cli.py daemon start
python research_cli.py brief
python research_cli.py inbox
```

Read `research_dir`, source existence, open questions, and pending `GATE_*` items
before choosing a direction. Missing or empty local records do not mean a
direction is untested. Use the same `--research-dir` for every step.

| Step | Command and decision |
| --- | --- |
| Inspect | `brief` and `inbox` / `runs` summarize ledger evidence, pending interaction gates, and active `AUTO_*` runs. |
| Propose | Put the question in the spec's `idea` (spec or per-arm) and stable arm labels, then run `python research_cli.py propose SPEC.json`. It validates offline without waiting on BRAIN and enters `AUTO_PREFLIGHT`. |
| Wait / Wake | Run `wait --max-wait 30` (or check `inbox` later) until the resident daemon advances a run to a `GATE_*` pause point (`GATE_PREFLIGHT_BLOCKED`, `GATE_TRIAGE`, `GATE_APPROVE_FULL`, `GATE_DESCRIBE`, `GATE_CONFIRM_SUBMIT`). |
| Gate 1 & 2 | At `GATE_TRIAGE`, `inspect RUN_ID` shows train-only metrics (protocol Train/Test firewall). Call `act RUN_ID hydrate-pnl --top 3` (or `--arms ...`) -> daemon reaches `GATE_APPROVE_FULL`. Call `act RUN_ID approve-full` to freeze `runs/<run_id>-selection.json` and open the test view, or `drop --verdict falsified`. |
| Validate & Gate 3 | `AUTO_FULL_VALIDATE` runs FULL sim, live checks, self-correlation, and 5/10/20 bps cost audit, pausing at `GATE_DESCRIBE` (or `REJECTED_AT_VALIDATION`). Call `act RUN_ID describe --name ... --category ... --tags ... --description ...` with the official Power Pool template. |
| Gate 4 & Shelf | `AUTO_BUFFER` verifies remote description parity and records description seeds + candidate shelf entries in `workspace.db` (auto-importing legacy `seeds.jsonl` / `submit-buffer.jsonl`). At `GATE_CONFIRM_SUBMIT`, call `act RUN_ID hold` (-> `SHELVED`) or `alpha submit ALPHA_ID --yes` (requires `ALLOW_AGENT_SUBMIT=true`). |
| Review | `ledger analyze --group-by scope`, then narrow to the mechanism and inspect failures (`rejected`/`falsified`/`no_go`) alongside candidate leads. `shelf list` / `shelf plan` plan independent submissions. `shelf sync` refreshes recorded shelf statuses from the platform. |

Keep a single resident daemon per workspace (`daemon start` / `daemon stop` /
`daemon status` / `daemon ping` / `daemon reload`), which hosts both the
loopback HTTP state-machine scheduler and the bounded-pool warm-memory
Unix-socket CLI/GM server in one process. Subagents may draft separate specs,
call `propose` (optionally with `--gate --top N`) for new hypotheses, inspect
runs (`inspect RUN_ID`), and analyze the ledger (`ledger analyze`), but must not
bypass `daemon/state.lock`, manually edit `workspace.db` / `runs/*.json`, or
rename arms to evade duplicate detection (`request_fingerprint` / `exact_repeat`).

The detailed state transition guide lives in
[docs/ledger-workflow.md](docs/ledger-workflow.md). Use `help COMMAND` for
options and examples; use `schema COMMAND` for its machine contract.
For throughput, shared budgets and concurrency measurements, read
[docs/fast-backtest.md](docs/fast-backtest.md).

## Read progress literally

- `ok: true` means the CLI/IPC call was handled. Read `state`, `execution`,
  `unchanged_defers`, `stalled`, `next_wake_at`, and `allowed_actions` on each run.
- Repeated identical `next_wake_at` or `stalled: true` requests diagnosis via
  `inspect RUN_ID` / `last_error`; `AUTO_PREFLIGHT` automatically trips to
  `GATE_PREFLIGHT_BLOCKED` after `max_unchanged_defers` (default 3) unchanged retries.
- Terminal execution failures are recorded into `alpha-registry.jsonl` with
  `failure:` keys and original error text; they are not automatic scientific
  falsifications (`falsified`).
- `alpha submit` reconciles uncertain attempts using platform read-back and the
  per-alpha submission journal. The legacy `AUTO_SUBMITTING` worker also uses
  read-only reconciliation.
- Every candidate description passed to `act RUN_ID describe` must use the
  official Power Pool template: exact headings `Idea:`,
  `Rationale for data used:`, `Rationale for operators used:`, each followed by
  `- ` bullets, with at least 100 trimmed characters total.

## Research loop

- Establish the question, known evidence and the next uncertainty to resolve.
  For open exploration, consider a few distinct economic explanations before
  selecting fields or tuning an expression.
- Separate observations, interpretations and untested hypotheses. A high score
  is a lead, not a mechanism. Check `tools/unit_report.py --dataset DATASET` and
  `ledger list` before calling a family new.
- Choose an experiment that distinguishes explanations (`design: explore` vs
  controlled `add`/`drop`/`parallel`/`rescue` with a `control` arm).
- For Python, declare `language: PYTHON`, `lookback`, and `@alpha(data=[...])`.
  `propose` validates Python syntax and declarations statically before queueing.
- Keep `open-threads.md` in the research directory: one
  `- [open] **question** — evidence; next discriminating check` or
  `- [closed] **question** — conclusion; evidence; reopening condition`
  per line.

## 人类协作者的 BRAIN Labs 沙盒能力

用户随时可在隔离环境 BRAIN Labs 中执行 Python 分析（pandas/numpy/sklearn/xgboost），直接检查 In-Sample 原始 Datafield 的分布、缺失结构、覆盖率、极值、字段间相关性及滚动 ML 交互，但无法导出原始数据。

**触发委派规则**：当你遇到以下情况时，**停止继续生成盲试表达式消耗模拟额度**，改为通过 `research_cli.py labs open`（或在状态机门禁下通过 `act RUN_ID request-labs`）向用户下发一份简洁的“Labs 诊断工单”：
1. 同一数据集或字段连续多次逻辑合理但模拟结果异常（高换手、收益极端集中、子样本骤降）——可用 `labs suggest` 核查。
2. 不确定字段的真实更新频率、覆盖率、长尾极值或行业缺失特征。
3. 需要验证多字段共线性、去冗余或探索非线性/条件分段交互结构。

**工单格式**：注明 `Region/Universe/Delay`、`目标字段`、`待验证的具体定量问题`、`期望用户回传的汇总统计指标`（禁止导出原始数据），以及基于诊断结果的下一步分支方案。新提案命中同作用域的 `OPEN` 工单时，`propose` 返回 `LABS_TICKET_OPEN` 警告并继续预检。

## Execution invariants

1. `propose` validates syntax and spec structure locally with zero BRAIN quota
   before entering `AUTO_PREFLIGHT` (and `--gate` / `--top N` runs offline GM +
   `prior_gate` + `prior_ranker` gating before enqueueing); online field/operator
   lint and duplicate checks happen inside the daemon before any simulation POST.
2. Check `auth check` (or `auth sync` on Consultant accounts) before designing
   around an unfamiliar account or region. Reuse the session cache; use `--relogin`
   only when it is actually stale.
3. Prefer `catalog fields --expressions` for field wrappers. Inspect structured
   checks and comparisons when deciding what an experiment demonstrated.
4. Train data supports design and selection; view test data ONLY after
   `act RUN_ID approve-full` freezes `runs/<run_id>-selection.json`.
   `inspect` enforces this protocol-level Train/Test firewall automatically.
5. Keep credentials out of chat, logs and commits. `.env`, session caches, and
   `daemon/endpoint.json` bearer tokens are private.
6. Structured commands, including `help` and `schema`, write one JSON document
   to stdout. Terminal `--help` and `--version` write text. Progress goes to
   stderr. Branch on `error.code` for structured errors (see `schema`).
7. Code lives in the repo; results, `runs/`, `daemon/`, evidence, caches and
   throwaway scripts live in the research directory. Legacy v3 `backlog/` and
   `backlog-results/` directories can be imported once via `daemon migrate`.

## Changing the code

| Concern | Owner |
| --- | --- |
| Invocation, PEP 621 `wq` entry point, workspace, JSON envelope, saving, exit codes, warm Unix-socket client | `research_cli.py`, `research_app/app.py`, `research_app/app_socket.py`, `research_app/wq_client.c` |
| Arguments, normalized 25-command subparser groups, help, generated schema | `research_app/parser.py`, `research_app/parser_groups.py`, `research_app/parser_schema.py` |
| Shared errors, output, settings, sessions, regional breakeven/Sharpe bars | `research_app/runtime.py`, `research_app/stats.py` |
| Persistent 4-gate state machine, L2 wave promotion, firewall, workspace migration | `research_app/state_machine.py` |
| SQLite WAL workspace store (v8: `runs`, `slot_journals`, `labs_tickets`, `shelf_*`, `view_logs`, `metadata_logs`, `rules_snapshots`, `description_seeds`, `beliefs`, `scope_leases`) | `workspace_db.py` (facade), `db/` (`schema`, `runs`, `labs`, `shelf`, `beliefs`), `research_app/epistemic.py` |
| Delta-Parquet + SQLite WAL primary PnL store & vectorized book panel | `pnl_store.py`, `pnl_panel.py`, `research_app/pnl_snapshot.py` |
| BRAIN Labs diagnostic tickets & blind-sim guardrails | `research_app/labs.py` |
| State-machine autonomous step workers, cost audit, slot & lease reconciliation | `research_app/sm_workers.py` |
| Resident single-writer HTTP loopback daemon & non-blocking CLI handlers | `research_app/daemon.py` |
| Bounded workspace brief, book health/independence, Osmosis planner, Consultant scope & $\Delta V_{\text{book}}$ | `research_app/brief*.py`, `research_app/book_state.py`, `research_app/book_marginal.py`, `research_app/independence.py`, `research_app/consultant_scope.py`, `research_app/osmosis.py`, `research_app/breeding.py` |
| Simulation, ablation, comparisons, spec normalization | `research_app/exp_*.py`, `research_app/guarded_sim.py` |
| Catalog, scope-leased field scouting, offline field mining, admission, track-aware validation | `research_app/catalog.py`, `research_app/mine.py`, `research_app/batch_admission.py`, `research_app/validation.py` |
| Training selection and candidate shelf | `research_app/selection.py`, `research_app/buffer_cmd.py` |
| Power Pool budget, submission planning, descriptions, rule snapshots | `research_app/pp_budget.py`, `research_app/submission_planner.py`, `research_app/description.py`, `research_app/rules_snapshot.py` |
| Platform alphas, unified offline/live preflight, active book & crowding proxies | `research_app/alphas.py`, `research_app/alpha_readiness.py`, `research_app/alpha_book.py`, `research_app/alpha_preflight.py`, `research_app/crowd_proxy.py`, `research_app/local_corr.py` |
| SuperAlpha (with projected crowding-constrained combo solver), Region-Agnostic submissions, gate replay benchmark & local ledger analytics | `research_app/superalpha.py`, `research_app/region_agnostic.py`, `research_app/ledger*.py`, `research_app/{pairs,legs,prune,benchmark,mechanisms,styles}.py`, `registry_index.py`, `ledger_analytics.py` |
| Pre-sim gate/ranker, unified Slot-Brokered L1/L2 wave submission, lineage bridge, harvest & warm GM suite | `research_app/presim_gate.py`, `research_app/fast_wave.py`, `research_app/wave_lineage.py`, `research_app/harvest.py`, `research_app/gm_suite.py` (lazy CLI bridge to `tools/{gm_audit,prior_ranker,svd_orth_audit,rsm_optimizer}.py` and `tools/_gm_common.py`) |
| Account, Consultant `auth sync`, themes, incentives, private BRAIN docs/forum, route classification | `research_app/account.py`, `research_app/themes.py`, `research_app/incentives.py`, `research_app/docs_reader.py`, `research_app/reference.py`, `research_app/research_route.py` |
| Research-file contract, AST/track-aware physics lint IR, check normalization, weighted slot broker and BRAIN client | `research_config.py`, `fastexpr_ast.py`, `physics_lint.py`, `expression_lint.py`, `check_evidence.py`, `simulation_slots.py`, `simulation_multi.py`, `machine_lib.py`, `brain_core/` (`config`, `errors`, `auth`, `catalog`, `transport`, `simulations`, `alphas`, `client`) |

Put behavior in its owning module and bind it explicitly in `parser.py` /
`parser_groups.py`. Core libraries (`*.py` at repo root + `brain_core/*.py` +
`db/*.py`, excluding `research_cli.py`) must not import `research_app` or `tools`;
`research_app` must not import `tools` (other than `gm_suite.py`'s lazy
in-process tool bridge). `machine_lib` raises `BrainError` subclasses; every
`CliError` must provide an actionable `hint`, and every public
module/class/function must have a docstring.

Preserve the JSON envelope and documented error/exit codes. Update meaningful
behavioral coverage in `tests/test_contract.py` and `tests/test_state_machine.py`,
and run the offline pytest suite without credentials:

```bash
python -m pytest -q
```

Update the relevant usage documentation; keep [docs/tooling.md](docs/tooling.md)
and [docs/ledger-workflow.md](docs/ledger-workflow.md) accurate when tools or
states change.
