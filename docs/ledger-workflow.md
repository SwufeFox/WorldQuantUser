# 状态机实验流程与台账复盘（v4）

v4 版本采用**常驻单写入者 Daemon + 非阻塞 CLI + SQLite WAL/Delta-Parquet 三层存储 + 持久化门禁状态机**替代旧版文件队列与阻塞式长命令。运行状态、槽位日志与 BRAIN Labs 工单持久化在 `<research_dir>/workspace.db`（SQLite WAL），日度 PnL 主存储使用 `<research_dir>/pnl/` 下的不可变 `base-*.parquet` 和 `deltas/*.parquet`，由 `meta.sqlite` 发布生效的版本，不可变冻结凭证保留在 `runs/<run_id>-selection.json`，台账证据与失败记录持久化在 `<research_dir>/alpha-registry.jsonl`。

> 在仓库根目录执行命令；若有多个研究目录，请始终传递同一个 `--research-dir PATH`。先运行 `python research_cli.py brief` 核对 `data.research_dir` 与工作区状态；当遇到连续逻辑合理但模拟异常、字段分布/覆盖不确定或多字段共线性检验需求时，通过 `python research_cli.py labs open`（或在门禁态执行 `act RUN_ID request-labs`）向人类协作者委派 BRAIN Labs 诊断工单，停止盲试。

开新会话时，用 `brief` 的 `funnel` 查近期检查失败及原始台账行，用 `coverage` 找有证据的覆盖薄格。
对已有候选用 `brief --alpha ALPHA_ID` 回查历史结论和日 PnL 证据。[摘要口径和证据指针](tooling.md#摘要怎样保持小而可追溯)

## 1. 常驻 Daemon 与短命令工作链

```bash
python research_cli.py daemon start
python research_cli.py brief
python research_cli.py propose SPEC.json
python research_cli.py wait --max-wait 30
python research_cli.py inbox
python research_cli.py inspect RUN_ID
```

- `propose SPEC.json` 进行离线 AST / Python `@alpha(data=[...])` / 重复请求指纹校验，并立即创建处于 `AUTO_PREFLIGHT` 的运行文档返回，**不等待模拟或网络请求**；若 daemon 尚未启动且未在测试禁用模式下，CLI 会按需拉起或使用 `daemon start`。
- 后台 worker 只在读取快照、记录回执与合并写回时持有 `daemon/state.lock`。平台 I/O 和本地 SPC 计算在锁外运行，CLI 可同时响应 `propose`、`cancel` 和配置更新。调度优先级如下。
  1. 主动取消 (`AUTO_CANCELLING`) 与提交核实 (`AUTO_SUBMITTING`)
  2. 入架写描述 (`AUTO_BUFFER`)
  3. 进行中/待启动 FULL 验证 (`AUTO_FULL_VALIDATE`)
  4. 进行中 QUICK (`AUTO_QUICK_SIM`)、PnL 补水 (`AUTO_HYDRATE_PNL`)、预检 (`AUTO_PREFLIGHT`)、未发送新 QUICK (`AUTO_QUICK_SIM`)
  5. 本地 SPC 对比 (`AUTO_SPC`)，不需要 BRAIN 会话。
- 所有需要智能体做出研究/风控决断的节点均自动暂停在 `GATE_*` 态，通过 `wait` 的条件变量即时唤醒或 `inbox` 查询。
- 调度配额护栏可通过 `python research_cli.py daemon config --quota-floor 20 --concurrency 8` 配置：`quota_floor` 仅暂停未启动的新 QUICK 臂；FULL 验证与已受理任务回读仅在平台 `blocked=true` 时暂停。
- 只有 `observed` 状态的配额余额能触发 `QUOTA_FLOOR`。观测已过重置点或缺少重置时间时，QUICK 允许发出一个请求来获取新余额。

## 2. 四门禁状态机全图与转换表

```mermaid
stateDiagram-v2
    [*] --> AUTO_PREFLIGHT: propose
    [*] --> AUTO_SPC: propose SPC
    AUTO_SPC --> COMPLETED: local comparison complete
    GATE_PREFLIGHT_BLOCKED --> GATE_LABS: act request-labs
    GATE_TRIAGE --> GATE_LABS: act request-labs
    GATE_APPROVE_FULL --> GATE_LABS: act request-labs
    AUTO_PREFLIGHT --> GATE_PREFLIGHT_BLOCKED: preflight failed or 3x unchanged defers
    GATE_PREFLIGHT_BLOCKED --> AUTO_PREFLIGHT: act retry-preflight
    GATE_PREFLIGHT_BLOCKED --> DROPPED: act drop
    AUTO_PREFLIGHT --> AUTO_QUICK_SIM: preflight ok
    AUTO_QUICK_SIM --> FAILED: all arms failed
    AUTO_QUICK_SIM --> GATE_TRIAGE: quick complete (train-only visible)
    GATE_TRIAGE --> AUTO_HYDRATE_PNL: act hydrate-pnl
    GATE_TRIAGE --> ARCHIVED: act drop --verdict ...
    AUTO_HYDRATE_PNL --> GATE_APPROVE_FULL: yearly train hydrated
    GATE_APPROVE_FULL --> GATE_TRIAGE: act back-to-triage
    GATE_APPROVE_FULL --> ARCHIVED: act drop --verdict ...
    GATE_APPROVE_FULL --> AUTO_FULL_VALIDATE: act approve-full (freezes selection, opens test view)
    AUTO_FULL_VALIDATE --> REJECTED_AT_VALIDATION: failed checks, self-correlation, test Sharpe or Power Pool budget
    AUTO_FULL_VALIDATE --> GATE_DESCRIBE: validation passed
    GATE_DESCRIBE --> AUTO_BUFFER: act describe --name --category --tags --description
    GATE_DESCRIBE --> ARCHIVED: act drop --verdict ...
    AUTO_BUFFER --> GATE_CONFIRM_SUBMIT: shelved & seed stored
    GATE_CONFIRM_SUBMIT --> SHELVED: act hold
    GATE_CONFIRM_SUBMIT --> COMPLETED: alpha submit ALPHA_ID --yes and live ACTIVE
    SHELVED --> COMPLETED: alpha submit ALPHA_ID --yes and live ACTIVE
    AUTO_SUBMITTING --> COMPLETED: legacy attempt verified ACTIVE
    AUTO_SUBMITTING --> REJECTED_AT_SUBMIT: rejected checks
```

| 状态 | 类型 | 触发条件 / 协议保证 | 下一步 CLI |
| --- | --- | --- | --- |
| `AUTO_PREFLIGHT` | 自动 | 账本查重与在线字段/算子预检。目录证据不可用时按至少 30 秒间隔重试，默认 3 次，保留更长的 `Retry-After` | 等待或 `cancel RUN_ID` |
| `GATE_PREFLIGHT_BLOCKED` | 门禁 | 预检报错或退避熔断。目录重试耗尽时 `preflight_block.reason` 为 `catalog_unverified`，附目录证据和重试次数 | `act RUN_ID retry-preflight` 或 `act RUN_ID drop --reason ...` |
| `AUTO_QUICK_SIM` | 自动 | 执行 QUICK（遵守 `quota_floor`），将已完成/终态失败写入 `alpha-registry.jsonl` | 等待 `wait` / `inbox` |
| `GATE_TRIAGE` | 门禁 | 仅暴露训练期指标；`inspect` 强制隐藏测试期及验证字段 | `act RUN_ID hydrate-pnl --top 3`（或 `--arms a,b`）或 `drop` |
| `AUTO_HYDRATE_PNL` | 自动 | 对选中候选拉取日频 PnL 并评估训练窗口逐年 Sharpe | 等待 `wait` |
| `GATE_APPROVE_FULL` | 门禁 | **测试窗口仍关闭**。只能批准一条有明确训练期逐年通过证据的 arm。 | `act RUN_ID approve-full [--arms LABEL]` / `back-to-triage` / `drop` |
| `AUTO_FULL_VALIDATE` | 自动 | 按冻结身份跑一条 FULL，要求有效正值 test Sharpe、完整检查与通过的自相关证据。成本审计覆盖 5/10/20 bps，数据缺失时结果为空。 | `inspect RUN_ID` 查看含 `train+test` 与 `cost_audit` 完整结果 |
| `GATE_DESCRIBE` | 门禁 | 验证通过；等待填写候选元数据与官方三段式模板说明 | `act RUN_ID describe --name ... --category ... --tags ... --description ...` |
| `AUTO_BUFFER` | 自动 | `set_alpha_metadata` 写入平台并回读校验一致，再写入 `seeds.jsonl` 与 `workspace.db` 候选书架（兼容自动导入旧版 `submit-buffer.jsonl`） | `shelf list` / `shelf plan` |
| `GATE_CONFIRM_SUBMIT` | 门禁 | 候选已安全入架；**可选择直接提交或暂存候补** | `act RUN_ID hold`（转 `SHELVED`）或 `alpha submit ALPHA_ID --yes`（需 `ALLOW_AGENT_SUBMIT=true`） |
| `GATE_LABS` | 门禁 | 暂停关联 run，等待人类协作者回传汇总统计。其他提案命中开放工单时会收到 `LABS_TICKET_OPEN` 警告并继续预检。 | `labs show TICKET_ID` / `labs resolve TICKET_ID --summary ...` |
| `AUTO_CANCELLING` | 自动 | 等待平台确认取消、已不存在或进入终态。有未决平台回执时继续退避。 | `inspect RUN_ID` |
| `AUTO_SPC` | 自动 | 对指定本地结果文件运行 SPC 对比。 | `wait --run-id RUN_ID` |
| `AUTO_SUBMITTING` | 兼容旧状态 | 对已发送的历史提交只读回查。尚未发送的旧任务回到 `GATE_CONFIRM_SUBMIT`。 | `inspect RUN_ID` 或 `alpha submit ALPHA_ID` |

原生 Multi 的终止错误在台账 `error` 中保存子任务 ID、平台状态、HTTP 状态、等待秒数及安全截取的错误正文。有请求回显时按臂保存。缺少回显时保存同一组未归因回执。

平台取消且没有返回 Alpha 的子任务标记为 `never_evaluated`，明确的输入数量、语法、算子或字段错误标记为 `expression_rejected`。共享回执下无法确认到具体臂时，臂标为 `unattributed_without_result`，子任务原状态和评估标记保留在回执中。`never_evaluated` 表示平台没有提供可归属的评估结果。

少于 16 臂的独立 Multi 探索中，预检能归到单臂的表达式错误标为 `preflight_rejected`，只有通过的臂进入仿真。批次级目录及设置问题继续使用批次预检门禁。

状态摘要用 SQLite 按状态计数。调度只读自动状态，孤儿回收只查槽位。可执行的 FULL 验证走独立通道。FULL 自相关未就绪时遵守服务端等待时间，缺少提示时等 60 秒。等待相关性检查的 FULL 在维护通道按最久未处理的顺序轮转。后续限流或返回空检查时，保留已经回收的 FULL ID 和生产相关待核验的正式回执。

FULL 自相关每轮默认等 10 秒，可用 `daemon config --self-corr-wait-seconds` 调整。
`inspect RUN_ID` 的 `last_error` 区分平台仍在计算与平台报告计算错误，并保留等待时间、回执和下一步查询命令。

单臂仿真连续观察到同一数字进度满 8 分钟时停止本地轮询。检查点和台账以 `PLATFORM_STALLED` 保存进度、持续秒数、响应键及回执地址。已接受的任务仍占用平台槽位，只有确认终态或取消才释放该槽位。

## 3. 协议级训练/测试隔离（Train/Test Firewall）与 L0/L1/L2 统一槽位漏斗

- **统一加权 Slot Broker 与门禁 WIP 背压**：`daemon` 后台 worker 与 `wave run` 共用 `simulation_slots.py` 持久化槽位池（`GLB=2` 槽位、其余区域 `1` 槽位，总上限 `8` 槽位），并在 `AUTO_FULL_VALIDATE` / `AUTO_CANCELLING` 活跃时自动对 `wave run` 施加让槽背压；同时默认启用看板在制品上限 `max_pending_gates = 24`（可通过 `daemon config --max-pending-gates N` 调整，`0` 关闭），待决 `GATE_*` 满载时对新 `propose` 返回 `RESOURCE_EXHAUSTED` 并暂缓新增门禁态晋升。
- **L0 → L1 → L2 三级漏斗与 DSR/LOYO 统计严谨性门控**：`L0` 编译期门禁（`physics_lint.py` 分赛道物理与行为金融学异象期限匹配检查 + `workspace.db` `beliefs` 证伪骨架拦截 + 沉没成本边际收益递减冷却 `diminishing_returns_cooling` + 奥卡姆基线对照提醒 + `scope_leases` 并发租约 + `prior_gate`/`prior_ranker`）→ `L1` 同构 Multi-Sim 筛查（当 `testPeriod != P0Y` 且未显式开启 `--show-test` 时，强制只读 `split["train"]` 训练期指标并屏蔽 `_fetch_ba` 与 `LOW_2Y_SHARPE`）→ `wave run --promote-top K [--auto-approve-full]` 自动将达标候选晋升为 `L2` v4 状态机运行。开启 `--auto-approve-full` 时额外核查多重检验 `DSR >= 0.70`、Top-5 单日收益占比 `<= 0.55` 及 `LOYO` 留存率 `>= 0.40`，不达标候选自动驻留 `GATE_APPROVE_FULL`（附 `STATISTICAL_RIGOR_HOLD`）而不自动解封测试集。
- `public_run_view`（被 `inspect`、`inbox`、`wait`、`propose`、`act` 共用）在 `PRE_FREEZE_STATES`（`AUTO_PREFLIGHT` 至 `GATE_APPROVE_FULL`）或 `selection_frozen == false` 时，协议层自动剔除行内的 `test`、`test_sharpe`、`test_fitness`、`test_turnover`、`retention`、`checks`、`cost_audit`、`validation` 与 `out_of_sample.test`。
- 提案中的所有 arm 必须使用相同的有效模拟设置。不同中性化、衰减或范围配置分开提案。QUICK 的训练指标只取显式训练分段。
- 只有在 `act RUN_ID approve-full`（或 `--auto-approve-full` 经训练期逐年与 DSR/LOYO 校验通过后）不可逆地冻结 `runs/<run_id>-selection.json` 并置 `selection_frozen = true` 后，`inspect RUN_ID` 才打开 `test_view_open: true` 并暴露测试期留存、平台实时 checks 与成本净 Sharpe。批准动作和显式查看测试窗口写入 `workspace.db` 的 `view_logs` 表（兼容自动导入旧版 `views.jsonl`）。
- `act RUN_ID drop --verdict falsified|no_go` 会自动将 `(scope, dataset_id, skeleton_hash)` 写入 `workspace.db` 的 `beliefs` 表；`propose`、`AUTO_PREFLIGHT`、`wave gate` 与不带 `--gate` 的 `wave run` 均默认必跑 `beliefs` 判例拦截、沉没成本平台期熔断与 `scope_leases` 租约检查（仅在显式传 `--ignore-beliefs` 时豁免），直至显式配置的 `reopen_when`（如 `rules_snapshots` 倍率变更或指定关联 `labs_tickets` 诊断完结）触发自动重开。

## 4. Power Pool 官方说明模板与 `GATE_DESCRIBE`

提交元数据在 `GATE_DESCRIBE` 阶段即做严格离线校验，不通过则拒绝进入 `AUTO_BUFFER`：
- `name` 非空；`category` 为 `ANALYST`、`FUNDAMENTAL`、`PRICE_VOLUME`、`SENTIMENT` 或 `VOLUME`；`tags` 至少一项。
- `description` 去掉首尾空白后至少 100 字符，且逐字包含三个标题行：
  - `Idea:`
  - `Rationale for data used:`
  - `Rationale for operators used:`
- 每个标题独占一行后接至少一个 `- ` 列表项；旧版 `IDEA:` / `RATIONALE:` 会被拒绝。`AUTO_BUFFER` 会调用 `set_alpha_metadata` 写入平台并回读 `regular.description` 严格一致后才落盘至 `workspace.db`（`description_seeds` 与 `shelf_*` 表，兼容自动导入旧版 `seeds.jsonl` / `submit-buffer.jsonl`）。

## 5. 台账分析、失败留痕与旧版工作区迁移

```bash
python research_cli.py ledger analyze --group-by scope --limit 8
python research_cli.py ledger analyze --region ASI --delay 1 --mode QUICK --group-by mechanism --cost-bps 10 --max-turnover 0.20 --limit 8 --yearly
```

- **失败记录**：终态失败写入 `alpha-registry.jsonl`，带 `failure:` 稳定键与 `execution_outcome=failed`，不会把技术报错自动当成假设被证伪（`falsified`）。
- **检查覆盖态 (`checks_state`)**：区分 `observed`、`missing`、`stale`、`partial`；缺失和 `PENDING` 均保持未知，不能视为通过。
- **训练期参数与逐年口径**：默认 `--min-train-sharpe 1.0`、`--cost-bps 10`；逐年 `pass` 要求至少 3 个完整训练日历年（含 1 月和 12 月观测且 ≥145 个有效日值），最差年 > 0，近三年均值 ≥ 1.0，无连续三年 < 0.3，并在 `rigor` 字段附带 `PSR`、`DSR`、`T_eff`、`top5_day_share` 与 `loyo_retention`。
- **候选架实时账本碰撞剔除与次模序列规划**：`shelf plan --max-correlation 0.70 [--daily-quota K]` 先在已验证训练窗口上剔除与最新活跃账本发生碰撞的陈旧候选（`evicted_stale_collisions`），求取最大权重独立子集后按动态虚拟账本 Sharpe 与 `GAP_2/3` 金字塔一次性点亮次模增益排序。`optimal: false` 表示搜索预算耗尽，当前组合可行，最优性未确定。
- **v3 工作区迁移**：旧目录存在 `backlog/` 或 `backlog-results/` 时，先预览再迁移：
  ```bash
  python research_cli.py daemon migrate --dry-run
  python research_cli.py daemon migrate
  ```
  预览不写入存储。正式迁移把旧批次导入 `workspace.db`。已有训练证据的 QUICK 批可进入 `GATE_TRIAGE`，缺少冻结证据的旧 FULL 批保留在 `ARCHIVED`。旧版 `runs/*.json` 不再自动导入：若还有这类文件，先手工核对再决定是否重跑。经过验证的数据缓存和原队列目录可归档至 `legacy-v3-archive/`。迁移统计包含 run、PnL、槽位和 datafields。
- **高吞吐 `wave` / `ra` / `super` 血缘回写与防火墙**：通过 `wave run`、`ra simulate/resume`、`super simulate` 执行的批次会自动登记为 `workspace.db` 中的 `COMPLETED` 运行及 `alpha-registry.jsonl` 记录；非零 `testPeriod` 默认屏蔽测试期指标并截断本地 PnL 相关性窗口，传 `--show-test` 记入 `view_logs`。`inspect` 与 `wave` 同步输出顾问账本边际贡献 `delta_v_book`。
