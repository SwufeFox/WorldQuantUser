# 工具地图

按研究问题选择命令。日常使用 `research_cli.py`，后台跑批见文末的 runner。
具体参数以当前 CLI 的 `help` / `schema` 为准。

## 先从统一 CLI 进入

研究工作沿单一状态机主路径推进：`daemon start` 启动单写入者后台进程，`propose` 提交非阻塞实验规格，`wait` / `inbox` 接收门禁事件，`inspect` 在冻结前仅看训练期证据，`act` 在四个交互门禁推进或丢弃，`ledger analyze` 复盘台账，`shelf` 规划候选提交。
操作步骤集中在 [状态机实验流程与台账复盘](ledger-workflow.md)，错误码、状态诊断与安全恢复见 [错误码与恢复指南](errors.md)，吞吐量的测量口径见 [快速回测方法论](fast-backtest.md)。AI Agent 可直接读取仓库内技能 [`.agents/skills/worldquant-research-cli/SKILL.md`](../.agents/skills/worldquant-research-cli/SKILL.md) 对齐工作链。下文是按需查询的命令参考。

```bash
python3 research_cli.py brief                 # 当前状态、待审 GATE_* 与活跃 AUTO_* 计数
python3 research_cli.py help                  # 命令总览
python3 research_cli.py help catalog fields   # 具体命令的参数与示例
python3 research_cli.py schema propose        # 单个命令的机器契约
```

常用工作命令与归一化领域命名空间（共 25 个顶层命令）：
- **常驻守护与状态机**：`daemon start|status|ping|reload|config|migrate|stop`、`brief [--sync]`、`propose SPEC.json [--gate --top N --track pyramid|pp|osmosis --ignore-beliefs]`、`inbox [--gate GATE_*]`、`runs [--state ...]`、`inspect RUN_ID [--arm LABEL]`、`act RUN_ID ACTION`、`wait [--run-id ID] [--max-wait 30]`、`cancel RUN_ID`、`shelf list|plan|sync`。
- **L0/L1/L2 高吞吐漏斗与 GM 离线套件**：`wave run SPEC.json [--gate --top N --track ... --ignore-beliefs --promote-top K --auto-approve-full]`（无论是否传 `--gate` 默认必过 `beliefs` 判例与并发 `scope_leases` 卡口；与 `daemon` 共享加权 8 槽位 Slot Broker：GLB=2/FAST=1、L1 强制只读训练期分割指标、达标候选自动晋升 L2 状态机）、`wave gate SPEC.json [--top N --track ... --respect-leases]`、`wave harvest`、`gm spec|ledger|pyramids|prior|svd|rsm [--text]`。
- **账户、顾问同步与本地缓存（`auth`）**：`auth check`、`auth sync`（一键同步官方 Pyramids、Consultant `stage=OS` 范围、排行榜、收入达标度与 Themes）、`auth profile --consultant`、`auth competitions`、`auth leaderboard`、`auth themes`、`auth messages`、`auth activities`、`auth teams`、`auth api-probe`、`auth cache info|clear`、`auth logout [--remote]`。
- **目录直查、并发租约排雷与离线字段挖掘（`catalog`）**：`catalog fields fundamental6`、`catalog dataset DATASET_ID`、`catalog field FIELD_ID`、`catalog scout [--lease-ttl 1800 --lease-owner AGENT --no-fields --emit-spec SPEC.json]`、`catalog mine [--unused-only]`、`lint [--track pyramid|pp|osmosis|super]`。
- **活跃组合与顾问激励（`book`）**：`book list [--income]`、`book impact ID ... [--joint]`、`book health [--pool]`、`book independence`、`book marginal ID`、`book pyramids sync|status`、`book osmosis status|plan|apply [--text]`。
- **平台 Alpha、SuperAlpha 投影拥挤度求解与统一预检（`alpha` / `super`）**：`alpha preflight ID ... [--offline | --audit-only | --track ... | --idea ... --apply-description]`、`alpha describe ID ...`、`alpha submit ID --yes`、`alpha get ID [--correlations]`、`alpha near "rank(close)"`、`alpha self-corr ID [--local]`、`alpha prod-corr ID`、`alpha pp-corr ID`、`alpha crowd-proxy`、`super selection [--optimize --offline --target-prod 0.65 --max-turnover 0.25 --apply-tag sa_opt_<region>]`、`super readiness [--optimize]`。
- **本地台账、认知记忆（`beliefs` / `leases`）与离线门禁回放基准（`ledger`）**：`ledger list|analyze|ask|record|label|sync|fmt|compare|ablate|breed|pairs|legs|prune|views|coverage|impact|lineage|mechanisms|styles|stability|decay|convergence|cards|form|probe`、`ledger beliefs list|add|reopen`、`ledger leases list|acquire|release`、`ledger benchmark [--replay-gates --asof ...]`（传入 `--asof` 时严格按 `< asof` 训练先验树、评测 `>= asof` 时间外队列）。
- **Python 调用门面**：脚本或 Notebook 直接使用 `with machine_lib.BrainClient() as brain:`，按需加载缓存会话并在遇到过期 401 时自动重登一次；命令行亦支持 PEP 621 `wq` 快捷命令。

常用路径是 `catalog` 找数据、`lint --track ...` 检查物理与赛道规则、`propose [--gate]`（或 `wave run --gate --promote-top K`）提交模拟、`wait` / `inbox` / `inspect` / `act` 推进、用 `ledger compare` 和 `ledger analyze` 复盘证据并沉淀 `ledger beliefs`、用 `alpha preflight [--offline]` 做提交前把关。
`ledger list` 同时支持标签、字段、机制和指标筛选。

所有 CLI 命令共用 `--save PATH`、`--compact`、`--quiet`、`--research-dir PATH`，
参数放在哪一级都有效。`--save` 原子保存与 stdout 完全相同的 JSON envelope，
也保存结构化错误，但会拦截写入 `runs/`、`daemon/`、`workspace.db` 及其日志、PnL 和 catalog 缓存、`alpha-registry.jsonl`、`submit-buffer.jsonl` 与 `seeds.jsonl`。

实现位置按职责固定：参数、子命令分组、帮助和 schema 在 `research_app/parser.py`、
`parser_groups.py`、`parser_schema.py`；执行边界与热套接字转发在 `app.py`、`app_socket.py`、
`wq_client.c`，公共 CLI 约定在 `runtime.py`。状态机、模块化 SQLite 存储（`db/`）与常驻守护在 `state_machine.py`、
`sm_workers.py`、`daemon.py`、`brief.py`、`epistemic.py`。模拟前分赛道物理检查与离线门禁排序在 `physics_lint.py`、`presim_gate.py`。
目录查询、表达式检查、实验对比、平台 alpha（含统一离线/在线提交前预检与活跃账本）、本地台账分别在
`catalog.py`（及 `mine.py`）、`validation.py`、`exp_compare.py`、`alphas.py`（及 `alpha_readiness.py`、
`alpha_book.py`、`alpha_preflight.py`）、`ledger.py`（及 `benchmark.py`）。账户与缓存、私有文档与论坛检索在 `account.py`、
`docs_reader.py`、`reference.py`。这些是内部模块，入口仍是 `research_cli.py`（或 `wq`）；改命令时直接修改、测试所属模块。

检查状态由 `check_evidence.py` 统一归一和汇总；台账写入、历史回放共用
`alpha_registry.py` 的证据合并逻辑；账号并发预算由 `machine_lib.concurrency_plan`
统一解释。各命令保留自己的研究或提交门槛，不再各自定义 PASS、WARNING、缺失及待定的含义。

CLI 统一按需加载处理模块（常驻 `daemon` 模式下则在单进程内存池预热全部热点模块）。
`help`、`--help` 和 `schema` 直接从参数定义生成输出，与离线 `lint`、`propose` 语法校验均可在未联网环境下运行。

`catalog datasets`、`fields`、`find` 和 `categories` 优先使用匹配当前账户与查询范围的
磁盘缓存，未命中时在同一次命令中复用会话。`--relogin` 和 `--no-cache` 强制刷新会话。
`--refresh-meta` 刷新目录内容，`--meta-max-age` 可缩短允许的缓存年龄，取 `0` 时跳过
目录缓存。刷新失败时，同账户旧快照可以降级返回，回执标明 `stale`、`degraded` 和错误类型。
字段类型、关键词和条数过滤可从同账户、同范围的新鲜完整目录派生，回执标明
`derived_from_complete`。显式刷新仍请求平台。

在线 lint 和 `AUTO_PREFLIGHT` 模拟预检通过字段目录核对账户数据范围。FASTEXPR 检查字段类型与算子，
Python 检查源码的字段声明。精确字段核验的成功证据在同账户、同作用域与有效期内跨轮次复用；
单元测试与回放工具可通过 `research_app.guarded_sim` 将预检报告与完整设置及源码严格绑定。
用 `pip install -r requirements.txt` 安装运行依赖。
`polars` 在调用 `fields_to_df()` 及 PnL 增量列式缓存时按需加载，避免拖慢轻量命令。

## 读平台文档和论坛

```bash
python research_cli.py docs get --query "power pool" --text
python research_cli.py docs list --query submission --summary
python research_cli.py docs get consultant-submission-tests --text
python research_cli.py docs articles 41681062887191 --limit 5
python research_cli.py docs article 41681217386903
python research_cli.py forum topics --limit 5
python research_cli.py forum search "Systematic Predictions Challenge" --limit 5
python research_cli.py forum get 41113878259479
python research_cli.py forum comments 41996433774359 --limit 5
python research_cli.py forum get 41113878259479 --offline
python research_cli.py docs get how-translate-fast-expression-alpha-python-alpha --refresh-meta
```

知道主题时用 `docs get --query KEYWORD --text` 直接读。标题或 ID 的完整匹配优先，
匹配到多个页面时从 `error.details.pages` 选 ID。`docs list --summary` 返回扁平的标题、ID 和链接列表。
`--text` 将正文放在 `data.text`，并在 `data.unsupported_blocks` 标明无法转换的内容块类型。
省略 `--text` 时，`docs get` 返回原始 `content` 块。两种视图都保留来源与更新时间。
`docs articles` 按分类列英语 Help Center 文章，`docs article` 读取 `body`。
`forum get` 的 `details` 和 `forum comments` 的 `body` 保留原始 HTML。

论坛搜索和 Help Center 分类用 `--page` 翻页。论坛主题和评论用 `--cursor` 接收
上页的 `pagination.after_cursor`。列表每次返回一页，`--limit` 控制当前页大小。

`docs` 和 `forum` 按账户、读取对象和分页参数缓存。文档列表的 `--query` 在本地过滤，
`docs get` 解析页面链接时也复用文档目录。默认缓存有效期为 24 小时，命中时直接从磁盘读取，
只有缺失、过期或主动刷新才建立平台会话和发请求。
响应的 `data.cache` 给出命中状态、保存时间和缓存年龄。

`--offline` 只读当前账户的有效缓存，缺失或过期返回 `NOT_FOUND`。
`--meta-max-age SECONDS` 控制允许的缓存年龄，`0` 停用内容缓存。
`--refresh-meta` 刷新内容，`--relogin` 同时刷新登录，`--no-cache` 跳过内容缓存并重新登录。
后三项与 `--offline` 互斥。

这些是账户内的只读入口。平台文档的 `/tutorials`、`/tutorial-pages/{slug}` 和
论坛登录的 `/authentication/support` 来自 BRAIN 网页自身的调用。当前未核实到
这三条路由的公开开发者契约，网页改版可能影响它们。

SSO 后的论坛和 Help Center 读取使用公开文档化的 Zendesk API，运行在独立会话里。
需要把本次读取留作证据时，用 `--save` 写到研究目录。
[Zendesk 帖子 API](https://developer.zendesk.com/api-reference/help_center/help-center-api/posts/) ·
[Zendesk 搜索 API](https://developer.zendesk.com/api-reference/help_center/help-center-api/help_center_search/)

## 给 AI 的信息按阶段进入

常驻入口是 `AGENTS.md`；它只保留启动方法、研究原则和执行约束。
`brief` 给出当前状态；本页负责按问题导航；台账和报告保存完整证据。
全量 `schema` 留给接口集成，不作为每次启动的必读项。

`auth check` 先实时读取当前账户的 `OPTIONS /simulations`，再按每个公布的股票地区选取
合法股票池和 delay 查询目录，不再给所有地区套美股默认股票池。`data_scope_evidence`
保留实际查询范围、目录时效及 available / empty / unknown；它只证明抽查的组合。
错误、旧目录回退和未查询组合不能作为“该地区无数据”的证据。
`auth check` 和 `api probe` 从读取会话开始使用同一个 25 秒探测预算。单次探测的 HTTP
超时至多 5 秒。预算用完后保留已取得的证据，其余项目标记为未完成。

BRAIN 会话缓存跟随当前配置的账户。只有用户名一致且仍有效的会话才会复用。
旧缓存缺少用户名绑定时会跳过，下次正常登录后自动写入绑定当前账户的会话。

账户设置证据由核心模块 `simulation_capabilities.py` 统一管理，保留原生 schema、账户指纹、
来源、时效和 capability ID；每次在线模拟/核验刷新一次，批次内复用。`schema` 的
`settings_hints` 只是常见值，地区、delay、字段类型等不再受旧列表限制。字段目录保留完整性，
完整的空目录可以替换旧字段；缺失、过期和未公布的能力仍是 unknown。

平台增加设置时可以直接写入文件 `settings`，或重复使用 `--setting NAME=VALUE`。
值支持 JSON 或普通文本，例如 `--setting visualization=true`；对象、布尔值和扩展键的
显式 null 都保留。通用参数与明确的命名参数冲突时拒绝。离线预览只检查结构；
当前平台证据明确不支持的设置不能用 `--allow-lint-errors` 绕过。


| 阶段 | 现在需要的信息 | 留下什么 |
| --- | --- | --- |
| 恢复 | 当前问题、`brief` 的来源路径和记录是否存在、相关未决事项 | 这一轮要消除的一个不确定性 |
| 发散 | 与问题有关的成功、受挫和未知；必要时查机制文献 | 少量不同经济解释及各自可观察的预测 |
| 收敛 | 各解释的支持证据、反例、数据可得性和最便宜的区分办法 | 要检验的假设、对照、停止或改向条件 |
| 执行 | 所选命令的 `help` / `schema`、字段与设置、dry-run 请求 | spec、结果和台账记录 |
| 复盘 | 实际结果与原预测的差异；未解决的替代解释 | 更新对应问题及证据链接，保留下一步 |

这张表是信息路由，不是每轮必须填写的表单。定位明确的修复直接进入对应阶段。
研究范围开放时，可以先保留两到四个机制不同的解释，再查实现所需字段。
同一表达式换窗口或权重属于局部变体，不能单凭数量算作发散。
比较方向时同时考虑能学到什么、可行性和已有证据，不仅看历史最高分。
没有记录的方向只能叫“本地证据未知”；“已测过的形状”也不等于经济假设被否定。

### 摘要怎样保持小而可追溯

`brief` 的 `research_dir` 是当前研究目录，`ledger.path` 和 `threads.path`
指向来源，`exists` 区分文件缺失与文件存在但没有记录。换机器后先核对这些字段，
避免把一个新目录当成全部研究历史。

`recent.best` 保留分数线索，带 `family` / `mechanism`；指标限训练期，缺乏 train 的
记录列入 `missing_train_metrics`，不用全窗口数字补齐。`book.sharpe_median` 同样按训练期。
`recent.setbacks` 补充近期 `rejected`、`falsified`、`no_go` 的原始判断与 note，也包含模拟之后的
人工重标。按记录时间倒序，对相同 family、mechanism、verdict 只展示最新代表；
缺少机制标签时按记录 key 区分。这个去重只是减少重复阅读，不证明机制独立。
`setbacks.count` 是窗口内相关记录数，展示项只是样本，不能用它代替失败率分析。

`--top` 至少为 1，分别限制高分项、受挫项、报告、各类问题和新增记忆列表的数量。
`book.self_duplicates.window` 为 `train`；测试期共同波动不会改变启动诊断。
`brief` 从台账的 SQLite 投影读取计数、近期训练排名和 Labs 线索。投影从 JSONL
追加记录增量更新，首次构建或台账替换时会重建。书的 PnL 摘要按来源文件的修改时间、
大小以及训练截止日期失效。
`threads.counts` 给出完整问题数，问题按文件顺序展示，优先级通过移动原文件的行维护。
问题和证据 note 等长文本只预览至 240 字符，以 `…` 标记裁剪；需要使用结论时，
从路径和记录 key 回读完整条件。摘要只呈现已记录事实和判断，不生成机会或自动关闭方向。

`funnel` 按台账键取最新结构化检查，以 `checks_observed_at` 的 UTC 时刻落窗。
重复的元数据更新沿用原检查时间，无时区的旧时间按 UTC。空检查、单独的
`failing_checks` 摘要和已过时的上一次快照不进入分母。`FAIL` 按臂和检查计，
`ERROR` 单列；同一臂可能触发多个检查。样本的 `evidence` 带 JSONL 路径和键，
索引可用时另带字节偏移及长度，可以直接读回当时的行。`alpha get` 可以查看当前平台状态。

`coverage` 按 region 和已缓存的 dataset ID 计覆盖，每个台账键在同一个数据集中只计一次。
字段按 FASTEXPR 解析，数据集优先采用匹配 region、universe、delay 的缓存。
全局唯一归属可以作为补充，无法归属的字段前缀明确标为 `field_prefix`。
跨数据集的臂可进入多个格子。`thin` 给出成熟族的台账薄格，`target_catalog` 为
`unverified` 时，目标区域的可用性仍待核实。通过 `sample_field` 和 `sample_scope`
找到一个实际样本，用 `catalog field FIELD_ID` 核实归属。两段复用现有索引和本地目录缓存，
默认不会为摘要发起平台请求。

`claims` 从研究目录的 `claims.jsonl` 读最近追加的人工判断。每个结果含原文行号和可操作的
`evidence_links`。旧写法 `"alpha ABC12345"` 和 `"reports/example.md"` 保持兼容，新记录可用结构化指针。

```json
{"claim":"两个候选的日 PnL 高度相关","verdict":"verified","evidence":[{"kind":"pnl_pair","ref":["ABC12345","DEF67890"]},{"kind":"report","ref":"reports/example.md"}]}
```

支持 `alpha`、`pnl_pair`、`report`。`alpha` 的 `ref` 是单个 ID；`pnl_pair` 用两条 ID
定位可复算的日 PnL；`report` 用研究目录内 `reports/` 的相对路径。缺失文件和未知格式显式标出。
用 `python research_cli.py brief --alpha VkMQv7mV` 查引用特定 alpha 的结论，即使它已掉出最近列表。

### 哪些研究设置已有证据

```bash
python research_cli.py ledger probe --scope HKG/TOP800/d1
python research_cli.py ledger probe --field close
python research_cli.py ledger probe --dataset fundamental6 --untried --scope HKG/TOP800/d1
```

`--scope` 汇总已记录尝试、判定分布、最高训练 Sharpe 和最近记录时间。
`--field` 同时按 region、universe、delay、decay、neutralization、dataset 和 field
展开。一次尝试取每个台账键的最新已观测结果，排队或指标未落定的行不计入。
同一个表达式更换 universe、delay、decay 或 neutralization 时分开计语义身份。

命令用 FASTEXPR AST 识别字段，再从本地 catalog 缓存推导数据集。字段解析失败或
归属不明确的部分列入 `coverage` 的未知计数。`--untried` 只对缓存中有记录的字段
判断本地台账是否见过。省略 `--scope` 使用缓存中的跨区域字段并集。
字段已有尝试但数据集归属冲突时，列入 `unresolved_fields`。
该命令不访问 BRAIN，也不读取 OOS 查看日志。

`book.evidence` 给出本地 ACTIVE/SUBMITTED 成员摘要、平台快照时间与作用域，以及 PnL
完整/未知/缺失计数。成员数相同不代表成员相同；digest 用于识别换人。平台快照只证明其
`as_of` 时刻的所选范围，本地台账和旧 PnL 文件不能被提升为实时完整的组合证据。

### 批前族 × 骨架先验与 PnL 去重

```bash
python prior_gate.py migrate
python prior_gate.py check arms.json
python prior_gate.py report
```

`migrate` 从 `alpha-registry.jsonl` 和已提交的本地 Parquet PnL 生成研究目录下的 `derived/`。
正常运行只索引上次水位之后追加的完整行。台账被替换或截断时，用 `migrate --rebuild` 重建。
`report` 输出漏斗、族 × 骨架统计和受影响批次。`would-skip-batches.json` 另存全部批次的
臂数和预计跳过数。实测口径、覆盖和误杀率见 `migration-report.md`。默认目录和研究 CLI 一致，
可用 `--research-dir` 覆盖。派生文件缺失时会显示解析后的绝对路径。

`check` 接收 `[{"label": "…", "expr": "…", "settings": {…}}]`。每条臂向涉及的每个族 × 骨架
各登记一次。任一组已有至少 10 臂且尚无 promising 时，返回 `skip / prior_zero_promising`，
命中记录在 `prior.matches`。Promising 指有检查项、零 FAIL、Sharpe ≥1.58。
有相同表达式及有效设置对应的缓存时，在研究窗口 2014–2023 年与时间序簇头、批内已保留项比较。
覆盖至少 90% 且 `|r| ≥ 0.7` 时返回 `skip / pnl_duplicate`，`dedup.nearest` 包含对手和共同观测数。
`allow / no_prior_hit` 可同时出现 `dedup.state: pnl_missing`，表示相关性证据不足。
先验拦截后，`dedup.state` 为 `not_evaluated`。`check` 只输出决定，不修改批次文件。

新批提交回测前，用 `tools/gate_arms.py` 生成可运行的臂文件。

```bash
python tools/gate_arms.py arms.json
python tools/gate_arms.py arms.json --out-dir evidence/gate --fail-on-skip
python tools/gate_arms.py arms.json --override "新数据修订覆盖了此前缺失的观测"
python tools/gate_arms.py saved-probe-batch.json --dispatch-spec gate/arms.propose.json
```

输入位于研究目录内时，默认在输入文件旁的 `gate/` 生成 `arms.allowed.json`、`arms.skipped.json`
和 `gate-report.md`。外部输入的默认产物放在研究目录的 `derived/gate/<批名>/`。
`--out-dir` 和 `--dispatch-spec` 只能指向研究目录内，相对路径从研究目录解析。
支持裸臂数组、带 `arms` 的 spec 和已保存的 `probe-batch`，臂可用 `expression` 或 `expr`。
两份分流文件沿用输入形态。对象只替换 `arms` 和裁剪已有的 `arm_order`，其余字段保留原始字节。
判断时逐臂设置覆盖顶层设置，分流文件保留原始设置写法。

原输入是 spec 时，新提案可以用本轮的 `arms.allowed.json`。归档批次的分流文件仍保存历史记录和
指纹。要从归档批次发起新提案，用 `--dispatch-spec` 额外生成供 `propose` 读取的 spec。
原批的实验对照要求仍适用，零放行臂的文件无需派发。

报告保留逐臂判定和证据，每次完成判定时把原因、结果和
覆盖理由追加到研究目录的 `derived/gate-log.jsonl`，日志在文件锁内原子替换。stdout 输出一个 JSON，诊断走 stderr。
`allowed` 和 `skipped` 是覆盖后的实际分流数，`prior_only` 和 `dedup_only` 是原始命中数。
`--fail-on-skip` 在仍有臂被跳过时退出 `8`（`GATE_SKIPPED`），stdout 仍是分流摘要。
参数错误保留 `2`。使用 `--override` 时，须在批次说明写清理由。
`research_cli.py help` 和 `research_cli.py schema` 的 `offline_tools` 列出两个离线入口。

将来可在 `propose` 完成本地规范化与静态验证后、写入 `AUTO_PREFLIGHT` 前调用批前闸。本次保留离线入口，因为 daemon 正在运行 borrow-stress。

批前判定使用现有先验和本地缓存 PnL。`would-skip-batches.json` 按历史记录时间重放先验，
其中的跳过数可能与用当前证据重新检查历史批次的结果不同。

### 发散需要的边界

| 记录 | 能支持的结论 | 下一步可能是什么 |
| --- | --- | --- |
| `rejected` | 这个表达式在这些设置下表现不合格 | 检查实现或替代代理，机制仍可能成立 |
| `falsified` | 有对照的检验否定了具体假设 | 保留决定性对照；仅在适用条件或新证据变化时重开 |
| `no_go` | 数据或执行条件阻止了公平检验 | 寻找可用代理，或等阻碍条件变化 |
| 缺记录 / 缺标签 | 当前本地信息不足 | 查工作目录与台账，不推断“没人试过” |

复盘时分别写清观察、解释和待检验假设。文献是候选机制的来源，不能替代本地检验。
`triage` 默认只用训练期指标和收益；先 `--freeze PATH` 保存选择，再用
`--show-test --selection PATH` 查看测试期。验证保持冻结的候选集合与顺序，日志绑定选择 ID。
`--internal` 依赖测试期校准，必须搭配该验证流程；`--train-end` 不能越过记录中的测试起点。
训练证据缺失时保持 unknown，不用全窗口数字补齐。

平台文档建议先缩小初始搜索空间：结合 Coverage、Date Coverage、字段描述与样本可用性，
从相似字段、算子族、时间尺度和中性化中各选一个有经济依据的代表；得到训练期信号后再
逐项扩展。日期、标识符等技术字段先进入语义核对，不把“数值类型”当成可交易信号。
Alpha Count / User Count 只能描述使用情况，低计数不证明新机制，高计数也不证明没有价值。
BRAIN Labs 的覆盖、典型值、换手和收益相关分析可作补充证据，当前 CLI 不冒充已执行 Labs 分析。

“先做 10–50 次”是探索建议，不是必须花完的预算；应按能否区分解释来安排实验。持续无信号
时先检查模板、数据定义与条件，不自动穷举整个参数笛卡尔积，也不由一次低分否定机制。
文档将 SLOW_AND_FAST 对应到 risk-handled、MaxTrade ON 对应到 investability-constrained；
这提供设置语义，不能单独证明 ON 的结果总与 OFF 的某个返回分块完全一致。合法设置仍查
当前账户的 OPTIONS 元数据，STATISTICAL 等不同风险处理需要单独提出解释与对照。

### BRAIN Labs 诊断工单

当同一字段的训练期高换手、子样本或集中度检查反复异常，或需要核实更新频率、覆盖率、极值与字段交互时，
先通过 `labs suggest` 检查台账信号，再用 `labs open` 委派诊断。比如：

```powershell
python research_cli.py labs open --trigger distribution --region USA --universe TOP3000 --delay 1 --fields close --question "What share of adjacent valid observations changes daily?" --expect "Median daily update rate and coverage" --branch "Update rate below 0.1 -> compare event-time and calendar-time treatments"
python research_cli.py labs show TICKET_ID
python research_cli.py labs resolve TICKET_ID --summary "Daily update rate was 0.04 and coverage was 95%."
```

新提案引用同一 Region、Universe、Delay 下开放工单的字段时，`propose` 将 `LABS_TICKET_OPEN` 警告
保存到 run 并在 `warnings` 中返回，提案继续预检。同一工单和作用域只记一条，合并所有臂的重叠字段。
使用 `act RUN_ID request-labs` 可将处于预检、训练筛选或全量验证审批门禁的运行暂停于 `GATE_LABS`。
关闭对应工单后，运行恢复原门禁。
`labs open --run-id` 只记录工单的关联来源。`labs list`、`brief` 和 `inbox` 提供摘要，
`labs show` 显示完整工单和需要接入 Labs In-Sample 数据加载器的 Python 片段。
通过 `labs resolve` 回传文字摘要和可选的聚合 JSON 指标，保留原始数据在 Labs 内。
`labs cancel` 用于明确撤销诊断工单。

### Pyramid theme multipliers：平台激励维度

Pyramid 按 **region × delay × 平台数据类别** 定位；theme multiplier 在研究决策中作为
平台激励信息，与经济机制、训练期质量和组合贡献分别考虑。它不等同于本地 `family`，
也不作为 Sharpe、Fitness、PnL 或表达式权重的乘数。

AST 用于识别表达式及所用字段；字段所属的数据集、平台类别仍需从目录元数据核对，不能
由算子、字段名前缀或机制标签猜测。未知类别不自动归入 Other。使用多类别字段时保留候选
归属，最终适用资格、跨类别倍率合成和其他主题的叠加方式以平台规则为准，不自行取最大值、
平均值或乘积。

选题时，在经济解释、数据可用性与执行条件明确的候选之间，将倍率作为分配探索预算的
参考；保留跨主题探索，低倍率不是否决机制的理由。改变 region 或 delay 会改变实验条件，
不能仅为更高倍率把它当成原实验的等价替换。候选保留和验证仍遵循训练期证据、成本与相关性规则。

倍率应带来源、观察时间和适用账户/活动范围，视为该时点的信息；具体数值不固化为程序
常量，截图不能冒充持续有效的平台快照。表格留白只表示未提供数值，不默认填 0 或 1，
也不据此判断数据访问权限。缺少规则时，计分基数和最终奖励金额保持未知。

读取入口已经接入现有 CLI：

```bash
python research_cli.py catalog datasets --region USA --theme true --summary
python research_cli.py catalog fields --dataset fundamental6 --summary --expressions
python research_cli.py alpha get ALPHA_ID
python research_cli.py alpha check ALPHA_ID
```

目录的 `--summary` 最多展示 20 行，成员列表最多展示 5 项，并报告省略数量；不加此选项
保留原生目录记录。`--theme true|false` 仅用于数据集目录，省略时不发送该筛选项，三种查询
分别缓存。结合响应中的请求范围和缓存信息判断来源与新鲜度，需要重新获取时使用
`--refresh-meta` 并检查缓存/错误报告。

Alpha 和 probe 的 `incentives` 摘要保留 `MATCHES_PYRAMID`、`MATCHES_THEMES` 的原生状态及
有限的成员预览，完整 checks 保留平台扩展字段。`alpha get` 的依据为 Alpha 快照，
`alpha check` 的依据为实时检查端点。`effective` 与 `multiplier` 分别保留，不互相推算；
缺失倍率保持未知，主题命中不能覆盖质量检查失败。该能力提供平台报告的信息，不实现奖励计分公式。

### 主题观测怎么读：`themes list`

`MATCHES_THEMES` 的每次观测都带来源、时间与 scope，落在 `workspace.db` 的 `rules_snapshots` 表（兼容自动导入旧版 `rules-snapshot.jsonl`）。
`themes list` 只读这份历史，把同一个 theme id 折叠成一条：名称、最近倍率、观测过的
region、首末观测时间与观测次数。

```bash
python research_cli.py auth themes list --limit 20
```

它回答的是「这个主题在哪些区被观测到、证据有多新」，不判断资格、也不参与打分。
主题会轮换，读的时候先看 `last_observed_at`；倍率只用于分配探索预算，低倍率不是
否决机制的理由。多主题账户会一次返回多条 `MATCHES_THEMES`，`auth themes list` 按 id 折叠，
不会把不同主题混成一条。

### 核对季度提交日和 Osmosis 范围

```bash
python research_cli.py book list --income
```

盘点可见和隐藏的 ACTIVE Alpha，按美国东部自然季度去重计算提交日，并按 region × delay 统计范围内的数量与缺口。日期或范围缺失单独计数。结果反映读取时的活跃记录，季末资格、范围权限、计费状态和点数分配仍以平台页面为准。
[季度资格](https://support.worldquantbrain.com/hc/en-us/articles/4702810979351) · [Osmosis 规则](https://platform.worldquantbrain.com/learn/documentation/consultant-information/osmosis-allocation-guide-consultants)

### 平台组合前后表现：显式验证视图

```bash
python research_cli.py alpha get ALPHA_ID --performance
python research_cli.py alpha get ALPHA_ID --performance full --team TEAM_ID
python research_cli.py alpha get ALPHA_ID --performance --competition COMPETITION_ID --max-wait 0
```

默认读取个人范围。团队和比赛范围互斥，且需要 `--performance`。摘要保留平台原生
before/after 统计和 score，对两侧均为有限数值的统计量计算差值。缺失值保持未知。
需要 `pnl`、`yearlyStats` 等完整原生响应时，使用 `--performance full`。

### 读取 Alpha 的诊断记录集

```bash
python research_cli.py alpha get ALPHA_ID --recordsets
python research_cli.py alpha get ALPHA_ID --recordsets yearly-stats coverage turnover
python research_cli.py alpha get ALPHA_ID --recordsets pnl-by-sector --max-wait 0
```

`--recordsets` 单独使用时列出平台公布的记录集。传入名称时，还会读取相应的原生
`schema` 和 `records`。目录缺失时仍可按名称显式读取，例如某些 Alpha 的年度统计。
每条结果携带来源、读取时间和可用状态，保留单次响应。无法根据声明行数或分页标记判断
完整性时，`complete` 为 `null`。

日覆盖、换手和分组图表取决于该 Alpha 是否有可读取的 Visualization 数据。平台文档说明
图表数据在模拟后保留一周。Alpha 覆盖衡量按日变化的股票数，字段缺失原因仍需另行核查。

`--performance` 和 `--recordsets` 都是只读诊断，训练边界未经核验，回执标明
`train_only_verified: false`。前后表现已就绪或记录集返回非空序列时，写入验证视图日志。
每类视图单独使用一份 `--max-wait` 预算，默认 180 秒，包含 `Retry-After` 等待。取
`--max-wait 0` 时每个端点只请求一次。用 `--save` 将回执保存到研究目录供后续复用。
[官方 API](https://platform.worldquantbrain.com/learn/documentation/brain-api/brain-api) ·
[Visualization 说明](https://platform.worldquantbrain.com/learn/documentation/consultant-information/visualization-tool)

### 候选冻结、准入预检、描述写入与候选架规划

在 v4 工作流中，候选验证、官方描述校验、候选架（`workspace.db` `shelf_entries` / `description_seeds`）入架及独立子集规划由状态机 Gate 2–4 与统一的 `alpha preflight`（支持 `--offline`、`--audit-only` 及在线描述自动合成）和 `shelf` 协同完成：

```bash
# 1) 状态机 Gate 2 -> Gate 4：冻结 runs/<run_id>-selection.json -> FULL + 5/10/20bp 成本审计 -> 官方描述 -> 入架
python3 research_cli.py act RUN_ID approve-full --arms arm_1
python3 research_cli.py act RUN_ID describe \
    --name "Signal Name" --category ANALYST --tags 1pyr analyst \
    --description "$DESCRIPTION"
python3 research_cli.py act RUN_ID hold

# 2) 零 HTTP 离线初筛（基于本地台账 + Parquet PnL + dV_book + PP 预算）
python3 research_cli.py alpha preflight ALPHA_ID --offline

# 3) 提交前并发硬门禁 + 可选基于已核实目录元数据自动生成并写入官方描述（退出码 0=GO, 1=NO-GO, 2=BLOCKED）
python3 research_cli.py alpha preflight ALPHA_ID --idea "可证伪的经济假设" --apply-description
python3 research_cli.py alpha preflight ALPHA_ID --require-1pyr --require-description

# 4) 候选架查看、远端状态同步与次模动态独立子集规划
python3 research_cli.py shelf list
python3 research_cli.py shelf sync
python3 research_cli.py shelf plan --max-correlation 0.70 --daily-quota 4
```

所有提交描述去掉首尾空白后至少 100 个字符，且必须逐字使用官方 Power Pool 三段式模板（旧的全大写 `IDEA:` / `RATIONALE:` 会被拒绝）：

```text
Idea:
- 可证伪的经济假设。

Rationale for data used:
- 每个数据字段是什么，以及为什么能检验该假设。

Rationale for operators used:
- 每个算子如何改变信号。
```

对 FASTEXPR 候选，`alpha get` 与 `alpha preflight` 附带 `power_pool_budget`（算子计费/豁免、数据字段与单数据集状态，以及与平台 checks 合并后的门控摘要）、`statistical_rigor`（多重检验校正后的 `PSR` / `DSR`、自相关有效样本量 `T_eff`、Top-5 单日收益集中度与 Leave-One-Year-Out `LOYO` 留存率）与 `description_review`（官方模板结构、必需章节与 `workspace.db` `description_seeds` 中已有种子的近似重复度检查），并在实时检查完成后将最新平台阈值、配额和 Theme 倍率去重记录到 `workspace.db`（`rules_snapshots` 表）。

`shelf list` 与 `shelf plan --max-correlation 0.70 [--daily-quota K]` 在零网络条件下使用已验证的训练窗口自动重测候选对**当前最新活跃账本（Active Book）**的相关系数：入架后因新提交导致相关性 $\ge$ 阈值的失效候选会被标记 `stale_collision: true` 并在规划前自动剔除（计入 `evicted_stale_collisions`）。每对候选使用双方测试起点中较早日期之前的共同交易日（至少需要 120 天，按未四舍五入的绝对相关系数判断，达到上限即互斥）；缺少训练边界、重叠不足或收益恒定的候选对列入 `unknown_pairs`，不能同时入选。在此基础上，规划器按**次模动态边际收益（`sequence_submodular`）**排序（每步同步更新虚拟账本组合波动率标准化 Sharpe 增量与 `GAP_2/3 -> LIT` 金字塔一次性点亮收益递减），并在传入 `--daily-quota` 时截取当日最优提交队列（其余列入 `quota_deferred`）。详见[批量回测与台账复盘](ledger-workflow.md)与[平台提交规则](https://platform.worldquantbrain.com/learn/documentation/consultant-information/getting-started-finding-consultant-alphas-read-first)。

### 用现有问题文件交接

`<research>/open-threads.md` 是跨会话的当前问题清单，不另建一份状态摘要。
保留现有 `- [open]` / `- [closed]` 格式。下面只是写法示例，不是研究结论：

```markdown
- [open] **修订效应还是价格动量？** — 证据：批次文件 / alpha key；下一步：保持设置，加入区分两者的对照
- [closed] **某代理能否检验该机制？** — 结论及适用范围；证据：报告路径；重开条件：覆盖率或代理变化。
```

只更新本轮受证据影响的问题。完整推导、负例和参数放在所链接的记录里；
交接保留决策理由、未解决分歧和下一步，不复制工具输出或整段对话。
公开论文与外部检索直接使用智能体原生搜索能力；WorldQuant 私有文档和论坛继续通过 `docs` / `forum` 命令访问。
路径与账户限制从当前 CLI 和平台实时读取，不写死旧机器路径、日期报告或费用假设。


## 我要回答……

### 台账里有什么、对不对

| 问题 | 命令 |
| --- | --- |
| 台账的 status 和平台对不对得上 | `python3 research_cli.py ledger sync --apply` |
| 按轴分组看一眼：`n` / 中位数 / 地板税占比 | `python3 research_cli.py ledger ask --by neutralization --stat n,median:sharpe,floor_share` |
| 某个旋钮在面板内的斜率（不是语料趋势） | `python3 research_cli.py ledger ask --by decay --panel turnover,fitness` |
| 同一构造换设置之后还相关多少 | `python3 research_cli.py ledger ask --matrix corr --matrix-within expr` |
| 哪些行「零 FAIL」但检查其实没算 | `python3 research_cli.py ledger ask --where check=SELF_CORRELATION:PENDING --list` |
| 书的独立有效押注数与 PC1 集中度 | `python3 research_cli.py book independence` 或 `python3 research_cli.py gm svd` |

`ledger ask --where has=pnl`、`ledger ask --matrix corr` 和 `ledger ask --factor-ids` 优先读取已登记并通过校验的 Parquet 收益，只有未登记的 ID 才读取旧 JSON。组内有未测量的候选对时，`effective_bets` 和 `pc1_share` 返回 `null`，`median_abs_r` 仍汇总已测量的候选对。`book independence` 报告的 `calm_days` 统计平稳期天数，平稳期测得的相关对数见 `calm.pairs`。

### 字段挖掘：先看缺什么定义

`catalog find` 的每条命中分别保留平台目录的 `coverage` 和 `dateCoverage`，后者在
输出中为 `date_coverage`，缺失时为 `null`。若要枚举整个 `(region, universe, instrumentType, delay)`
作用域内的全部数据集与字段并保留缺失/缓存状态，可直接用无过滤条件的全量盘点：

```bash
python3 research_cli.py catalog inventory --region KOR --universe TOP600 --stream --save kor-fields.json
```

先对照截面覆盖和日期覆盖，再决定是否需要查具体日期的数据。排序和 `--min-coverage` 仍使用 `coverage`。

可以省略关键词，按报告的字段使用量、覆盖或类型筛选多个数据集。

```bash
python3 research_cli.py catalog find --region EUR --universe TOP2500 --delay 1 \
  --dataset analyst69,analyst15,model109 --type MATRIX --max-alpha-count 0 \
  --min-coverage 0.8 --sort pyramid-multiplier --limit 20 --stream
```

`catalog fields --opportunity` 在单个数据集内按确定性的机会分排序：
`coverage × pyramid.multiplier / log(2 + alphaCount)`。没有 `alphaCount` 视为未被挖掘（0），
缺失或非有限倍率按 1 处理，`coverage` 缺失或不合法（≤0 或 >1）的字段不参与打分。
高分只说明覆盖高、主题加成存在、先验挖掘少；货币代码、编号等分类字段也会排到前面，
模拟前仍要读字段定义。示例：

```bash
python3 research_cli.py catalog fields --dataset analyst45 --region USA --universe TOP3000 \
  --opportunity --limit 10
```

`--max-alpha-count 0` 只接收平台目录明确报告 `alphaCount=0` 的字段。符合其他筛选条件但计数未知的字段计入
`alpha_count_unknown`。`--sort pyramid-multiplier` 对全部匹配排序，缺失倍率排在最后，`--limit` 只限制输出。
字段目录完整分页后按账户、数据集和范围缓存，换本地筛选条件时可重用。`--type MATRIX` 优先复用匹配缓存，
冷读时直接向平台请求 MATRIX 分页。使用目录倍率来找线索时，仍需核对字段定义。
字段快照以 Parquet 保存到 `<research_dir>/cache/metadata/datafields/`，包含原始字段记录和有效期。
旧 JSON 快照仍可读取。`daemon migrate --dry-run` 预览可迁移数量，正式迁移验证 Parquet 后归档原 JSON。

`--stream` 将扫描进度写到 stderr。`discovery.complete` 表示请求范围的目录是否完整读取或命中新鲜缓存。
每个数据集报告扫描行数、匹配数和错误。`matches: null` 表示未取得可筛选的记录，`matches: 0` 表示在读到的记录中没有匹配。
遇到最终 `RATE_LIMITED` 时保留已有结果，后续数据集标为 `not_scanned`。

```bash
python3 research_cli.py catalog mine --dataset fundamental2 --limit 5
python3 research_cli.py catalog mine --unused-only --limit 20
python3 research_cli.py catalog mine --dataset news18 --expr 'vec_sum(reviewed_event_field)' --emit draft.json
```

`catalog mine` 从本地缓存读取字段，并用 AST 识别台账里的字段引用。
默认模式使用当前默认模拟范围并按可验证性分类，传入 `--unused-only` 时跨所有已缓存范围扫描未使用字段（每个字段 ID 只计一次，优先选择匹配当前账户且更新的快照）。
两者都会展示缓存新鲜度与范围状态，并跳过其他账户的快照；未绑定账户的旧目录只作为账户归属未知的研究线索。

每个数据集的 `top` 是数值 MATRIX 待审线索；`needs_definition` 单列分类编码、日期、缺说明、VECTOR/EVENT 聚合，以及与已用字段同描述的项目。`related_history` 给出对应台账记录；同描述只提示需要复核，不证明 alias 等价。`unused` 只指最新台账可解析表达式没引用过该 id，不含旧报告/未入账实验，更不是新机制数量。字段提取走 AST，不把注释、字符串、局部变量当数据。

换手中位数只用指定 `--registry` 的训练指标，同时给出样本数与缺失训练数量；不拿全窗口补齐，也不把混合表达式的中位数解释成字段更新频率或下一条信号的换手。

自动 `--emit` 不替 VECTOR 选择 `vec_avg`，只生成数值待审项目；经济聚合明确后用 `--expr`。输出仅为探索草稿，原子保存且不覆盖已有 spec；正式实验仍须经济含义/时间/PIT 审计和预注册，再 dry-run、在线 check。不要把草稿的裸 rank 当已确定的经济方向。

`MATRIX` 也可能承载城市、公司注册国家、邮编或技术编号。它们进入分类定义待审列表，不自动生成代码数值的方向性 rank；州税金额和城市数量等数值指标仍正常筛选。定义、编码与时间口径审清后，可用 `--expr` 显式构造分类分组，默认筛选不会替研究者选择这种用法。

### 滚动极值：先查原生算子，再组合

目录没有 `ts_max` 时，若当前账户的 `max` 明确支持多个输入，可把窗口内的延迟值传给它。
下面计算含当日在内、连续 21 个观察值的最大收益；先用默认 `filter=false` 的 `add` 检查完整窗口，
缺一个观察值就保留 NaN，不把剩余值的最大值当成完整窗口结果。

```text
r1 = ts_delay(returns, 1); r2 = ts_delay(returns, 2);
r3 = ts_delay(returns, 3); r4 = ts_delay(returns, 4);
r5 = ts_delay(returns, 5); r6 = ts_delay(returns, 6);
r7 = ts_delay(returns, 7); r8 = ts_delay(returns, 8);
r9 = ts_delay(returns, 9); r10 = ts_delay(returns, 10);
r11 = ts_delay(returns, 11); r12 = ts_delay(returns, 12);
r13 = ts_delay(returns, 13); r14 = ts_delay(returns, 14);
r15 = ts_delay(returns, 15); r16 = ts_delay(returns, 16);
r17 = ts_delay(returns, 17); r18 = ts_delay(returns, 18);
r19 = ts_delay(returns, 19); r20 = ts_delay(returns, 20);
s = add(returns, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10,
        r11, r12, r13, r14, r15, r16, r17, r18, r19, r20);
m = max(returns, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10,
        r11, r12, r13, r14, r15, r16, r17, r18, r19, r20);
if_else(is_nan(s), s, m)
```

长窗口可以分块：将上述 21 日极值按 0、21、42、……、231 日延迟，再取 `max`，
恰好覆盖 0 至 251 日；完整窗口的 NaN 检查也须覆盖相同分块。用 `min` 可构造对应最小值，
仍须核验当前算子签名。观察值窗口不等于自然月或自然年。

多项求和可优先用原生 `add(a,b,c,...)`，避免长串二元 `+` 消耗预检的运算数量预算；
不要打开 `filter=true` 改写缺失语义。各臂只保留最终结果实际读取的变量，随后仍走 lint 和 dry-run。
这一配方只补表达能力，不证明任何极值信号有预测能力。

### 构造：族、零件、单元

| 问题 | 命令 |
| --- | --- |
| 这些 alpha 是不是同一个构造（按结构，不按 PnL） | `python3 research_cli.py ledger mechanisms --status ACTIVE` |
| 书在哪些机制上堆得太多、哪些几乎没用 | 同上，看 `median_marginal` 与 `members` 两列 |
| 我们到底有几个构造、每个还差什么 | `python3 tools/unit_report.py`（`--gaps` / `--cross` / `--derive`） |
| 这个数据族以前试过什么形状、最好多少分 | `python3 tools/unit_report.py --dataset model51`（数据集 id 自动映射到族） |
| 台账的 verdict 和真实的书是否一致 | `python3 research_cli.py brief --drift` |

### 给模型一份可核对的回测分析

从预览、续跑到补日收益和转 FULL 的完整流程见[批量回测与台账复盘](ledger-workflow.md)。

```bash
python3 research_cli.py ledger analyze --group-by scope --limit 8
python3 research_cli.py ledger analyze --region ASI --delay 1 --mode QUICK \
  --group-by batch --cost-bps 10 --max-turnover 0.20 --limit 8 --yearly
```

`ledger analyze` 在本地聚合最新台账记录。先用 `scope` 看样本量和覆盖，再限定地区、
股票池、delay、模拟模式与记录日期。可按机制、数据族、批次或中性化查看结果。
每个列表都有上限。大范围汇总需要扫描选中的索引行。

| 输出 | 用法 |
| --- | --- |
| `counts` 和 `funnel` | 先看分母和数据缺口。每个台账键归入一个结果状态。 |
| `failure_drivers` | 识别常见失败项及单项失败。多项失败的行会计入多个检查项。 |
| `groups` | 用同范围、同批次的样本量和过筛数定位优先复盘的地方。 |
| `representatives` | 每个已声明机制保留训练 Sharpe 排首的候选，带 Alpha ID 和记录日期。没有机制标签的行共用一组。 |
| `single_failure_leads` | 其他已存检查均有结论且仅有一项失败的诊断线索，供查明失败原因。 |
| `yearly_train` | 可选。只对返回的候选读已验证的本地 PnL，按完整训练年度计算 Sharpe。证据不足会标为未知。 |

默认初筛要求有检查记录且无已知硬失败、训练 Sharpe 至少 1.0、两侧有持仓，
按每成交名义金额 10 bps 扣除后训练 margin 为正。待定项目随候选输出。只要同一个 Alpha ID
有诊断标记，其他台账键里的记录也不会进入候选或单项失败线索。可用 `--min-train-sharpe`、
`--max-turnover` 和 `--cost-bps` 调整研究口径。
历史检查来自台账。平台当前相关性、提交资格和样本外指标要通过验证流程核对。
机制标签提供去重线索，经济独立性仍要用持仓和收益检验。

让模型先读这份报告，再沿 Alpha ID 打开少量批次。请模型解释哪项失败影响面最大、
它是否集中于一个范围或机制、哪条假设能用一个同设置对照区分。要继续验证 QUICK 候选时，
用 `campaign prepare-full` 从其原批次生成有来源的 FULL 草稿。

台账 JSONL 保存完整证据。SQLite 索引在首次使用时重放台账，此后按已记录的字节位置
追入新记录，服务预检去重、历史换手估计和分析查询。报告查询读取固定快照，日常回测
继续追加台账。冷建和重建需要短期独占台账，耗时随历史增长，宜在可暂停队列的时段做。
报告只读显式训练指标，成本后的 margin 以 bps 表示。

### 反复查询训练期 PnL

跨批次查看训练期两半 Sharpe 时，可以给 `ledger stability` 加 `--polars`。
`--where` 和 `--status` 可继续用来筛选同一份分析缓存。

```bash
python3 research_cli.py ledger stability --polars --list
python3 research_cli.py ledger stability --polars --where 'family=quality'
```

命令从本地日度 PnL 建立 `cache/pnl-train.parquet`。只缓存各 Alpha 已记录的测试起始日之前的数据。
缺少训练边界时，两半的 Sharpe 保持未知。日期排序和 Sharpe 口径与普通 `ledger stability` 一致。
返回的 `pnl_snapshot.state` 表示复用或重建。命中时直接读取已算好的两半 Sharpe，
筛选和翻转判定仍按本次参数执行。有可复用的快照时，PnL 文件或训练边界更新只重读变更的 Alpha，
再按 `alpha_id` 和日期把新增训练行与保留行流式合并到 Parquet。旧版或损坏的快照会全量重建。
本轮刷新遇到源文件读取错误时，`source_unavailable` 表示已回退到普通读法，后续调用会重试刷新。

### 写表达式、跑模拟

#### Python Alpha

把源码保存为 `reversal.py`。下面的例子读取最近一行收益，返回每只标的一维 `float32` 信号。

```python
from brain.alphas import alpha


@alpha(data=["returns"], store=[])
def reversal(data, store):
    return (-data.returns[-1]).astype("float32")
```

离线检查源码后，通过 `propose` 提交到常驻状态机：

```bash
python3 research_cli.py lint --file reversal.py --setting lookback=0 --offline
python3 research_cli.py propose python-reversal.json
```

将下面的 JSON 存为与源码同目录的 `python-reversal.json`：

```json
{
  "name": "python-reversal",
  "idea": "Short-horizon return reversal",
  "design": "explore",
  "settings": {"language": "PYTHON", "lookback": 0, "testPeriod": "P1Y"},
  "arms": [{"label": "reversal", "source_file": "reversal.py"}]
}
```

Python 臂可使用相对于 spec 的 `source_file`，也可用 `expression` 写入完整源码（stdin spec 使用内联源码）。
静态检查解析顶层 `@alpha(data=[...])` 函数，核对两个位置参数与字面量字段列表；`AUTO_PREFLIGHT` 在线预检核对当前账户 `OPTIONS /simulations` 的 `PYTHON` 权限与同作用域字段目录，并自动省略 FASTEXPR 专属的 `unitHandling` 和 `nanHandling`。

Python 的 `lookback` 是额外历史行数，最多可用 `lookback + 1` 行。源码负责处理 NaN、原生 dtype、热身与返回形状；Python 身份统一换行符并保留缩进与空白，恢复运行沿用 `workspace.db` 中持久化的源码版本。

#### 状态机推进与单进程波次（v4）

| 问题 | 命令 |
| --- | --- |
| 常态结构化实验推进（4-Gate 状态机 + Train/Test 防火墙） | `daemon start → brief / inbox → propose SPEC.json [--gate --top N] → wait → inspect RUN_ID → act RUN_ID ...`；详见 [台账工作流](ledger-workflow.md) |
| 不登录、不花额度，一步完成离线 GM 规则筛查 + `prior_gate` 去重 + 先验排序 | `python3 research_cli.py wave gate SPEC.json --top 24 --emit allowed.json`（或 `gm spec SPEC.json` / `gm prior score-spec SPEC.json`） |
| 高吞吐单进程波次模拟（内置 `--gate --top N` + 8 槽并发 + 原生 Multi + 自动入账） | `python3 research_cli.py wave run SPEC.json --gate --top 24 --ledger wave_ledger.jsonl --workers 8 --chunk-size 10` |
| 回收已有 `workspace.db` 运行中尚未落账的完成 Alpha | `python3 research_cli.py wave harvest --prefix <run_prefix> --min-fitness 2.0` |
| 这个池子够不够厚 | `python3 research_cli.py book health --pool` |
| 这个字段到底什么量纲 | `python3 tools/probe_units.py` |

臂可声明 `role: "candidate"` 或 `role: "diagnostic"`，与实验 `design`（`explore` 或带唯一 `control` 臂的受控 `add`/`drop`/`parallel`/`rescue`）分开。`diagnostic` 保留用于归因，但不能进入候选冻结、候选架或正式提交。

精确身份由设置签名和对应语言的源码标识组成（FASTEXPR 经 AST 规范化，Python 统一换行符并保留缩进）。明确终止的执行失败以 `failure:` 开头的稳定键写入 `alpha-registry.jsonl`（`execution_outcome=failed`、`alpha_id=null`），不会覆盖已有 Alpha 的有效指标，也不会把平台执行错误误判成科学假设被证伪（`falsified`）。

每日配额刷新点固定为 `America/New_York` 当地零点（自动随夏令时切换）；`inbox` 与 `daemon status` 同时展示 UTC、ET 和 CST 时间戳及 `reset_after_seconds`。确认余额为零时暂停新发单至美东零点，已受理任务继续回收；`simulation_slots.py` 与 `workspace.db`（`slot_journals`）持久保存在途占位，只有确认终态或明确拒绝才释放，绝不仅凭等待时长释放未知提交。

### 原生 Multi 回测

常驻 `daemon` 与 `wave run` 均支持原生 Multi Simulation（需账户具备 `MULTI_SIMULATION` 权限）：同一父任务内的 Alpha 类型、标的类型、Region、Delay 和 Language 必须一致，每个父任务打包 `2–10` 条子请求（`wave run --chunk-size N`），顾问账号并发父任务槽位上限通常为 8（`wave run --workers 8`）。每日配额对每条成功子回测单独计 1 次。详见 [顾问 Multi 说明](https://platform.worldquantbrain.com/learn/documentation/consultant-information/multi-alpha-simulation) 与 [BRAIN 父子任务 API](https://platform.worldquantbrain.com/learn/documentation/brain-api/brain-api#simulations)。

### 合并已有结果与读取实时检查

```bash
python3 research_cli.py ledger compare sample-batch-a.json sample-batch-b.json
python3 research_cli.py ledger compare --match "**/sample-batch*.json" --latest --sort none
python3 research_cli.py ledger compare --match "sample-batch-a.json" --match "**/sample-batch-b*.json" --latest 2
python3 research_cli.py ledger compare sample-batch.json --freeze choice.json --cost-bps 5 10 20 --summary
python3 research_cli.py ledger compare --frozen --selection choice.json --summary
python3 research_cli.py ledger compare sample-batch.json --summary --format markdown
python3 research_cli.py alpha check ALPHA_A ALPHA_B --workers 2 --max-wait 300
```

`ledger compare` 可以省略 FILE，改用可重复的 `--match NAME_OR_GLOB`。模式相对研究目录解析：
裸文件名只匹配根目录，`**/sample-batch*.json` 才包含递归子目录。`--latest [N]` 先按
文件 mtime 选取再解析 JSON，不传 N 时取最新一个；不能与 stdin 一起使用。
`selection.selected_paths` 列出文件，`selection.provenance` 保留路径、匹配来源和 mtime。
显式文件与匹配结果按路径去重；匹配或 latest 选择按文件从新到旧排列，只有显式文件时保持参数顺序。

默认按训练期 fitness 排序；`--sort none` 保留输入顺序。`--freeze PATH` 保存不可覆盖的
训练选择：候选身份及顺序、指标、阈值、来源与成本场景，并校验内容 hash。
`--frozen --selection PATH` 才显示全窗口、测试期和检查证据，复用保存的文件与顺序，拒绝
新的排序/筛选/成本假设。多出的候选忽略，缺失的候选明确列出，测试期分数不能改变训练选择。
`--summary` 只缩短展示，不改变冻结内容或总数。原始模拟结果与 probe 回执都可比较。

成本口径为每美元单边成交额：`margin_bps = raw_margin * 10000`，
`net_margin_bps = margin_bps - cost_bps`，默认情景为 5/10/20 bps。报告保留期间与换手单位；
缺失训练指标保持未知，汇总换手不能推导精确逐日费用或净 Sharpe。
`checks_state` 的枚举为 `hidden`（训练视图隐藏）、`available`（冻结视图有保存的检查证据）、
`unavailable`（没有检查证据）。`failed_checks: null` 代表未知；即使保存的失败列表为空，
也不能据此认定所有平台检查已完成或通过。

`alpha check` 接受一个或多个 ID，按首次出现顺序去重，`--workers` 为 1–3（默认 1），
并发完成先后不改变结果顺序。单个和多个 ID 都返回 `count`、`results`、`complete`、`summary`。
每项的 `status` 为 `complete` / `pending` / `error`，`outcome` 为
`passed` / `failed` / `warning` / `pending` / `error`：已判 FAIL 是完整的失败证据，
但该项若仍有未决检查则 `complete` 仍为 false，可能同时是 `pending` 状态和 `failed` 结果。
全部项证据完整时顶层 `complete` 才为 true；缺失检查不能称为通过。
`summary` 统计三种状态及 passed/failed/warning 结果，单项错误保留在该项而不抹掉其他结果。
`--max-wait` 是每个 alpha 异步检查的等待预算，默认 180 秒，不是整批共享预算。
`--max-wait 0` 对每个 Alpha 的检查端点只发一次请求，使用常规连接和读取超时。
如果检查端点返回 HTTP 400，命令会读取该 ID 的仿真设置。已确认的 QUICK 结果返回
`quick_not_checkable`，用 FULL 回测生成的新 Alpha ID 做实时检查。

#### 请求超时或没有结果文件时

`--save` 在命令完成后原子写入最终 JSON，不是实时检查点。默认串行检查两个 Alpha，
仅异步等待预算就可能达到 2 × 180 秒，另有认证、登录锁及网络等待；外层 `timeout 240`
直接终止进程时，可能还没有最终文件。退出码 124 只说明外层时间预算耗尽，不能证明平台过载。
认证 POST 使用 60 秒连接和读取超时。通用 BRAIN 请求默认在 60 秒预算内重试，
会根据剩余预算决定是否等待 Retry-After。认证、分页和异步等待仍会增加整条命令的耗时。
生产相关和日 PnL 轮询优先使用 `Retry-After`（秒数或 HTTP 日期），其次使用
`X-RateLimit-Reset` / `RateLimit-Reset` 的相对秒数。相关性未就绪返回
`CORRELATION_PENDING`，平台报告计算错误返回 `CORRELATION_ERROR`。
登录锁等待到期时，如果其他进程尚未保存可复用会话，CLI 返回 `SESSION_BUSY`。
通用请求的 HTTP 401 触发一次会话刷新，HTTP 403 返回 `ACCESS_DENIED`，沿用当前会话缓存。

先用 `cache info` 读取本地会话状态，不打印缓存里的凭据。定位无输出时，Python 使用 `-u`，
阶段信息与堆栈写 stderr；在一次诊断中区分导入、认证、请求及异步等待，不反复执行相同的长调用。
下面是 Linux 示例，先把 `CHECK_DIR` 改为 `brief` 返回的研究目录，每次只查一个 Alpha：

```bash
CHECK_DIR=/data/worldquant-research
check_run="$CHECK_DIR/check-$(date -u +%Y%m%dT%H%M%SZ)"
timeout --signal=INT --kill-after=5s 120s \
  python -u -c 'import faulthandler, runpy; faulthandler.dump_traceback_later(20, repeat=True); runpy.run_path("research_cli.py", run_name="__main__")' \
  alpha check ALPHA_ID --workers 1 --max-wait 30 --save "$check_run.json" \
  2>"$check_run.stderr.log"
```

SIGINT 给 CLI 保存 `INTERRUPTED` 响应的机会，5 秒后仍不退出才强制终止；强制终止仍可能没有
最终 JSON，此时保留 stderr 堆栈。另一个候选单独执行并保存到另一文件，已经获得的证据不会
因后一个调用被终止而丢失。文件存在、顶层 `ok` 为 true 都不能代替每项检查的完成状态。

查看外部 runner 时用 `pgrep -af '[a]tom_runner\.py'` 避免匹配查询它的 shell 自身。
进程存在不证明剩余模拟仍在运行，`done` 行数也不包含失败与未知状态；核对已保存的任务
Location/Alpha ID 后只读恢复，不重跑整份 spec。直接 runner 的日志需要逐项查看终态，
不能只等进程消失。

`GET /alphas/{id}` 的 checks 是快照；生产相关、SELF_CORRELATION 与 OLD_SIMULATION 要保留
实时检查的状态、值与阈值，未取得或 PENDING 都记为未知。`dateCreated` 是创建时间，不能
单独替代最近成功模拟的证据或平台有效期检查。字段听起来冷门、self correlation 较低，
都不能推出 production correlation 更低；这些硬条件未核实前不作提交排序。


### 备份与重放

| 问题 | 命令 |
| --- | --- |
| 存一份、验一份 | `python3 tools/backup_replay.py backup` / `verify` |
| 2026-10-25 那天的台账是什么样 | `python3 tools/backup_replay.py asof --at ...` |
| 平台数字漂了没有 | `python3 tools/backup_replay.py replay --run` |

`state` 和 `full` 使用 SQLite 快照保留 WAL 中已提交的事务，并在 PnL 发布锁内备份清单及其引用的 Parquet 文件。恢复此类归档时，请使用新的研究目录。详见 [备份与重放](backup-replay.md)。

## 每个工具的输出约定

`research_cli.py` 有一条契约：stdout 恰好一个 JSON 文档。工具现在跟它对齐，用同一个开关：

```bash
python3 tools/unit_report.py --json            # 文档去 stdout，人读的报告去 stderr
python3 tools/unit_report.py --json out.json   # 同一个文档写进文件
python3 tools/unit_report.py --json -           # 显式写 stdout
python3 tools/unit_report.py                    # 不传就是人读的报告
```

好处只有一个但够了：`tool --json | jq` 永远成立。以前 12 个工具用三种名字（`--json` / `--out` / `--save`），而且写完文件还要自己去打开——多一步就多一次出错的机会。

两条实现上的坑，都踩过：

* **`--json` 一旦出现，stdout 就只属于文档。** 先打印报告再写文档会让 `json.loads(stdout)` 失败，所以报告整体改道 stderr。这不是"消失"，是搬家。
* **`stream=sys.stdout` 不能当默认参数。** 默认值在函数定义时求值，重定向 `sys.stdout` 对它无效——先是报告照旧出现在 stdout，文档跟在后面，看起来像"契约没生效"。所有 `report(..., stream=None)` 现在在函数体里解析。

写文件失败也不再是 traceback：路径不可写 → 一行 stderr + exit 2（用法错误，因为路径是调用方给的）。共用的实现在 `tools/_output.py`，它没有 `main()`，不是工具。

## 看一条 alpha 在算什么

```bash
python3 research_cli.py alpha explain ALPHA_ID
```

三层，故意分开：

| 层 | 内容 |
| --- | --- |
| **构造** | 每条腿一句话（"ranked (close minus low) over (high minus low) minus 0.5"），带字段、数据族、权重 |
| **证据** | 指标、Fitness 的算术复算（分母用的是真实换手还是 0.125 地板）、跑过的消融、本地对书相关 |
| **风险** | 族是否已关闭，以及一句提醒：**权重是乘数，不是贡献** |

腿是从表达式树读出来的，所以不会和公式漂移。`0.25*(a+b)` 这种会被摊开成两条腿——否则一个六腿复合体会显示成"一条腿"。

Python Alpha 的 `alpha explain` 仍可输出台账指标、Fitness 复算与本地相关性。
自动拆腿的 `construction.available` 为 false。

## 提交与本地回写

```bash
python3 research_cli.py alpha submit ALPHA_ID
python3 research_cli.py alpha submit ALPHA_ID --yes
python3 research_cli.py shelf sync
```

`alpha submit` 接受独立的 Alpha ID。默认运行实时检查，返回 `SELF_CORRELATION`、`PROD_CORRELATION`、
`REGULAR_SUBMISSION`、`DATA_DIVERSITY` 和 `blocking`。`--yes` 需要 `ALLOW_AGENT_SUBMIT=true`，
并要求取得完整的关键检查回执。`MATCHES_THEMES`、`MATCHES_PYRAMID` 和 `OSMOSIS_ALLOCATION`
保留在 `checks` 中。同名记录存于 `observations`，包含各自的主题和乘数。这三类
提示性检查只有显式 `FAIL` 阻断提交，必需检查的 `PENDING` 仍会阻断。
如果使用 `--yes --force` 且生产相关为 `ERROR` 或未决，须加
`--confirm-unverified-prod` 明确确认。提交回执保留 `unverified_checks`，平台确认
`ACTIVE` 后同步到关联 run。
只有重新从平台读到 `ACTIVE` 才确认成功。再次调用已 `ACTIVE` 的
alpha 会返回 `already ACTIVE` 并保留原提交。POST 返回未决时，回执保存在 `submissions/`，后续只读回查。

确认后将指标和检查写入台账，标记 `ACTIVE` / `submitted`，并把平台提交时间与可得的相关度写入候选架。
`metadata-log.jsonl` 记录确认事件。存在关联 run 时，状态更新到 `COMPLETED`。
本地回写、PnL 和组合快照的结果分别列在 `reconciliation`。`repair_actions` 列出需补写的项目。
`shelf sync` 默认仅按平台状态并发更新当前未关闭的候选架条目（支持 `--workers`，默认 4、上限 8；需要重扫已 `consumed`/`dropped` 历史时加 `--all`）。已 `ACTIVE` 的条目投影为 `SUBMITTED`，原始入架事件保留。

`ledger sync` 的有效分页大小不超过 100，支持 `--workers`（默认 8、范围 1–8，并发拉取元数据并在锁外回读、分批落盘），并保存状态/hidden/type 过滤范围、时间、成员 digest
和完整性。反向漂移只在完整列表后逐条回读确认。membership、metadata、PnL 各自报告缺口；
到达页数或记账上限不算完整同步。PnL 只有完整抓取才覆盖缓存，旁车元数据校验 alpha ID 与
数据 hash。更换缓存时保留上个版本的校验信息，写入中断后仍可读取原有已验证的数据。旧格式的
缓存完整性为 unknown。台账仍拒绝用缺指标的行覆盖已有指标。

`ledger sync --max-wait-seconds` 默认 300 秒，登录、列表、指标和 PnL 共用预算。
预算耗尽后，已经取回的行仍会写入，回执保留未补齐的 ID 和已获知的建议重试时间。
`metadata.message` 说明实际刷新数量和上限、预算或读写错误，`metadata.hint` 给出保留原范围的重试命令。
未指定 `--pnl` 时，`pnl.message` 提示相关性与组合分析仍依赖已有缓存，`pnl.hint` 给出含 `--pnl` 的命令。

`alpha check` 会在提交日限额耗尽时显示下一次美东零点及对应 UTC 时间。
QUICK 臂收到 HTTP 400 时，已确认的 QUICK 模式会以 `quick_not_checkable` 返回，并保留平台响应体。
`alpha prod-corr` 等待中的回执包括已等待秒数、服务端建议间隔和 `--max-wait` 上限。
`alpha self-corr --max-wait 30` 可配置等待时长，并报告每次回执。daemon 的 FULL 自相关单轮等待由
`daemon config --self-corr-wait-seconds 10` 配置。超过单轮预算时，run 保留已拿到的 FULL 结果，稍后继续查询。
`inspect RUN_ID` 遇到平台资源超限时会保留原文，并显示出错表达式的字段数、算子数和离线 lint 命令。

`labs suggest` 默认跳过分组、中性化和基础价量字段，并在 `skipped` 列出名称与原因。
要单独诊断这些字段，可运行 `python research_cli.py labs suggest --field close`。

台账逐行读取 JSONL，跳过损坏的行。追加时会补齐上个写入缺失的换行符，保留原始尾部。
模拟批量记账和 `ledger sync` 每个写入批次在锁内读取一次最新状态，复用写入句柄，
成功的行各自落盘。`ledger sync` 每收齐 10 条回读就保存一批，平台回读在锁外完成。
同步回读若与捕获期间新写入的本地状态冲突，保留该行并报告需要重新核对。

### 估计生产池相关性

`alpha crowd-proxy ID --region GLB` 用本地收益和已记录的参照估计生产池的最大有符号相关系数。`alpha prod-corr ID` 的平台回执能同时提供最大值和最小值。若两个信号完全反向，且使用同一日期窗口和同一生产池，目标的最大值等于参照最小值的相反数。缺少最小值时，反向信号的不确定性更大。

- `triangulated_prod` 是估计值。模型排除候选自身以及明确属于其他地区的参照。至少有两条可联合建模的参照时，默认使用三次弧余弦核（`model_kernel` 为 `arc_cosine_cubed`），并沿参照的平均方向估计一个带正则化的线性趋势。只有单条参照或参照间缺少共同观测时，使用可测方向的加权估计，`model_kernel` 为空或省略。
- `exact_lower` 和 `exact_upper` 是假定观测窗口和生产池一致时的几何界。联合模型会结合其他参照的最大值和已知最小值，尝试收紧单条参照给出的界。界覆盖所有匹配的参照，报告只列出最接近的几条。发现相关矩阵或观测约束互相矛盾时，`bounds_consistent` 为 `false`，两个界均为 `null`，`provably_safe` 和 `provably_dead` 都为 `false`。这些字段只能用于本地筛查，实际结果以平台检查为准。
- `pred_low_90`、`pred_high_90` 是标称 90% 的模型区间。有至少 19 条可用参照时采用分组 Jackknife+，2 至 18 条采用高斯近似。缺少足够的联合观测时不报告预测区间。
- `model_loo_rmse` 衡量逐参照留出误差。每次同时留出同一参照的正向和反向观测，并用其余参照重新确定趋势方向。`model_loo_cov90` 是留出残差的高斯覆盖率诊断。候选和参照分布不同时，实际覆盖率可能明显偏低，应另用独立的平台观测评估。

## 工具会读的封闭清单

`<research>/closed-families.json` 保存已关闭方向的 id、类型（`blocked-by-check` / `falsified` / `structurally-impossible`）、理由和证据。

只有带 `match` 的条目能机械匹配；其余技术方向需要结合研究上下文判断，留给人和 agent 读。

读它的地方：

* `unit_report` —— kind 表里标封闭族，另外单独列出封闭族中的高分项，防止把局部得分误当成重新开放方向的证据。
* `alpha preflight [--audit-only | --offline]` —— 检查候选命中封闭族时在诊断输出中显式标注封闭理由。

文件缺失或损坏时工具照常运行，只是什么都不标——研究文件不见了不该让工具停摆。

## 加工具之前，先回答三个问题

写在 `AGENTS.md` 的规则里，这里重复一遍，因为这是唯一能阻止数量涨回去的地方。

1. **最接近的现成工具是哪个？** 说不出名字，说明没找。
2. **为什么它不能被扩一个参数/子命令？** 「单独一个文件更干净」不算理由。
3. **它回答的问题，今天没有任何工具能回答吗？** 如果答案是「能，但要用两个工具」，那是组合的问题，不是缺工具。

三个都过了再写；过不了就把功能塞进最接近的那个。

**更常发生的其实是第四种情况：这个问题只问一次。** 那就别做工具——写个一次性脚本放在研究目录，把结论写进报告和 `mechanism-atlas`。工具是给会跑第二次的东西用的。

## 实验设计：一个批次要么有对照，要么声明自己在扫描

`probe` 的 spec 里每个臂都必须带 `design`，取值只有五个：

| design | 是什么 | 约束 |
| --- | --- | --- |
| `control` | 空白对照：父表达式原样、设置不变 | 每批**恰好一个** |
| `add` | 加法：加一条腿或一个字段 | settings 必须与对照完全相同 |
| `drop` | 减法：拿掉一条腿 | 同上 |
| `parallel` | 相互对照：只动一个旋钮做梯度 | 与对照的 settings 差**恰好一个键** |
| `rescue` | 互补：换一个*不同实现*把效果补回来 | 必须写 `proxy_of` |

不带对照的批次把 `"design": "explore"` 写在 spec 顶层。混合 Python 与 FASTEXPR 的批次
也使用 `explore`。需要归因时，选择同一语言的对照，并在各臂显式记录变化轴。

对照必须与要回答的问题相符。若基准本身不满足设计条件，实验臂变差也无法说明是哪项改动造成；对照、设置和变化轴需要随批次一起保存，才能解释差值。

## 边界

* 仓库（`/data/src/magix/WorldQuantUser`）放**工具**：任何能把函数跑两次的东西。
* 研究目录（`/data/worldquant-research`）放**结果**：台账、缓存、一次性脚本、报告。一次性脚本不进 git。

## 常驻状态机队列（v4）

完整状态转换图、Train/Test 隔离保证、Power Pool 元数据模板与迁移细则见 [状态机实验流程与台账复盘](ledger-workflow.md)。

```bash
python research_cli.py daemon start
python research_cli.py daemon config --quota-floor 20 --concurrency 8 --multi-size 10
python research_cli.py propose SPEC.json --gate --top 12
python research_cli.py wait --max-wait 30
python research_cli.py inbox
python research_cli.py inspect RUN_ID
python research_cli.py act RUN_ID hydrate-pnl --top 3
python research_cli.py act RUN_ID approve-full
python research_cli.py act RUN_ID describe --name "..." --category ANALYST --tags t1 --description "..."
python research_cli.py act RUN_ID hold
python research_cli.py alpha submit ALPHA_ID --yes
python research_cli.py ledger breed RUN_ID --out offspring.spec.json --seed 17 --limit 4
python research_cli.py shelf list
python research_cli.py shelf plan
python research_cli.py daemon migrate --dry-run
```

- **离线预检与指纹去重**：`propose` 在本地解析 FASTEXPR AST 或 Python `@alpha(data=[...])`、验证 `idea` 与设置键，并拦截与活跃运行完全一致的 `request_fingerprint`（传入 `--gate` / `--top N` 时额外执行离线 GM + `prior_gate` + `prior_ranker` 过滤排序）。
- **后台配额与熔断**：`AUTO_PREFLIGHT` 连续 3 次无进展且无 `Retry-After` 时自动切至 `GATE_PREFLIGHT_BLOCKED`；`AUTO_QUICK_SIM` 遵循 `quota_floor`，而 `AUTO_FULL_VALIDATE` 仅在平台配额完全耗尽（`blocked=true`）时暂停，并在校验通过后计算 5 / 10 / 20 bps 成本审计。
- **繁殖 (`ledger breed`)**：从已完成运行 ID 或批次文件中的训练 Fitness 与随机种子各配对生成一个后代规格，保留来源谱系 `breeding_source`，可直接交给 `propose`。
- **孤儿槽位回收**：Daemon 按 `reconcile_interval_seconds` 检查当前认证账户的 SQLite 槽位日志（兼容旧版 JSON）。确认模拟进入终态或普通模拟返回 HTTP 404 后释放对应槽位，并将可取得的 Alpha 结果补录到 `alpha-registry.jsonl`。
- **停止 Daemon**：`daemon stop` 请求后台停止调度。若当前步骤仍在退出，返回 `stopping: true` 和 `stopped: false`，Daemon 保留工作区锁直到步骤结束。

| 路线 | 说明 |
| --- | --- |
| `track: REGULAR`（默认） | QUICK 初筛 -> 逐年训练 PnL 补水 -> 冻结并运行 FULL / 成本审计 -> 入架与可选提交。 |
| `track: POWER_POOL` | 共用状态机流程，并在 `AUTO_FULL_VALIDATE` 额外校核 8 算子 / 3 数据字段预算与 `< 0.5` 相关性门禁。 |
| `settings.language: PYTHON` | 通过 `lookback` 与 `@alpha(data=[...])` 在 `propose` 阶段静态验证后进入统一状态机。 |
| `track: SPC` | `propose` 将本地 SPC 预测对比加入 `AUTO_SPC`，后台完成后进入 `COMPLETED` 或 `FAILED`。 |

### 做 SPC 提示词实验

```bash
python tools/spc_client.py recon
python tools/spc_client.py validate SPEC.json
python tools/spc_client.py experiment SPEC.json --run RUN-A.json --run RUN-B.json
python tools/spc_client.py experiment SPEC.json --run RUN-A.json --reference UNIVERSE.json
```

`recon` 和 `validate` 读取实时 SPC 表单。Spec 包含 `name`、`prompt`、`modelFamily`、
`updateFrequency`、`weight` 和 `sampleOutput`。`sampleOutput` 是装有真实模型输出数组的
JSON 字符串。`RUN.json` 文件直接保存模型返回的数组。固定 prompt、模型和信息时点做重复运行，
可在 spec 里记录 `as_of`，以便后续复核。
`recon` 优先读取表单和提交列表，再用剩余的探测预算检查其他端点。跳过的端点会标出原因。

`experiment` 在本地检查每条记录、ISIN 校验位、MIC 格式、重复标的和预测数值。
回执包含输入文件与 prompt 的 SHA-256，以及每个有效运行相对样例的标的重叠率、多空变化、
置信度、期限和收益预测的平均绝对变化。失败的运行也会出现在回执中。退出码为 `0` 时输入通过
本地检查，`2` 表示有输入错误。回执里的哈希用于核对输入版本，模型与时点来自实验人员的记录。

可选的 `UNIVERSE.json` 是本地对照表。地区和行业使用 SPC 指南的分段名称，缺失分类可填 `null`。

```json
[{"isin":"US0378331005","mic":"XNAS","region":"Americas","sector":"Information Technology"}]
```

覆盖按置信度非零的输出行统计。回执保留命中和缺漏，这份统计用于实验比较，领奖资格由平台核算。
[分段定义](https://support.worldquantbrain.com/hc/en-us/articles/44793597008919-What-is-the-segment-coverage-requirement)

SPC 平台提交通过独立的 `submit SPEC.json --yes` 入口，需要明确授权并开启 `ALLOW_AGENT_SUBMIT=true`。成功会输出平台条目 ID。
本地校验失败、HTTP 拒绝或无法确认条目 ID 时退出非零。POST 结果不明会停止本批次，重试前先用
`recon` 核对提交列表。

### 顾问态一键同步、金字塔真相、数据内禀先验与账本边际价值（$\Delta V_{\text{book}}$）

```bash
python research_cli.py auth sync
python research_cli.py brief --sync
python research_cli.py book pyramids sync
python research_cli.py book pyramids status
python research_cli.py book osmosis --text status
python research_cli.py book osmosis --text plan
python research_cli.py book osmosis apply --yes
python research_cli.py alpha preflight ALPHA_ID --require-1pyr
python research_cli.py runs --archive-stale-days 7 --dry-run
python research_cli.py gm --text prior datasets --region EUR --gaps-only --top 15
python research_cli.py gm --text prior score-spec SPEC.json --top 25
python research_cli.py book impact ALPHA_ID [ALPHA_ID ...]
```

- **顾问态范围与官方金字塔真相**：在已晋升顾问账户（`onboarding.status == CONSULTANT_APPROVED`）下，系统自动通过 `/users/self/consultant` 的 `dateStarted`、5 年挑战赛窗口（`startDate >= 2018-01-01`）及 `REGION_AGNOSTIC` 父容器过滤非顾问期 IQC Alpha，使 Book、本地相关性、SVD 与先验历史仅反映有效顾问账本。`auth sync`（或 `book pyramids sync`）直接读取平台 `GET /users/self/activities/pyramid-alphas` 与 `pyramid-multipliers`，生成 `pyramid-gaps-live.json` 唯一真相源。
- **双轨血缘统一与测试期防火墙**：`wave run`、`ra simulate/resume` 与 `super simulate` 自动将已完成批次桥接回 `workspace.db`（`runs` / `run_alphas`）与 `alpha-registry.jsonl`。当 `testPeriod` 非零时，`wave run` 默认隐藏测试期指标并将本地相关性截断在测试起点前；显式传入 `--show-test` 时会在 `workspace.db` 记录 `view_logs` 审计事件。
- **统一账本边际贡献（`delta_v_book`）**：回测前（`wave gate`、`wave run --gate`、`propose --gate`、`gm prior score-spec`）与回测后（`wave run`、`inspect`、`gm ledger`、`book impact`、`alpha preflight`）共享同一账本边际评分内核，综合官方金字塔缺口（`GAP_2/3 > GAP_1/3 > BLANK > LIT` 及跨库 `effective=0` 惩罚）、Theme 倍率、Margin 盈亏线与 10bp 净 Sharpe、组合波动率归一化边际 $\Delta S_{\text{vol}}$、账户 `meanProdCorrelation` 拉力及 Osmosis `investabilityConstrained` 留存率。
