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

常用工作命令与简写：
- **常驻守护与状态机**：`daemon start|status|config|stop`、`propose SPEC.json`、`inbox [--gate GATE_*]`、`runs [--state ...]`、`inspect RUN_ID [--arm LABEL]`、`act RUN_ID ACTION`、`wait [--run-id ID] [--max-wait 30]`、`cancel RUN_ID`、`breed SOURCE --out SPEC --seed N --limit K`、`migrate-workspace [--dry-run]`、`shelf list|plan`。
- **账户与竞赛**：`auth profile --consultant`（读取 `/users/self` 与顾问/Pyramid 端面）、`auth competitions [--all | --id ID]`、`auth logout --remote`（发送 `DELETE /authentication` 吊销服务端会话）。
- **目录直查**：`catalog fields fundamental6`（位置参数直传数据集）、`catalog dataset DATASET_ID`、`catalog field FIELD_ID`（单次请求返回字段元数据与可直接粘贴的 FASTEXPR 包装）。
- **静态检查与格式化**：`lint`、`fmt`、`ablate`。
- **平台 Alpha 与相关性**：`alpha get ID --correlations`、`alpha near "rank(close)"`、`alpha prod-corr ID --save-archive pc.json`、`alpha pp-corr ID`。
- **Python 调用门面**：脚本或 Notebook 直接使用 `with machine_lib.BrainClient() as brain:`，按需加载缓存会话并在遇到过期 401 时自动重登一次。

常用路径是 `catalog` 找数据、`lint` 检查表达式、`propose` 提交状态机、`wait` / `inbox` / `inspect` / `act` 推进、用 `compare` 和 `ledger analyze` 复盘证据。平台 alpha 读写在 `alpha`；本地台账统一在 `ledger`：`list`、`record`、`label`、`coverage`、`impact`、`lineage`。
`ledger list` 同时支持标签、字段、机制和指标筛选。

所有 CLI 命令共用 `--save PATH`、`--compact`、`--quiet`、`--research-dir PATH`，
参数放在哪一级都有效。`--save` 原子保存与 stdout 完全相同的 JSON envelope，
也保存结构化错误，但会拦截写入 `runs/`、`daemon/`、`workspace.db` 及其日志、PnL 和 catalog 缓存、`alpha-registry.jsonl`、`submit-buffer.jsonl` 与 `seeds.jsonl`。

实现位置按职责固定：参数、帮助和 schema 在 `research_app/parser.py`；
执行边界在 `app.py`，公共 CLI 约定在 `runtime.py`。状态机与常驻守护在
`state_machine.py`、`sm_workers.py`、`daemon.py`、`brief.py`。目录查询、
表达式检查、实验对比、平台 alpha、本地台账分别在 `catalog.py`、`validation.py`、
`exp_compare.py`、`alphas.py`、`ledger.py`。账户与缓存、文献检索在 `account.py`、`literature.py`。
这些是内部模块，入口仍是 `research_cli.py`；改命令时直接修改、测试所属模块。

检查状态由 `check_evidence.py` 统一归一和汇总；台账写入、历史回放共用
`alpha_registry.py` 的证据合并逻辑；账号并发预算由 `machine_lib.concurrency_plan`
统一解释。各命令保留自己的研究或提交门槛，不再各自定义 PASS、WARNING、缺失及待定的含义。

CLI 统一按需加载处理模块。执行具体命令时才导入它的处理模块，`help`、`--help` 和
`schema` 直接从参数定义生成输出。这些命令与离线 lint、Probe 预览可以在未安装
HTTP 客户端 `requests` 的环境下运行。联网命令需要安装运行依赖。

`catalog datasets`、`fields`、`find` 和 `categories` 优先使用匹配当前账户与查询范围的
磁盘缓存，未命中时在同一次命令中复用会话。`--relogin` 和 `--no-cache` 强制刷新会话。
`--refresh-meta` 刷新目录内容，`--meta-max-age` 可缩短允许的缓存年龄，取 `0` 时跳过
目录缓存。刷新失败时，同账户旧快照可以降级返回，回执标明 `stale`、`degraded` 和错误类型。
字段类型、关键词和条数过滤可从同账户、同范围的新鲜完整目录派生，回执标明
`derived_from_complete`。显式刷新仍请求平台。

在线 lint 和模拟预检通过字段目录核对账户数据范围。FASTEXPR 还检查字段类型与算子，
Python 检查源码的字段声明。同次 `probe` 可复用已经在线核验的同账户算子。
精确字段核验的成功证据还可跨 `resume` 复用，但必须匹配账户、作用域和字段 ID，且未超过
元数据缓存的有效期与最大年龄；复用不更新原观察时间。每组仍独立核对设置。
`probe` 将预检报告交给 `tools.guarded_sim`，
仅在完整设置与源码匹配时复用。用 `pip install -r requirements.txt` 安装运行依赖。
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


## 生成 AQP 战略地图

```bash
python3 tools/aqp_strategy_maps.py --cycle 202611 --output-dir /path/to/research/aqp/202611
python3 tools/aqp_strategy_maps.py --cycle 202611 --output-dir /path/to/another-view \
  --roster /path/to/research/aqp/202611/aqp-roster.json
```

第一次读取账户可见的已提交 ACTIVE USA Fast Expression Regular Alpha，保留 D0 和 D1。
两张图共用这份名单，按 Alpha ID 连接本地台账和已有 PnL 缓存。带旧周期标签的条目仍可在地图上
比较。名单快照与图输出到指定的研究目录。使用 `--roster` 时，按快照及本地缓存离线重算。

主题图按台账家族和机制标签分组，并能查看平台原生 Theme 回执。台账分类、表达式结构和
目录字段是不同证据。只有平台明确命中才归入原生 Theme。没有明确归类的条目保留其证据状态。

相关图逐对取各 Alpha 的训练窗内日频 PnL，按共同交易日对齐，计算带符号的 Pearson 相关。
默认至少重叠 200 日。聚类采用完全链接，按两簇之间最弱的一对绝对相关决定能否合并。
筛选阈值默认 0.70，可在图上调整。灰格表示未测量，相关簇及单条高相关边分别计数。
图中结果是训练期收益的关系，平台生产相关、持仓相似度和 AQP 评分需要各自的证据。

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

`MATCHES_THEMES` 的每次观测都带来源、时间与 scope，落在 `rules-snapshot.jsonl`。
`themes list` 只读这份历史，把同一个 theme id 折叠成一条：名称、最近倍率、观测过的
region、首末观测时间与观测次数。

```bash
python research_cli.py themes list --limit 20
```

它回答的是「这个主题在哪些区被观测到、证据有多新」，不判断资格、也不参与打分。
主题会轮换，读的时候先看 `last_observed_at`；倍率只用于分配探索预算，低倍率不是
否决机制的理由。多主题账户会一次返回多条 `MATCHES_THEMES`，`themes list` 按 id 折叠，
不会把不同主题混成一条。

### 核对季度提交日和 Osmosis 范围

```bash
python research_cli.py alpha book --income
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

### 候选冻结、验证、检查与入库一次完成

```bash
# 验证链；入库说明未齐时返回 metadata_required 和补填动作。
python3 research_cli.py promote ALPHA_ID --note "候选验证" --cost-bps 5 10 20
python3 research_cli.py promote ALPHA_ID --retention-floor 0.2 --dry-run
python3 research_cli.py triage --ids ALPHA_ID --against-shelf --max-shelf-correlation 0.7 --min-delta 0 --freeze choice.json
python3 research_cli.py promote ALPHA_ID --selection choice.json --max-self-correlation 0.7
```

最接近的现有入口是 `triage`，但它负责选择与验证，不负责平台检查或写入候选架。
`promote` 只串联现有的四步实现，解决每个候选都要等待并手工衔接的问题：
先 `triage --ids --freeze`，再 `triage --selection --show-test`。测试 Sharpe 与留存通过后
运行 `alpha check`，最后满足条件时调用 `buffer add`。冻结时就保存本次 retention floor 和 cost scenarios，
验证沿用同一标准；入库复用第三步的实时检查结果，避免重复等待检查接口。

真正入库时补充 `--name`、`--category`、`--tags` 和 `--description`。
这是候选的明确研究说明；description 去掉首尾空白后至少 100 个字符，且必须逐字使用官方模板：

```text
Idea:
- 可证伪的经济假设。

Rationale for data used:
- 每个数据字段是什么，以及为什么能检验该假设。

Rationale for operators used:
- 每个算子如何改变信号。
```

标题大小写和冒号必须完全一致；旧的全大写 `IDEA:` / `RATIONALE:` 会被拒绝。
每个标题必须独占一行，并至少跟一个 `- ` 列表项。模板出处是
`getting-started-power-pool-alphas`。Category 按 `help promote` 所列值填写。
完整顺序是：FULL 完成 → `alpha describe ALPHA_ID --description ...` → `buffer add`
（`--name --category --tags --description`）→ `alpha submit` 双次调用。`buffer add`
会回读平台描述并要求与 `--description` 一致，因此不能跳过 `alpha describe`。
入库前 seed 检查一旦出现任何 `FAIL` 就拒绝入库；例如 `LOW_FITNESS 0.63`
必须留在库外，不得继续提交。
完整示例见 [台账工作流](ledger-workflow.md)。`buffer add` 使用同一校验并维护 seed 元数据，
无需另开一个种子维护循环。自定义种子元数据可在提交时通过 `alpha submit --seeds PATH` 校验。研究失败记录仍保存在台账，不受这组入库元数据要求影响。

仅当检查全部 resolved、没有 FAIL/ERROR（WARNING 允许）、`test_sharpe > 0` 且
`retention >= retention_floor` 才入库；floor 默认 0.2，缺失指标不算通过。
不满足条件返回 `ok: true`、`outcome: rejected`、`buffered: false` 和 `reasons`，退出 0。
默认冻结文件为研究目录下 `promote-freeze-<ID>-<UTC timestamp>.json`；
可用 `--freeze PATH` 和 `--buffer PATH` 指定位置，冻结文件保持原有不可变规则。
已有单候选冻结文件时，`promote ALPHA_ID --selection PATH` 检查候选 ID，并沿用里面的
留存门槛和成本情景。此模式和 `--freeze` 互斥。若冻结使用自定义候选架，`promote`
也应传入同一路径。`--max-self-correlation` 另行要求实时平台自相关有数值且严格低于上限。

`triage --against-shelf` 用候选、组合和候选架成员已记录的最早测试起点截断训练窗，
`--train-end` 可以把窗口缩短。`--buffer PATH` 可指定候选架。回执的 `evidence` 保留
时间窗、组合成员摘要、候选与组合的 PnL 覆盖和交集。它还给出全书相关性、最相关的成员和
训练前后半段的边际。候选架相关性另见 `shelf_correlation`，按相关绝对值比较并保留符号。
训练报告里的 `prod_triangulation` 只使用截止日前的候选和参照 PnL。没有足够重叠的参照不计入 `anchors_matched`。

加上 `--max-shelf-correlation` 后才启用训练筛选。所有待冻结候选都须有可核验的 PnL 与
足够的交集，边际须为正且达到 `--min-delta`，也须通过组合与候选架去重。
候选架最高绝对相关达到上限时不通过。缺训练边界、覆盖或交集时为 `unknown`。
未通过时回执仍保留证据，但不会写冻结文件。若书、候选架成员或候选源码与设置在冻结后变化，
按候选架筛选生成的冻结选择会在查看测试期之前被拒绝。

Campaign 用同一份训练筛选生成的冻结选择调用 `promote`，沿用原来的边际、去重与覆盖证据。
单独运行 `promote ALPHA_ID` 仍走原有冻结流程，适合已经人工审过训练证据的候选。

回执包含 `alpha_id`、`freeze_path`、`validate` 的训练/测试 Sharpe、retention、
rho_book、max_member_rho，以及 `checks`、`buffered`、`outcome`、`reasons`。
对 FASTEXPR 候选，`alpha get` 与 `promote` 还会附带 `power_pool_budget`（算子计费/豁免、数据字段与单数据集状态，以及与平台 checks 合并后的门控摘要）；提供入库说明时，`promote` 与 `buffer add` 附带 `description_review`（官方模板结构、必需章节与已有种子的近似重复度检查），并在实时检查完成后将最新平台阈值、配额和 Theme 倍率去重记录到 `rules-snapshot.jsonl`。
`triage` 对至少两个正边际候选生成 `submission_plan`，以训练期边际 Sharpe 为权重。`shelf list` 和 `shelf plan` 使用候选架上仍开放且训练期 Sharpe 为正的候选，以训练期 Sharpe 为权重。`shelf plan` 在零个或一个候选时也返回有序的 `selected` 列表。

`shelf plan --max-correlation 0.70` 的上限可在 `(0, 1]` 内设置，默认 0.70。每对候选使用双方测试起点中较早日期之前的共同交易日。至少需要 120 天，按未四舍五入的绝对相关系数判断，达到上限即互斥。缺少训练边界、重叠不足或收益恒定的候选对列入 `unknown_pairs`，不能同时入选。`optimal` 表示是否已证明总权重最优。规划只提供建议，提交时仍要复核平台检查。详见[候选门槛与提交规划](tool-absorption.md)。
测试期门未通过时，`steps.checks` 为 `skipped`。
`steps` 保存各步状态和已完成的冻结、验证及入库证据。任何执行异常立即停止，
返回 `ok: false`、现有类型的 `error` 和退出码，同时在 `data` 保留已完成证据及 `failed_step`；
`--save PATH` 保存完全相同的回执，且不能覆盖冻结文件、候选架或 seed 元数据。

验证通过但元数据缺失时，返回 `ok: true`、`outcome: metadata_required`、`buffered: false`，
保留验证证据、缺失项与 `next_action`。补齐说明后沿原冻结选择继续；Campaign 保留这个结果，
不会自动反复请求平台来等待本地说明被补全。

`promote --dry-run` 同样读取冻结后的测试期，测试期门通过后执行实时检查。未提供 `--selection` 时也会写冻结文件。
通过且入库元数据齐全时返回 `outcome: would_buffer`；说明未齐仍返回 `metadata_required`。
候选架和 seed 元数据均不写入。平台提交另见下文。

```bash
python3 research_cli.py promote ALPHA_ID --selection choice.json --review-receipt receipt.json
python3 research_cli.py promote ALPHA_ID --selection choice.json --review-receipt receipt.json --pc-distribution capture.json
```

`--review-receipt` 用冻结清单和已保存的 `promote --save` 回执离线复核 Regular 候选。
它核对候选身份、冻结窗口和源码设置，重新读取留存、正式检查及原有成本压力情景。
`recorded_outcome` 保留当时的决定，`review_outcome` 分别报告 `blocked`、`deferred` 或 `passes_review`。
缺少正式 PROD 判定时会列出证据缺口，已有明确失败项也会保留。离线复核不会调用平台、重新打开测试期或写候选架。
复核结论限于归档时的证据。Power Pool 应按专用通道检查。

`alpha check` 和离线复核都会在 `production_correlation_evidence.formal` 留下原生 PC 状态、数值、门槛和已知捕获时间。可选的 `--pc-distribution` 读取同 ID 的生产相关性端点存档，以 `source`、`requested_ids` 和 `results[ID]` 定位捕获，另列最高值和分箱。候选仍以正式检查裁定，完整对照 Sharpe 缺失时，超线豁免保持未知。
[平台提交规则](https://platform.worldquantbrain.com/learn/documentation/consultant-information/getting-started-finding-consultant-alphas-read-first)

### 用现有问题文件交接

`<research>/open-threads.md` 是跨会话的当前问题清单，不另建一份状态摘要。
保留现有 `- [open]` / `- [closed]` 格式；问题标题加粗也便于 `feed --from-threads`
抽取查询。下面只是写法示例，不是研究结论：

```markdown
- [open] **修订效应还是价格动量？** — 证据：批次文件 / alpha key；下一步：保持设置，加入区分两者的对照；query: analyst revisions price momentum
- [closed] **某代理能否检验该机制？** — 结论及适用范围；证据：报告路径；重开条件：覆盖率或代理变化。
```

只更新本轮受证据影响的问题。完整推导、负例和参数放在所链接的记录里；
交接保留决策理由、未解决分歧和下一步，不复制工具输出或整段对话。
`feed --action` 在原始结果上补本地书暴露和既往试验证据；缺失台账或未知领域保持 unknown，
零命中不等于未被探索。检索失败、空结果和已读重复分列在 `searches`，论文保留 DOI/URL。
记忆索引仍由 `memory_index` 生成，按当前问题取相关条目；路径与账户限制从当前 CLI
和平台读取，索引不写死旧机器路径、日期报告或费用假设。

### 有界并发、缓存与主动下一步

```bash
python3 research_cli.py feed --from-threads --workers 4 --timeout 30 --dry-run
python3 research_cli.py feed --topic "analyst forecast dispersion" --topic "earnings quality" --action
```

`--workers` 为 1–8，默认 4；`--max-topics` 限制关键词、种子扩展、固定订阅源与行情任务总数，
超过预算的任务会列为 deferred。`--timeout` 是单次网络请求的超时秒数；检索后按输入顺序
轮流选取，完成先后不会改变结果。
网络调用在锁外；提交结果前会锁住状态并重读 seen，避免并发重复选中。
关键词保留相关性顺序；引用图的顺序、来源和覆盖范围另记在 `retrievals`。
`--min-citations` 默认 0，让新论文保留资格；引用量不替代相关性或经济解释。
`provider_ranks` 记录各查询中的原始位置；兼容字段 `rank` 仍是旧分数，不代表选取顺序。

OpenAlex 使用 `<research>/cache/papers/`。缓存键包含实际请求选项。相同请求并发未命中时
只由持锁者抓取；有效缓存直接复用，过期或损坏才重新读取。缓存写入失败仍保留成功获取的结果。
论文输出包括可用的出版页、DOI 与 PDF 链接；来源未提供的全文保持未知。

`next_actions` 是有上限的建议：失败查询附 CLI 参数数组 `argv`，未搜主题给下一批参数，
无法推导查询的问题给原文件位置，已获得的论文给来源阅读和反例对照任务。
`argv` 是传给 `research_cli.py` 的参数列表，不是可以直接拼接进 shell 的字符串。
中文问题可以保留中文标题，并显式写 `; query: ...`；系统不自动编造翻译。
摘要用 `reference_count` 显示参考文献数量，完整 ID 列表留在单篇记录；同一论文的 DOI 和
OpenAlex ID 会共同参与去重，旧的无 DOI 标题记录继续有效。

### 多来源线索与本地论坛材料

```bash
python3 research_cli.py feed --source all --topic "earnings guidance" --max-topics 12 --summary --dry-run
python3 research_cli.py feed --market coinbase:BTC-USD --book-depth 10 --summary --dry-run
python3 research_cli.py feed --market alpaca:AAPL --market-feed iex --summary --dry-run
```

没有选择来源时沿用论文检索。`--source` 可重复，`all` 选择内置来源及配置文件中的来源；
行情须由 `--market` 或配置文件明确指定市场与品种。`--limit` 限制每项任务的返回条数，
`--total` 限制最终选取条数。各来源共享 `items`，旧的 `papers` 数组已移除。

| 入口 | 实际来源 | 覆盖与访问条件 |
| --- | --- | --- |
| `--source paper` | OpenAlex 元数据、摘要、参考文献与后续引用 | 正文仍由 `paper --id --full-text` 显式读取；引用边不表示赞同 |
| `--source news` | Google News RSS 搜索 | 聚合标题与摘要，不代表已读原始报道或完整新闻覆盖 |
| `--source social` | Bluesky 公共帖子搜索 | 公共端点可能拒绝访问；403 是来源失败，不是空结果 |
| `--source forum` | Hacker News 索引搜索 | 特定社区的故事与讨论线索，不代表全部金融论坛 |
| `--source trends` | Hacker News front_page 索引 | 当前社区注意力，不能推断全网热度或收益方向 |
| `--market coinbase:BTC-USD` | Coinbase Exchange 聚合 L2 盘口 | 单一加密资产交易所；不是股票盘口，也不是逐笔委托队列 |
| `--market alpaca:AAPL` | Alpaca 股票最佳买卖报价 | 需要 `APCA_API_KEY_ID`、`APCA_API_SECRET_KEY`；默认 IEX 仅一个交易所，其他 feed 取决于订阅权限 |

行情每次重新请求，不复用旧快照。`--book-depth` 为本地保留的档数（1–50），不扩展提供方
覆盖，也不会把 Alpaca 的单档报价变成多档盘口。结果保留来源时间、采集时间、市场、feed、
原生数量单位、覆盖范围及价差/失衡等派生观察；缺失或非法档位不会被补成可用的统计量。
这些是当前观察，不能直接冒充历史回测数据。

可以在研究目录的 JSON 配置中接入已有论坛摘录。

```json
{
  "sources": [
    {"id": "community-export", "kind": "forum", "adapter": "file", "path": "forum-excerpts.jsonl"}
  ]
}
```

```bash
python3 research_cli.py feed --sources-file radar-sources.json --source community-export --summary --dry-run
```

每个来源都要有唯一 `id`、`kind`、`adapter`；自定义 ID 不能覆盖内置 ID。
`rss` 接受 `url`，支持 RSS/Atom 和可选的 `{query}` 占位符。`file` 接受 `path`。
`market` 接受 `venue`、`symbol` 和可选 `depth`、`feed`。
另可显式配置 `bluesky`、`hn`、`hn_frontpage`。固定适配器的 kind 分别为 `social`、`forum`、
`trend`、`market`，RSS 和文件的 kind 可选 `news/social/forum/trend/web`。
未知字段、重复 ID 或含凭据的来源 URL 会在任何请求前被拒绝。密钥只放环境或私有 `.env`。

本地 `.jsonl` 每行一个对象，`text` 或 `content` 必填，其余字段可选：

```json
{"id":"comment-1","title":"参数变化的观察","text":"已保存的评论摘录","author":"source-author","parent_id":"thread-1","published_at":null,"published_at_raw":"2个月前","content_scope":"selected_excerpts"}
```

也接受 UTF-8（可带 BOM）的 `.txt`、`.md`，每文件上限 4 MiB。相对路径以来源配置文件目录
为基准。缺少 ID 时生成确定性标识；缺少标题时使用首个非空文本行。导入保留原始记录、作者、
主帖/评论关系、文件路径和行号；`review` 等附加内容留在原始证据里。坏行与可用行分别计数。
`collected_at` 是导入时刻；“6个月前”、年份、无时区日期等不会被捏造成精确发布时间。
文件中的代码始终作为文本保留，不执行。导入摘录不意味着已经抓取完整帖文或访问登录论坛。

先看 `--summary` 的短摘录、来源回执和下一步，再按 `evidence_path` 读取完整记录。
正常运行先将选中证据写入 `<research>/inspiration/evidence/`，再提交草稿与 seen；
`--dry-run` 不写这三者，但缓存和显式 `--save` 仍可写入。来源失败、真正空结果、重复已读
分别记录；检索预算、提供方截断和未取回内容通过 coverage/deferred 信息保留。
相同来源的转帖不能算独立佐证，热度和他人回测指标只产生待核验线索。

`next_actions` 按材料类型提供原始来源、出版时间与历史可观察性核对，论文阅读/引文扩展，
以及失败来源的重试参数。形成研究假设前，分别写清来源声称了什么、已有证据支持什么、
什么结果能够否定自己的解释；真实模拟与提交仍需遵守各自执行边界。

### 导入外部定向检索

外部检索工具可以按经济机制分别搜集交易员、投资者和量化研究者的观察。保留实际检索式，
打开候选链接核对作者原文，再把检索回执和读到的摘录交给 `feed`。配置和导出文件放在研究目录。

在 `radar-sources.json` 中声明一个 `format` 为 `harvest` 的本地来源。

```json
{
  "sources": [
    {"id": "web-harvest", "kind": "web", "adapter": "file", "path": "harvest.jsonl", "format": "harvest"}
  ]
}
```

`harvest.jsonl` 每行一个对象。下面的域名和内容仅用于演示记录格式。

```jsonl
{"record_type":"search_receipt","query":"relative strength pullback","audience":"trader","searched_at":"2026-11-17T08:00:00Z","status":"complete","results":[{"url":"https://example.org/trader-notes","status":"opened"},{"url":"https://example.org/search-only","status":"snippet_only"},{"url":"https://example.org/restricted","status":"blocked"}]}
{"record_type":"observation","query":"relative strength pullback","audience":"trader","read_status":"opened_original","read_at":"2026-11-17T08:05:00Z","url":"https://example.org/trader-notes","title":"Relative strength pullbacks","text":"作者观察到，部分走势强于同行的股票在低量回撤后恢复上涨。","review":{"source_claim":"作者描述了低量回撤后的走势恢复。","mechanism":"短期卖压可能在回撤期间消退。","variables":["行业内相对强弱","回撤深度","回撤期间成交量"],"falsification":"控制回撤深度和波动率后，低量组后续收益没有改善。","control":"匹配回撤深度和波动率的普通成交量回撤","classification":"classic_baseline","closest_family":"相对强弱与短期反转","overlap_note":"需要核对已有趋势回撤实验的成交量对照。"}}
```

| 记录 | 必填信息 | 进入 feed 的位置 |
| --- | --- | --- |
| `search_receipt` | `query`，`audience`，带时区的 ISO 时间 `searched_at`，`status` 为 `complete` 或 `failed`，`results` 为包含 `url` 与 `status` 的数组。结果状态为 `opened`、`snippet_only` 或 `blocked`。 | 完整输出的 `search_receipts`。来源覆盖记录回执数量 `search_receipt_count`、检索状态 `search_status_counts`、结果状态 `search_result_counts` 和各视角的次数 `search_queries_by_audience`。 |
| `observation` | `query`，`audience`，`read_status: opened_original`，带时区的 ISO 时间 `read_at`，公开 `url`，以及 `text` 或 `content`。可沿用普通导出的标题、作者、发布日期和 `content_scope`。 | `items`、证据与草稿。完整输出、摘要和草稿保留 `harvest` 及可选 `review`。 |

`audience` 可取 `trader`、`investor` 或 `quant`。只看到搜索摘要或遇到访问限制的链接留在回执里。
`search_queries_by_audience` 统计各类受众的检索尝试次数，包含失败与重试。`search_result_counts`
统计回执报告的所有结果行。`--limit`、`--total` 和 seen 去重针对可入选的观察。

检索结果与已读状态由采集者报告。`read_at` 是实际阅读时间，`collected_at` 表示本地导入时间。
来源的陈述进入 feed 后仍处于 `unverified_claim` 状态。

`review` 各字段可选。用 `source_claim` 写作者的原意，用 `mechanism`、`variables`、`falsification`
和 `control` 写自己的研究设计。`variables` 的数组元素须是非空字符串。`classification` 可取
`classic_baseline` 或 `new_lead`。`closest_family` 和 `overlap_note` 记录需要核对的既有研究。
同一原文尽量使用同一个链接，不同网址仍可分别出现。判断转载和机制重复需要对照原文与已有试验。

`--summary` 中 `review` 的文本字段和变量名称各最多显示 200 个字符，变量最多显示前 8 个。
截断时标记 `review_truncated`。完整输出及草稿保留完整备注和原有换行。

```bash
python3 research_cli.py feed --sources-file radar-sources.json --source web-harvest --summary --action --dry-run
python3 research_cli.py feed --sources-file radar-sources.json --source paper --source web-harvest --topic "relative strength pullback" --summary --dry-run
python3 research_cli.py feed --sources-file radar-sources.json --source web-harvest --action --draft-cards research-drafts.jsonl
```

检索和打开网页都由采集者完成。单独运行本地来源只读取导出文件。组合命令还会向 OpenAlex 检索论文。
去掉 `--summary` 可查看完整回执。

`--action` 的完整输出为结构化观察列出 `block_guess`、`book_exposure` 和 `prior_trials`。
摘要的 `ledger_hint` 汇总这些线索，供复核已有试验。

确认摘录、回执和研究假设后，用最后一条命令写入证据、草稿和 seen。相对草稿路径以当前目录为基准。

### 从发现走到可核对的阅读证据

```bash
python3 research_cli.py feed --topic "analyst revisions information diffusion" --dry-run
python3 research_cli.py paper --id W2741809807
python3 research_cli.py paper --id W2741809807 --full-text --max-chars 12000
python3 research_cli.py feed --seed W2741809807 --follow references --from-year 0 --dry-run
python3 research_cli.py feed --seed W2741809807 --follow citations --dry-run
```

示例 ID 用于演示接口，实际使用 feed 返回的 ID 和 `next_actions`。先用短摘要判断是否值得读，
再读取单篇完整记录、按需读取正文。正文超过窗口时执行返回的下一段命令，不重新抓取全文。
参考文献扩展用于追溯概念和识别设计；后续引用用于寻找延伸、复核与争议。引用边本身不表示
支持或反对。`--from-year 0` 可在追溯基础文献时解除默认年份门槛。

feed 保留 `openalex_id`、来源、阅读状态、摘要原长度与截断标记；正文始终由显式命令读取。
`paper --id` 复用检索时保存的完整记录。参考文献一次最多核对 100 个已公布 ID，后续引用只取
有界的一页，`coverage` 显示尚未取回、无法解析及被筛选的范围，不把局部阅读冒充穷尽调查。
DOI 的常见前缀形式会统一，已有 seen 历史继续用于去重。

正文使用 OpenAlex 已公布的 GROBID TEI，解压和解析均在本地完成，完整提取文本保存在研究目录。
默认每次返回 12000 字符，上限 100000；下一段带明确 offset。没有摘要、只有 PDF 链接、
没有 TEI、服务访问失败是不同状态。TEI 仍可能漏掉表格、公式或原 PDF 内容，阅读后要核对
样本、识别策略、经济解释和反例，再写研究假设；草稿不会自动填上这些判断。

| 开源工具 | 适用能力 | 本仓库的选择 |
| --- | --- | --- |
| [PyAlex](https://github.com/J535D165/pyalex) | OpenAlex 单篇、筛选、引用及 PDF/TEI 获取 | 沿用现有客户端，接入对应稳定接口与记录缓存 |
| [paperscraper](https://github.com/jannisborn/paperscraper) | 多预印本来源、DOI 到文件的获取流程 | 借鉴“元数据发现与正文获取分开”；当前不引入生物医学数据转储依赖 |
| [semanticscholar](https://github.com/danielnsilva/semanticscholar) | 学术图、推荐与异步分页 | 可作另一个来源；当前改进沿用已有 OpenAlex 证据与缓存 |
| [GROBID](https://github.com/grobidOrg/grobid) | PDF 转结构化 TEI、引文解析 | 使用 OpenAlex 提供的解析结果；无需本机部署 Java/模型服务，官方不保证原生 Windows 支持 |

访问政策以 [OpenAlex 当前认证文档](https://github.com/ourresearch/openalex-help/blob/main/content/api/authentication.md)
和 [全文文档](https://github.com/ourresearch/openalex-help/blob/main/content/access/fulltext.md) 为准。
目前基础查询可不带 key，正文下载需要 key。`OPENALEX_API_KEY` 可从环境或私有 `.env` 读取，
不会进入缓存和回执；不自动注册账户、不自动下载整库，也不把网页或摘要当成已经读过的正文。


论文的输入需求和台账块提示按完整词或短语匹配，保留简单复数。`technology adoption`
不会因含有 `option` 子串而接上期权实验，`steps` 也不会被当作 EPS；这些提示仍须人工复核。

在用户授权的研究范围内，AI 应主动完成可获取的前置事实、比较不同解释、准备下一项实验并
先 dry-run。存在反证时先解释分歧，避免反复微调同一个高分表达式。工具的下一步建议提供证据
入口；模拟、验证和提交仍遵循各自边界。

证据、seen 与草稿各自原子提交，顺序为证据 → 草稿 → seen；前面的写入失败不会消耗 seen。
它们不是跨文件事务：中断可能留下未引用的证据或重复草稿，seen 提交后 stdout 未送达也可能
消耗本次选中条目。`--dry-run` 不写证据/seen/草稿，缓存和显式 `--save` 仍可写入。
Windows 使用系统字节锁，POSIX 使用 flock；进程退出后系统释放锁，旧 `.pid` 文件不会阻塞新任务。


## 我要回答……

### 台账里有什么、对不对

| 问题 | 命令 |
| --- | --- |
| 台账的 status 和平台对不对得上 | `python3 research_cli.py ledger sync --apply` |
| 按轴分组看一眼：`n` / 中位数 / 地板税占比 | `python3 research_cli.py ask --by neutralization --stat n,median:sharpe,floor_share` |
| 某个旋钮在面板内的斜率（不是语料趋势） | `python3 research_cli.py ask --by decay --panel turnover,fitness` |
| 同一构造换设置之后还相关多少 | `python3 research_cli.py ask --matrix corr --matrix-within expr` |
| 哪些行「零 FAIL」但检查其实没算 | `python3 research_cli.py ask --where check=SELF_CORRELATION:PENDING --list` |
| 有没有两个 alpha 的 PnL 其实是一个 | `python3 tools/dedupe_ledger.py` |
| 哪些行缺 `family` 标签 | `python3 tools/derive_family.py` |
| 同一批里有没有「不同表达式同一个结果」 | `python3 tools/degenerate_batch.py` |
| 按 PnL 相关聚类（不是按结构） | `python3 tools/cluster_ledger.py` |
| 记忆索引与条目是否一致 | `python3 tools/memory_index.py --workspace <workspace> --check`；生成链接统一使用 `/`，兼容 Windows 和 POSIX |

`ask --where has=pnl`、`ask --matrix corr` 和 `ask --factor-ids` 优先读取已登记并通过校验的 Parquet 收益，只有未登记的 ID 才读取旧 JSON。组内有未测量的候选对时，`effective_bets` 和 `pc1_share` 返回 `null`，`median_abs_r` 仍汇总已测量的候选对。`independence` 报告的 `calm_days` 统计平稳期天数，平稳期测得的相关对数见 `calm.pairs`。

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
旧 JSON 快照仍可读取。`migrate-workspace --dry-run` 预览可迁移数量，正式迁移验证 Parquet 后归档原 JSON。

`--stream` 将扫描进度写到 stderr。`discovery.complete` 表示请求范围的目录是否完整读取或命中新鲜缓存。
每个数据集报告扫描行数、匹配数和错误。`matches: null` 表示未取得可筛选的记录，`matches: 0` 表示在读到的记录中没有匹配。
遇到最终 `RATE_LIMITED` 时保留已有结果，后续数据集标为 `not_scanned`。

```bash
python3 research_cli.py mine --dataset fundamental2 --limit 5
python3 research_cli.py mine --dataset news18 --expr 'vec_sum(reviewed_event_field)' --emit draft.json
```

`mine` 和 `catalog unused` 都从本地缓存读取字段，并用 AST 识别台账里的字段引用。
`mine` 使用默认模拟范围，`catalog` 展示缓存新鲜度和范围不匹配的排除数量，每个字段的 `source` 保留选中快照及账户信息。
`catalog unused` 遍历所有缓存范围，每个字段 ID 只计一次。优先选择匹配当前账户的快照，再按新鲜度和保存时间选择。
两条命令都会跳过其他账户的快照，未绑定账户的旧目录只作为账户归属未知的研究线索。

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
| 有哪些可复用的零件，哪些只服务过一个族 | `python3 tools/parts_catalogue.py --seeds` |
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

用 `simulate` 预览单个文件，或者把它和其他实验臂放在同一份 `probe` spec 中。

```bash
python3 research_cli.py lint --file reversal.py --setting lookback=0 --offline
python3 research_cli.py simulate reversal.py --setting lookback=0 --dry-run
python3 research_cli.py probe python-reversal.json --dry-run
python3 research_cli.py probe python-reversal.json --check
```

将下面的 JSON 存为与源码同目录的 `python-reversal.json`。

```json
{
  "name": "python-reversal",
  "design": "explore",
  "settings": {"language": "PYTHON", "lookback": 0, "testPeriod": "P1Y"},
  "arms": [{"label": "reversal", "source_file": "reversal.py"}]
}
```

直接读取 `.py` 时，`lint` 和 `simulate` 把整份文件作为一个 Python Alpha。
`probe` 则按每臂的有效设置选择语言。Python 臂可使用相对于 spec 的 `source_file`，
也可用 `expression` 写入完整源码，二者只能选一个。stdin spec 使用内联源码。
探索批次可以混合语言并分组运行。受控实验的对照和干预臂须使用同一语言。

静态检查会解析单个顶层 `@alpha(data=[...])` 函数，核对两个位置参数与字面量字段列表。
`data.universe` 由平台隐式提供。回测运行在平台上，离线 lint 与预览仅解析源码。
在线预检还要求当前账户的 `OPTIONS /simulations` 声明支持 `PYTHON`，并核对同一账户、
region/universe/delay/instrumentType 的字段目录。语言证据不足时会报告
`python_language_unverified`。字段目录无法核验时会报告 `catalog_unverified`。
`--allow-lint-errors` 对 Python 预检无效。
FASTEXPR 算子目录、结构匹配、换手估计和自动消融均不适用于 Python 源码。

Python 的 `lookback` 是额外历史行数，最多可用 `lookback + 1` 行，热身阶段可能更少。
静态检查用每臂的生效设置比较直接字段访问。`data.close[-N]` 所需行数超过上限时
提示越界风险，`data.close[-N:]` 提示切片可能截短。两项都是警告，用来复核源码的
保护逻辑，检查范围限于上述字面量访问。源码负责处理 NaN、原生 dtype、热身与返回形状。
REGULAR 请求统一省略 `selectionHandling` 和 `selectionLimit`，Python 还省略
`unitHandling` 和 `nanHandling`。核对实际请求看预览的 `payload.settings`，
在线预检与执行器都按实际发送的设置验证。`settings_capabilities.omitted_from_payload`
会列出输入中被省略的设置。

持久批次与 checkpoint 保存当时的源码，恢复沿用该版本。源文件路径只保留在本地批次中，
平台请求的 `regular` 字段包含源码。`--save` 和 `--batch-path` 不能覆盖 Probe 引用的源码文件。

#### 批次流程与复用

| 问题 | 命令 |
| --- | --- |
| 我要持续推进一组实验（常态） | 沿用 `brief → campaign status → campaign preview → campaign run → ledger analyze`；由一个执行者推进队列，具体命令见 [台账工作流](ledger-workflow.md) |
| 不登录、不花额度，先查看整批请求 | `python3 research_cli.py probe sample-batch.spec.json --dry-run`；输出完整 payload、设计上下文和精确重复证据，正式模拟前再做实时目录检查 |
| 按当前账户核验这份 spec，但不模拟 | `python3 research_cli.py probe sample-batch.spec.json --check`；使用与正式运行相同的臂和生效设置 |
| 已经在网页或其他客户端跑过模拟 | `python3 research_cli.py probe --from-simulation SIMULATION_ID`，读取任务状态和已有 Alpha ID |
| 我要开一个单次实验 | 直接写一个两三条臂的 spec，`python3 research_cli.py probe sample-batch.spec.json`（没有模板文件了） |
| 这批臂相对对照变了多少 | 看 `comparisons.rows`：arm 减 control 的训练期差值；缺失项列在 `unavailable`，explore 批次不计算归因 |
| 我想跑一批，但怕名字写错 | `tools/guarded_sim.py`（库，不是 CLI） |
| 这个池子够不够厚 | `python3 research_cli.py health --pool` |
| 这个字段到底什么量纲 | `python3 tools/probe_units.py` |

`health` 用共同交易日评估账本。默认训练窗截止于 `--train-end` 和可测成员已记录测试起点中的最早日期，
池内每条候选还受自身测试起点约束。最低重叠天数与 `triage` 相同，可用 `--min-overlap` 提高。
`--pool` 对有缓存的成员计算日频相关性，报告与通过计数使用同一次测量，返回每条候选的截止日期和重叠天数。

日常实验维护一份 spec，并由 campaign 统一推进；下面的 probe 命令用于单个批次或排查。
`--dry-run` 离线预览，正式运行包含在线预检。仅在单独诊断字段或权限时使用 `--check`，
不必每轮恢复前额外再查一次目录。
`idea` / `mechanism` / `note` 会随输出和批次文件保存；`--strict-gate` 只拒绝表达式与完整设置
都相同的已完成结果。所有组先通过本地校验，等效设置合并，整批复用会话。输入支持 UTF-8 BOM。

精确身份由设置签名和对应语言的源码标识组成。FASTEXPR 经 AST 规范化，消除注释和
冗余括号等差异。Python 只统一换行符，保留缩进、注释和字符串内的空白，设置以实际发送的
REGULAR 字段为准。
`gate.completed_refs` 给出精确匹配的台账标识、批次和现有训练指标。`gate.structural_refs`
给出 FASTEXPR 同经济块、同骨架的台账线索。`--strict-gate` 继续按 `exact_repeat_keys`
拒绝台账中的已完成精确重复。历史设置缺失时不补上今天的默认值。

预览也会查看当前指定的批次路径。精确匹配的已完成记录见
`gate.checkpoint_completed_refs`，能回读的任务见 `gate.checkpoint_recovery_refs`
以及 `next_actions` 里的 `probe --recover`。这只检查当前默认路径或显式的
`--batch-path`，可以用该选项指向以往的批次。预览不联系平台，给出的引用不会自动替换结果或重提任务。
恢复时优先沿用已记录的任务地址或 Alpha ID。任务身份缺失时才核对平台最近的候选列表，
须有唯一匹配的源码和完整设置。Python 源码仍按保留缩进的规则匹配。台账中旧的部分
`settings_fingerprint` 用于占位记录，不能拿来替代完整请求判重。
任务进入终态且没有 Alpha ID 时，回执计入 `execution.terminal`，结束该任务的回读。
`UNSUBMITTED` 是 Alpha 的提交状态，不能证明模拟失败，也不能替代缺失的训练期数据。
`complete` 和 `execution.train_evidence` 继续描述训练证据；执行已经终止不等于研究结果齐全。

```bash
python3 research_cli.py probe sample-batch.spec.json --batch-size 6 --summary --batch-path sample-batch.json --save sample-response.json
python3 research_cli.py probe --recover sample-batch.json --max-wait-seconds 60 --summary
python3 research_cli.py probe --resume sample-batch.json --dry-run --summary
python3 research_cli.py probe --resume sample-batch.json --batch-size 6 --max-wait-seconds 60 --summary
python3 research_cli.py resume checkpoint.json --batch-size 6 --max-wait-seconds 60
```

示例文件放在研究目录；从该目录运行或传绝对路径。`--batch-path` 是持久批次，`--save` 是
输出回执，两者使用不同路径。回执给出 `path`、`run_id`、`started_at`、`request_fingerprint`、
原始 `arm_order`、逐臂状态、`execution`、`recording` 和 `next_actions`。
`--save` 与批次、checkpoint、恢复输入或冻结选择同路径时会在执行前拒绝；错误回执也不会
写入受保护文件。读取保存回执恢复时，同样保护其指向的实际批次。

`probe --from-simulation` 接受已有任务 ID 或
`https://api.worldquantbrain.com/simulations/ID`。多模拟按父任务返回顺序读取子任务，
单模拟沿用同一回执结构。`rows` 保留任务状态，`alpha_ids` 收录已取得的 Alpha ID。
任务返回 `Retry-After` 时记录建议等待时间并结束该任务的读取。子任务列表暂不可取时，
`children_state` 为 `unavailable`。

需要进一步分析时，用 `--save` 保存回执，对未入账的 Alpha 显式执行
`ledger record ALPHA_ID`，再用 `triage --batch PATH` 读取对应训练证据。
`triage --batch` 也接受模拟和检查回执的 `results`，以及模拟 checkpoint 的 `records`，默认仍读取训练视图。
`--from-simulation` 本身只读现有任务，回执以任务身份和状态为主。
[BRAIN API 的父子任务说明](https://platform.worldquantbrain.com/learn/documentation/brain-api/brain-api)

`probe --summary` 返回训练期表格：label、role、执行状态、S/F、换手、margin_bps、
两段训练 Sharpe 和 alpha_id。展示和预检明细最多 20 条，并给出总数、略去数量与完整批次路径。
`truncated` 标明缩略，`preflight_deferred_total` / `preflight_deferred_omitted` 给出延后项计数。
`summary.full_evidence` 仅在真实保存的检查点存在时给出 `available: true` 和完整路径；
dry-run/check 保留 `available: false`。`next_actions[].argv` 带实际 `--research-dir`，
供调用方直接按参数数组执行，不另猜恢复命令或工作目录。
缺失显示 `-`，真实的零保留为零；完整批次不截断。读取旧结果可用
`compare sample-batch.json --summary --format markdown`，表格仍装在单个 JSON 回执里。

臂可声明 `role: "candidate"` 或 `role: "diagnostic"`，与实验 `design` 分开。
diagnostic 保留用于归因，但不能进入候选冻结、候选架、晋级或新提交；恢复和刷新不抹掉角色。
旧记录没有声明时保持 unspecified，不从 C1 之类的标签或备注猜测。

每个 POST 之前保存提交意图，拿到任务身份后立即保存。准备阶段中断时，下次调度会回收
可确认尚未发出 POST 的占位，保存的批次可恢复为排队。若槽位账本比批次先保存了任务地址，
中断后 `resume`、`probe --resume` 和 `probe --recover` 会用同一预约补回地址，
由对应账户继续查询。取得 Alpha ID 后，指标读取中断可直接沿用该 ID。没有确切任务身份的
发单尝试保持结果未知，需先核对身份。

`simulate` 和 `resume` 对同一份 checkpoint 互斥。结果写入台账后才清理已完成的自动
checkpoint。收到取消或记账写入失败时，错误回执给出已保留的 `error.details.checkpoint`。
修复写入问题后，可用 `resume PATH` 向原台账补记已完成的结果。
争用同一批次时，回执的 `error.details.reason=batch_locked` 给出批次和锁路径；
能读到时附带 `owner.pid` 和 `owner.acquired_at`，只表示锁文件中观察到的内容。
先检查已有执行者，不删锁、不另起一个执行者抢同一批次。

Probe 的 `--max-wait-seconds` 默认 300 秒，兼容 `--max-wait`。
CLI 中这两个写法指向同一个预算参数；不同命令仍保留各自的默认值、类型和预算范围。
登录、预检、模拟、恢复查询和 PnL 补读共用一次 Probe 等待预算。
预算耗尽时，未发出的工作保持排队。任务进入终态后立即释放槽位，空位可在同一组接下一条任务。
前组若只剩指标待取，`probe` 会先启动后续设置组，再在剩余预算内补读。指标尚未生成时，
回执保留 Alpha ID、等待状态和建议重试时间。`--recover` 接受批次或保存的回执，只读现有任务并幂等补账。
连接中断和暂时的网关错误允许在预算内重试读取。重试后仍无法读取时，已接受模拟保留原有任务
或 Alpha ID，供 `resume` 使用。网关错误或超时造成的未知提交要先回读平台状态。
`--resume` 继续已排队或已接受的任务，支持离线预览。同批次的运行和恢复持有互斥锁。
字段目录暂时不可用或字段查询预算耗尽时，`probe` 在 `preflight_deferred` 保存排队组、字段证据、
重试原因、`attempts` 和 `retry_at`。普通暂时失败只推迟受影响的组，本地退避从 15 秒逐次翻倍，
最多 300 秒；明确的目录限流推迟同批次、同账户的新预检，并尊重平台给出的更长等待时间。
提前再次 `--resume` 不重查仍在退避的组，也不增加其失败次数。可核验的其他设置组继续推进，
已受理任务照常回收。Campaign 根据最早可推进的排队组或已受理任务安排下一轮。
明确终止的执行失败进入原台账，以 `failure:` 开头的稳定键保存表达式、设置、错误和来源。
这类记录的 `execution_outcome=failed`、`alpha_id=null`，不会覆盖已有 Alpha 的有效指标，
也不会生成零 fitness 或把执行错误判成经济假设被证伪。未完成的请求、失败的状态读取和缺失指标仍为 deferred。
`recording.recorded_failures` 给出失败种子数；idea 优先取 `arm.idea`，其次取 spec 的 `idea`，
缺失时在 `missing_idea_count` / `missing_idea_labels` 明示，不从表达式或名称编造。
`provenance` 保留 run、请求指纹、源 spec 和臂标签。整批失败仍返回 `SIMULATION_FAILED`，
但先完成记账，错误详情保留 `recording` 和 `summary`。旧批次的记账策略不明确时，保持未补账。

模拟并发统一使用 `--batch-size N`，不再硬编码上限 3。已验证的账户上限会约束请求；
平台没有公布上限时，默认 3 只是有来源标记的保守本地策略，可显式提高请求预算，
但工具不会把配置当成已获授权的并发。`scheduling` 保留 requested/effective/platform_limit。
`simulation_slots.py` 在同账户、同研究目录内共享持久占位；接受或结果不明的提交不按时间过期，
只有确认完成或拒绝才释放。不同研究目录及工具外启动的任务不共享这份占位。
满位时先进行一次短预算、只读的受理任务核对，确认平台终态后回收占位，并保留终态回执；
旧 checkpoint 不能再次把已回收的同一预约占满。一次 404、读取失败或经过很久都不能证明任务结束。
恢复可调整并发而不改变研究请求指纹；权限收缩时先取回已接受任务，再核验新启动的请求。

批量初筛可以用 `--setting simulationMode=QUICK --setting visualization=false`。
有训练期和留存期拆分要求时可同时显式设置 `--test-period P1Y`。候选晋级、入架和新提交
需要用 `--setting simulationMode=FULL` 复跑，通过原有门槛后使用 Full 结果的 Alpha ID。

QUICK 初筛可以显式加 `--defer-quick-pnl`，先保存 Alpha ID、训练期汇总指标和检查点，
把日收益及两段训练 Sharpe 留到补读阶段。回执中的 `quick_pnl.pending_labels` 列出待补臂，
`quick_pnl.recover_argv` 给出补读命令。FULL 照常获取训练证据并沿用原有门槛。

```bash
python3 research_cli.py probe quick.spec.json --dry-run
python3 research_cli.py probe quick.spec.json --defer-quick-pnl --batch-path quick-batch.json
python3 research_cli.py probe --recover quick-batch.json --pnl-alpha-id CANDIDATE_ID --pnl-alpha-id CONTROL_ID
```

初筛后，可重复指定批次里已记录的 QUICK Alpha ID，补读候选和必要对照。未选的日收益继续保持待补，已受理任务照常回收。省略 `--pnl-alpha-id` 会补读整批，恢复只查询已有任务和 Alpha，并把证据写回原批次。

`simulate/resume` 使用 `scheduling.quota` 展示配额观察；完整 probe 批次保留
`scheduling[].quota`，`probe --summary` 的 `summary.quota` 仅保留最近一次观察，不复制调度历史。

每日配额、并发占位与请求限流是不同信息。成功的重复模拟及 multi 的每个成功子模拟都会
计数；Alpha 列表只保留首次创建日，不能靠“今天新增多少 Alpha”重建剩余额度。

每日刷新点固定为 `America/New_York` 当地零点，自动随夏令时切换。
`observed_at/reset_at` 使用 Unix 秒，`observed_times/header_times/reset_times` 同时显示 UTC、
ET 和中国标准时间（CST，UTC+08:00）。`reset_after_seconds` 是距下次刷新剩余的秒数。
`inbox` 与 `daemon status` 展示同一配额口径。`daemon status --timeout 25` 可覆盖默认的 15 秒状态读取预算。读取超时时，`status_read_timeout` 为真，`running` 为 null，配额和队列计数来自本地工作区。

当模拟响应缺失有效的 `X-Ratelimit-Remaining` 时，状态为 `unknown`，余额为 null。
跨过美东零点后，前一天的余额变成 `reset_due`，余额为 null，等待新回执。
确认余额为零时暂停新提交至美东零点，已受理任务可以继续取回结果，未提交工作保留恢复点。
短期限流仍按 Retry-After 退避。同账户同研究目录共享配额观察。离线 dry-run 显示
`unknown`。

记录集的 HTTP 200 和非空正文不代表就绪，正的 Retry-After 优先。每日 PnL 读取有总等待
预算（默认 180 秒）；超出等待或尝试预算时返回 RATE_LIMITED、保留不完整状态与等待秒数，
不覆盖已有缓存。TIMEOUT、FAIL、ERROR、取消释放模拟占位并计入失败；WARNING 是完成态。
传输错误造成的 UNKNOWN_SUBMISSION 仍需要核对任务身份，不能按终态释放后重新 POST。

认证继续沿用会话缓存和结构化错误。文档的 persona 示例需要人工完成认证，不能把
`input()` 或自动重登循环移入 CLI；此处没有增加另一套凭据文件或自动生物识别登录流程。

目录检查携带账户、region/universe/delay/instrumentType、完整性和时效证据。
`feed` 的关键词只产生阅读线索。提供了明确字段后，才与当前作用域目录核对可用性。

FASTEXPR 从 AST 提取用到的字段与类型，Python 则使用 `@alpha` 的字段声明。
预检先复用仍有效的精确字段证据，未核验字段在当前账户和作用域下各搜索一页平台目录。
查询使用本次调用剩余的等待预算，不再另设 8 秒的单次上限；内部没有调用者截止时间时，
字段核验默认共用 30 秒预算。请求仍按本地节奏串行发起，不把这一节奏解释为平台公布的容量。
只有唯一、作用域匹配的精确 ID 命中可证实字段存在，成功记录立即保存，剩余字段可以下次接着核验。
一次 HTTP 查询本身不能拆到两轮完成；若单字段响应持续超过剩余预算，仍需增加现有的 `--max-wait-seconds`。
无精确命中、多个精确命中或搜索出错时，未核验字段保留为 `unknown`。
回执以 `required_fields_only` 记录这次核验，离线所用的完整快照由独立的目录检查维护。
普通 `catalog fields` 的 `cache.complete=true` 不会自动替代这份逐字段证据。
`--refresh-meta` 强制重新核验，禁用缓存或 `--meta-max-age 0` 时不跨调用复用；
过期、不同账户、不同作用域及损坏的证据都不用于放行。


### Quick 批量回测与续跑

```bash
python3 tools/pipeline/batch_quick.py arms.json --out ledgers/quick.jsonl --concurrency 4 --account-slots 5
```

输入可用 JSON 数组或 JSONL，每条包含 `label`、`expr`、`settings` 和非空字符串 `idea`。
默认使用 `QUICK`，
显式 `settings.simulationMode` 优先。回测结束后由独立 worker 读取指标，回测 worker 可以接下一条。
兼容入口 `tools/pipeline/async_batch.py` 使用同一执行器，默认输出 `ledgers/async.jsonl`，默认 worker 数为 6。

#### 新探索批次的准入

新 POST 前对完整输入做一次检查；`--limit`、worker 数和设置分组都不缩小检查范围：

| 规则 | 证据与处理 |
| --- | --- |
| 每条 arm 有非空字符串 `idea` | 不接受空白、数字或由文件名猜出的说明 |
| 同一 AST skeleton 最多 8 条 | 展开 local，只看最终 signal；更换字段、窗口、local 名称或增加无用赋值不会增加 skeleton 数 |
| 至少 3 个已核实的 dataset ID | 使用实际账号、scope 和有效期匹配的字段记录；只计 MATRIX/VECTOR 信号字段，GROUP/UNIVERSE 不计数 |

第三条采用可验证的数据集口径；arm 自报的 `family` / `dataset` 和字段名前缀不充当证据。
至少 3 个已核实数据集只证明覆盖下界，不证明三个信号独立、有效或符合平台全部预检。
不足 3 个且映射完整时是 `dataset_diversity_insufficient`；映射未知、过期或有矛盾时是
`dataset_diversity_unverified`。已知至少 3 个时，其余未知字段仍会列入诊断。

优先复用现有完整 scope 快照，否则复用既有的精确字段 proof 缓存和查询器。
一批所有 scope 共用 30 秒字段查询预算；限流后本轮其余 scope 只读缓存，不自动连打重试。
`next_retry_at` 存在时按该时间等待；成功字段证据沿原有效期保存，下一次原样调用可以复用。
该预算独立于仿真 `--poll-timeout`。只恢复已接受或未知提交时不再查目录。

完整回执写在输出旁的 `quick.jsonl.admission.json`，stderr 事件给出其实际路径和 blocker。
被拦的新工作写 `status: BLOCKED` 并返回退出码 2；没有发生平台试验，因此不冒充科学失败种子。
修正尚未发出的输入或补足字段证据后，沿原输出继续。已受理/未知提交仍按原身份恢复，
终态历史结果即使缺 `idea` 也能补账；缺失说明可在原 arm 中补齐后重放，不能改表达式或设置。

此准入用于 `batch_quick.py` / `async_batch.py` 的批量探索，支持 FASTEXPR。
Python 或无法可靠展开的程序会明确报 `unsupported_expression`，不会按字符串粗算。
受控的两臂 Probe、Campaign 的既有实验设计和 FULL 验证继续使用各自的验证规则。

| 参数 | 控制范围 |
| --- | --- |
| `--concurrency` | 本进程的回测 worker 数 |
| `--account-slots` | 同账号、同研究目录内共享的本地槽位预算，默认 5 |
| `--poll-timeout` | 启动回测重试、轮询进度、补读指标分别计时，每阶段默认 420 秒 |
| `--limit` | 本轮处理的候选数，默认 0，表示不限 |

阶段预算包含该阶段的会话获取和重试，用于决定能否继续等待或发起下一次请求。HTTP 超时限制连接和读取间隔。已发出的回测 POST
使用独立的 90 秒网络超时接收 `Location`，因此整个命令的耗时还取决于各阶段和正在执行的请求。
进度和指标轮询优先采用平台给出的 `Retry-After`。没有等待提示时使用本地轮询间隔，格式错误的头会报告读取错误。

续跑时用同一份 arms 和 `--out` 原样重跑。JSONL 保存结果，旁边的 `.state/` 保存已受理任务的
`Location` 和待补取的结果。跨台账只复用可核实为同账号、同规范化表达式和同完整请求设置的结果。
原台账仍支持旧完成记录。旧 `.loc` 仅按 label 保存地址时，工具通过原始 Alpha 回执核验表达式和设置。

| 台账 `status` | 续跑处理 |
| --- | --- |
| `QUEUED` | 尚待发单，检查槽位、配额及已有的 `next_retry_at` 后再启动 |
| `BLOCKED` | 读取 `admission_path` 的 `blocking` / `diversity`；修正准入问题，不连打发单 |
| `PENDING` | 使用保存的任务地址轮询，或用已取得的 Alpha ID 补读指标，遵守已记录的 `Retry-After` |
| `UNKNOWN_SUBMISSION` | 保留待核对的提交，找到原始 POST 的 `Location` 后登记 |
| `UNVERIFIED_RESULT` | 保留待核实的结果，核对原始任务和表达式及设置 |

退出后，平台仍可能继续执行已受理的回测。查对应候选的最新台账行及 `.state/`，完成情况以逐项状态为准。
自动回收只查看可轮询且无人接管的任务，读到该任务的终态回执后才释放共享槽位。
即使 `.state/` 和共享预约丢失，同账号、同请求的 `UNKNOWN_SUBMISSION` / `UNVERIFIED_RESULT`
结果行仍会阻止重投。保留原始线索并核实原任务；缺文件不表示从未发出。
只有重试时间的旧 checkpoint 也不能覆盖台账中更新的未知提交证据。
从旧台账或 `.loc` 导入的未核验 URL，需核对 Alpha 的表达式和完整设置后才释放预约；
身份不匹配或指标读取尚未完成时仍保留。原任务明确失败且没有 Alpha ID 时，使用下述
`--confirm-original-failure` 路径完成核对与失败记录。
槽位恢复的 `age_diagnostics`、`age_min`、`overdue` 和 `past_hard_age` 仅用于诊断；
404 或超过 45/360 分钟都不构成释放证据。

#### 补登记原始 Location

```bash
python3 tools/pipeline/batch_quick.py arms.json --out ledgers/quick.jsonl \
    --recover-job JOB_KEY --recover-location 'ORIGINAL_BRAIN_LOCATION'
```

`JOB_KEY` 取结果行的 `simulation_job_key`，`ORIGINAL_BRAIN_LOCATION` 填那次 POST 响应的原始
`Location`，保留查询参数。地址必须指向一个具体的回测任务。命令用原账户读取该地址并登记，
随后用原回测命令续跑，核验 Alpha 的表达式和设置。缺少地址的旧 `TIMEOUT` 记录需要先找回原任务身份。

确认原任务已经失败且没有 Alpha ID 时，在同一条登记命令末尾加 `--confirm-original-failure`。
平台回执必须明确返回匹配的任务 ID 和失败终态，工具才会释放槽位。随后续跑会记录该失败，
再处理其余候选。

### Full 回测与生产相关检查

```bash
python3 tools/pipeline/pipeline_pc.py arms.json --out ledgers/full-pc.jsonl --concurrency 4 --pc-max-wait 300
```

使用同一槽位调度器，固定回测模式为 `FULL` 并关闭 `visualization`，回测各阶段预算为 600 秒。
先落账 Alpha ID 和指标，再由独立队列查询满足筛选条件的 Alpha 的生产相关性。`--pc-max-wait` 为逐条
检查的等待预算，默认 300 秒，设为 0 时只跑回测并取指标。

用相同 arms 和台账路径续跑。已核实的 Full 结果直接沿用，`check_pending` 从原 Alpha ID 继续查，
平台 `Retry-After` 会保存为 `next_pc_poll_at`。等待期超过本轮检查预算的候选让出 `--limit` 名额。
`REUSE_UNRESOLVED` 表示旧结果身份待核验，保留原 Alpha ID 供后续查询。

Full 遇到 `UNKNOWN_SUBMISSION` 时，用 Quick 的补登记命令配合原 Full 台账路径。传入同一候选的
label、表达式和完整设置，显式写入 `"simulationMode": "FULL"` 和 `"visualization": false`，再用 Full 命令续跑。

### 原生 Multi 回测

在 `simulate` 或 `probe` 上显式设置 `--multi-size`，每个父任务打包指定数量的 Alpha。
`--dry-run` 展开实际会发送的数组和单条请求。`simulate` 的预览在 `scheduling.multi_requests`，
`probe` 的预览在 `multi_requests`。完整批次或 checkpoint 保存打包设置，恢复时直接使用。

```bash
python3 research_cli.py simulate sample-batch.json --multi-size 4 --batch-size 2 --dry-run
python3 research_cli.py simulate sample-batch.json --multi-size 4 --batch-size 2 --checkpoint multi-run.json
python3 research_cli.py resume multi-run.json
python3 research_cli.py probe sample-batch.spec.json --multi-size 4 --batch-size 2 --dry-run
python3 research_cli.py probe sample-batch.spec.json --multi-size 4 --batch-size 2 --batch-path multi-probe.json
python3 research_cli.py probe --recover multi-probe.json
python3 research_cli.py probe --resume multi-probe.json
python3 research_cli.py probe --from-simulation PARENT_ID
```

BRAIN 要求 `MULTI_SIMULATION` 权限。同一父任务内的 Alpha 类型、标的类型、Region、
Delay 和 Language 必须一致。工具沿用 `probe` 的设置分组，末尾单独一条时发普通模拟。
父任务之间并发，组内子回测顺序运行。
[顾问 Multi 说明](https://platform.worldquantbrain.com/learn/documentation/consultant-information/multi-alpha-simulation)

| 参数和计数 | 原生 Multi 含义 |
| --- | --- |
| `--multi-size` | 每个父任务打包 2–10 条 |
| `--batch-size` | 同时占用的任务槽位，顾问文档的 Multi 父任务上限为 8 |
| 每日配额 | 每条成功子回测单独计 1 次 |

工具在发单前保存父任务和子配置，接受后记录父任务地址。恢复时从地址读取子任务，分别
记录成功、失败及待确认的结果。父任务报错并返回子列表时，已确认成功的子结果仍可入账。
检查点的父任务记录保存 `multi_terminal_evidence`，包括已核实的父子任务终态及可用的错误摘要。
父任务首臂保存平台确认受理、最近一次确认仍在进行、首次确认终态的本地 Unix 时间戳，字段为
`multi_parent_accepted_at`、`multi_last_pending_observed_at` 和 `multi_parent_terminal_observed_at`。
旧检查点缺少历史受理时间或已有终态的首次观测时间时，恢复后相应字段仍缺失。
缺少逐臂映射的整批失败使用 `multi_failure_attribution: "unattributed"`，表示执行失败尚未归因到单个研究臂。
任务身份不明时保留待核对状态。`probe --recover` 只读已登记的平台任务并补账。`probe --resume`
还可继续排队的回测。手里只有父任务 ID 时，用 `probe --from-simulation` 查看父任务和各子任务状态。
`--max-wait-seconds` 在原生 `simulate`、`resume` 和 `probe` 中按调用共享，包含父子任务查询。
[BRAIN 父子任务 API](https://platform.worldquantbrain.com/learn/documentation/brain-api/brain-api#simulations)

### 合并已有结果与读取实时检查

```bash
python3 research_cli.py compare sample-batch-a.json sample-batch-b.json
python3 research_cli.py compare --match "**/sample-batch*.json" --latest --sort none
python3 research_cli.py compare --match "sample-batch-a.json" --match "**/sample-batch-b*.json" --latest 2
python3 research_cli.py compare sample-batch.json --freeze choice.json --cost-bps 5 10 20 --summary
python3 research_cli.py compare --frozen --selection choice.json --summary
python3 research_cli.py compare sample-batch.json --summary --format markdown
python3 research_cli.py alpha check ALPHA_A ALPHA_B --workers 2 --max-wait 300
```

`compare` 可以省略 FILE，改用可重复的 `--match NAME_OR_GLOB`。模式相对研究目录解析：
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

* `parts_catalogue --seeds` —— 来自封闭族的种子会标 `[CLOSED: 理由]` 并排到最后，**不删**（藏起来正是它上次被推荐的原因）。
* `unit_report` —— kind 表里标封闭族，另外单独列出封闭族中的高分项，防止把局部得分误当成重新开放方向的证据。

文件缺失或损坏时两个工具都照常运行，只是什么都不标——研究文件不见了不该让工具停摆。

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
python research_cli.py propose SPEC.json
python research_cli.py wait --max-wait 30
python research_cli.py inbox
python research_cli.py inspect RUN_ID
python research_cli.py act RUN_ID hydrate-pnl --top 3
python research_cli.py act RUN_ID approve-full
python research_cli.py act RUN_ID describe --name "..." --category ANALYST --tags t1 --description "..."
python research_cli.py act RUN_ID hold
python research_cli.py alpha submit ALPHA_ID --yes
python research_cli.py breed RUN_ID --out offspring.spec.json --seed 17 --limit 4
python research_cli.py shelf list
python research_cli.py shelf plan
python research_cli.py migrate-workspace --dry-run
```

- **离线预检与指纹去重**：`propose` 在本地解析 FASTEXPR AST 或 Python `@alpha(data=[...])`、验证 `idea` 与设置键，并拦截与活跃运行完全一致的 `request_fingerprint`。
- **后台配额与熔断**：`AUTO_PREFLIGHT` 连续 3 次无进展且无 `Retry-After` 时自动切至 `GATE_PREFLIGHT_BLOCKED`；`AUTO_QUICK_SIM` 遵循 `quota_floor`，而 `AUTO_FULL_VALIDATE` 仅在平台配额完全耗尽（`blocked=true`）时暂停，并在校验通过后计算 5 / 10 / 20 bps 成本审计。
- **繁殖 (`breed`)**：从已完成运行 ID 或批次文件中的训练 Fitness 与随机种子各配对生成一个后代规格，保留来源谱系 `breeding_source`，可直接交给 `propose`。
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

SPC 平台提交通过独立的 `submit SPEC.json --yes` 入口，需要明确授权。成功会输出平台条目 ID。
本地校验失败、HTTP 拒绝或无法确认条目 ID 时退出非零。POST 结果不明会停止本批次，重试前先用
`recon` 核对提交列表。
