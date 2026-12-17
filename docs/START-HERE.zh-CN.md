[English](START-HERE.md) | [简体中文](START-HERE.zh-CN.md)

# 从这里开始

本仓库有两层。`engine/` 是论文引擎，保留在这里是因为插件要在它之上构建。完整的论文复现流水线（MemoryAgentBench 配置、membership、runner、scoring）保留在 `paper-code` 分支。`plugin/` 是面向 Claude Code、Codex 及其他具备 MCP 能力的智能体的独立 harness 集成。它是本仓库新增的部分，不属于论文贡献，论文也没有评测它。想在编码智能体里用记忆，直接看第 4 节；想了解思路与证据，读第 1 到第 3 节。

## 1. 创新从哪里来

### 问题

编码智能体每次会话都从零开始。人工维护的记忆文件（`CLAUDE.md`、`AGENTS.md`、`MEMORY.md`）保存的是人决定留下的规则；它们不保存试过什么、为什么做出某个决定、哪个文件改过。这些历史留在会话记录里，但下一次会话无法检索它，而对仓库做 grep 也找不回一段从未写入仓库的对话。对旧会话做摘要是有损的：摘要可能丢掉精确的报错串、被否掉的备选方案，或让某个决定成立的那一行源码。

### SeaMem 论文做了什么

论文按原文保留历史，并让对历史的访问结构化。

- 证据保持为源文本，不被改写成摘要。
- 证据被组织成 **Owner**，即渐进披露的本地读取范围。**Families** 跨 Owner 范围连接相关证据，使一个被激活的组可以一起读取。
- 构建、查询时访问和作答是分离的角色。**Planner** 跨 Owner 追踪线索；当问题不携带可用线索时，**结构化读取** 让每个 Owner 分得一份预算。
- Reader 始终收到原始源文本。生成的描述只用于路由，从不作为答案。

论文题为 **SeaMem: Structured Evidence Access for Long-Term Agent Memory**，作者为 Zian Zhao、Mingxing Mu 和 Lu Mi：[arXiv:2612.13756](https://arxiv.org/abs/2612.13756)，同时也是 ACL Rolling Review（ARR）投稿。引用细节见 [PAPERS.md](PAPERS.md)。

### 本仓库新增了什么

论文代码在 MemoryAgentBench 上构建和查询记忆。它不会把自己安装进 harness，也不会决定 harness 何时该看到记忆。新增的一层是 `plugin/`：

- 一个面向 Claude Code 的插件外壳（hooks、MCP server、`recall` skill、一条命令的安装器），以及面向 Claude Code、Codex、DeepSeek 和 DeepSeek Harness (DSH) 的薄适配器；每个适配器只写入有记录、可撤销的集成；
- 四个 MCP 工具作为默认接口面：`seamem_search`、`seamem_recall_deep`、`seamem_remember`、`seamem_stats`；
- 带 profile 的可选 hooks（`off`、`minimal`、`standard`、`full`）、按项目的 opt-in，以及所有未安装项目中的静默行为；
- 三种按项目可选的检索模式：`paper`（论文 Planner/Reader 路径）、`fast`（默认；本地结构化 BM25）和 `off`（hooks 为 no-op，所有 MCP 工具都以 `project_disabled` 拒绝）；
- 一条 0 次模型调用的快速路径：会话摄入、不带 claims 的 0 次调用 `FusionMemory.ingest`、`structure_owners.build()`，然后在 Owner 节点上跑带时效和类型权重的 BM25；
- 一条可选的深度路径，运行引擎真实的构建流程与 Planner，带硬上限（每题 40 次调用、12 轮 Planner、272k 输入 tokens）和可选的美元上限；
- `plugin/evals/memory-recall/` 中的评测夹具和打分器。

### 上游 vs 新增

| 区域 | 论文代码，上游 | 本仓库新增 |
|---|---|---|
| SeaMem 引擎 | `engine/` | 未改动，保留在 `main` 供插件使用 |
| 论文复现流水线 | `paper-code` 分支（`configs/`、`data/membership.json`、根 `tests/`、`runner.py`、`scoring.py`、`prepare_mab.py`） | 不在 `main` |
| Harness 集成 | 无 | `plugin/src/seamem_plugin/`、hooks、MCP、安装器、CLI |
| 集成评测 | 无 | `plugin/evals/memory-recall/` |
| 新增文档 | 无 | `docs/START-HERE.md`、`docs/PAPERS.md` |
| 第三方代码 | `engine/vendor/mab*`（MIT，见 `licenses/`） | 非本项目所有 |

由此有两条限制。`fast` 模式不是论文的完整流水线：它跳过了生成的描述、Families 和 Planner。`paper` 模式确实运行真实的构建与 Planner，并返回 Reader 答案加原始证据与 refs，但它只在模拟的 Chat Completions 后端上测试过。本仓库没有验证过真实 endpoint，也没有跑完整 MemoryAgentBench 复现。

## 2. 结果有多好

下面只有实测数字。没有一个是排行榜成绩，任何数字都不应脱离方法与注意事项引用。

### 工程检查

本次 checkout 中的插件测试套件于 2026-12-12 运行了 376 个测试，跳过 11 个，结果为 `OK`。跳过是显式的 opt-in 或环境条件跳过，不是静默通过。

- `plugin/tests/test_package_smoke.py` 启动真实的启动器 `plugin/bin/seamem-run mcp`，检查 MCP 握手、四个工具名和 JSON manifest。
- `plugin/tests/test_integration.py` 驱动会话摄入、分片构建和结构化召回，然后断言返回了原句、且没有返回思考文本。渲染测试断言 `session=... ref=...` 头。
- 安装器测试在临时的 `HOME` 和 `SEAMEM_HOME` 中运行，网络 bootstrap 被 mock。它们断言每条计划路径都留在临时目录树内、卸载只删除有记录的项、Codex 配置和 DSH YAML 补丁恢复到原始字节。DSH 监听与安装测试在临时 `DSH_HOME` 中使用合成的 zstd 会话。真实的网络 bootstrap 未被执行。
- CI 安装固定版本的引擎依赖；若引擎集成测试被跳过，CI 会失败。

### 记忆夹具

`plugin/evals/memory-recall/` 有三个合成编码会话和八个问题。项目源码不包含答案；只有会话记录里有。三个会话分别覆盖一次缓存决策（redis 换 sqlite）、一个 8 小时时区 bug，以及一次被否掉的 asyncio 重写。只有全部预期词都出现、且答案没有拒绝回忆时，一个问题才算内容正确。

干净的 3 次重复运行使用 8 个问题、2 个实验组和 3 次重复，共 48 次运行。两个实验组都限制为 Read、Grep 和 Glob；Bash 尝试被阻止。运行使用 Claude Code 2.1.289，`--model opus --effort max`，对一个本地 OpenAI 兼容网关。CLI 报告的是 `claude-opus-5-5`，但中继实际服务的是 `deepseek-flash`；这些不是 Claude 模型的数字。

| 指标 | 原生 Claude Code | 插件 `full` |
|---|---|---|
| 内容正确的回答 | 3 / 24（每次重复 1 / 8） | 24 / 24（每次重复 8 / 8） |
| 拒答 | 21 / 24 | 0 / 24 |
| 带严格来源引用的回答 | 0 / 24 | 4 / 24 |
| 每题中位轮数 | 14 | 1 |
| 每题平均输出 tokens | 5,600 | 1,298 |
| 每次 prompt 注入的证据 | 0 | 1,847 个字符 |
| 整次运行总成本 | $3.26 | $1.11 |

原生组在所有重复中唯一成功的是 q3，即可用代码回答的对照组。原生组在三次重复中都拒答了 q1、q2、q4、q5、q6、q7 和 q8。插件全部答出，但严格引用的比例低于内容正确率：答案常常转述证据，而不是重复 ref。

更早的一次单次运行测得原生 2/8、`full` 8/8（29 轮）、默认 `minimal` profile 8/8（约 63 轮，0 证据注入，因为智能体按需调用了 `seamem_search`）。这些应视为预试数据；3 次重复的表更稳定，重复间的方差是真实存在的。

### 负对照：鹈鹕

鹈鹕 SVG 的 prompt 不依赖任何历史会话，因此记忆不可能改善它。两个实验组都画出了 SVG。启用相关性闸门时，hook 注入 0 个字符；闸门前的副本注入了 1,847 个字符的无关历史。输出 token 数主要由 SVG 长度决定，不是衡量注入成本的可靠指标。有用的信号是注入字符数：无关任务什么也得不到。这项测的是生成，不是记忆。

### 注意事项

- 单一模型、单一 harness 版本。不要跨模型比较。
- 夹具是合成的、很短，而且是在已知问题的情况下编写的。
- q3 是可用代码回答的对照组，不是记忆问题。
- q4 可以凭已有知识猜到；q5 的预期文件名存在于工作区中；q8 的预期答案是宽松的 "4" 子串。用拒答闸门和对全部 48 个答案的人工审计来排除假阳性。
- 在某些探索性运行中，q5 也许可以靠阅读夹具文件答出，尽管干净运行中原生组拒答了它。
- 干净运行对两个实验组都禁用了 Bash；更早的探索性运行允许原生组使用 Bash。
- `minimal` 和 `full` 的单次运行数字是预试数据，不是重复运行。
- 未做显著性检验，样本量很小。

## 3. 安装插件后有什么变化

安装会以 `minimal` profile 启用当前项目，并打开全局 auto-enable 开关；新项目第一次被 hook/MCP 触及时自动开启。执行 `seamem-plugin auto-enable off` 可以让新项目保持静默，直到显式安装或启用。

### 检索模式

v2.2 增加三种可选模式，按项目保存在 `config.json` 的 `mode` 中。全新安装和
新项目默认使用 `fast`。

| 模式 | 运行什么 | 模型调用 |
|---|---|---|
| `paper` | 论文 Planner/Reader 路径（`seamem.py` / `runner.py`）。`seamem_search` 路由到这里；`UserPromptSubmit` 只注入指针。需要 `SEAMEM_DEEP_*` 和 `bootstrap --paper`。 | 是 |
| `fast`（默认） | 对已存储的 Owner 和 unit 做本地结构化 BM25；下面 profile 表描述的就是它。 | 0 |
| `off` | 该项目的 hooks 是 no-op，所有 MCP 工具都以 `project_disabled` 拒绝。 | 0 |

```bash
seamem-plugin install claude-code --mode paper   # 或 fast / off
seamem-plugin enable --mode fast --project .     # 或 paper / off
seamem-plugin disable --project .                # 等同于 mode off
```

论文 Table 2 中，paper 模式 2,071 道题共使用 230.1M tokens（平均每题约
111k）；长上下文基线每题约 213k。这些是实测平均值，不是单题成本保证。

| Profile | SessionStart 卡片 | 逐 prompt | Stop 摄入 | PreCompact 锚点 |
|---|---|---|---|---|
| `off` | 无 | 无 | 无 | 无 |
| `minimal`（默认） | 无 | 仅指针 | 是 | 无 |
| `standard` | 是 | 无 | 是 | 是 |
| `full` | 是 | 证据 | 是 | 是 |

在 `minimal` 下，Stop hook 摄入会话；只有当 prompt 看起来像在问过去的工作、或带有进入已存 Owner 的词法线索时，才会出现一个短指针（约 58 token、298 个字符）。指针不包含会话文本，也不是证据注入。当智能体判断问题需要历史时，会用 `seamem_search` 拉取证据。无关任务什么也得不到。

在 `full` 下，会注入 SessionStart 卡片和逐 prompt 证据。与 `minimal` 相比，预期轮数更少、输入 tokens 更多。当 prompt 既无线索也无记忆意图时，相关性闸门仍会抑制注入。

具体的前后对比：

- q1，"why did we replace redis with sqlite"：原生组拒答，说 "no record, I won't invent one"；插件答出了三个原因。
- q6，"why not asyncio"：在更早的单次运行中，原生组耗尽 11 轮；换成更锐化的指针后，默认 `minimal` profile 在调用 `seamem_search` 之后 5 轮答出；在 `full` 证据注入下，同一问题在干净运行中 1 轮答出。

可逆性是设计的一部分。`seamem-plugin uninstall <harness>` 只删除账本中有记录的项，并保留备份。测试断言 Codex 配置和 DSH YAML 补丁恢复到原始字节、Claude Code skill 符号链接被移除、`AGENTS.md` 从不被写入。不写入 `settings.json`、`CLAUDE.md`、`MEMORY.md` 或 `enabledPlugins`。

插件不是摘要器。它返回带 `session=... ref=...` 出处的原文，记忆不相关时什么也不返回。它不编造记忆；`paper` 模式返回 Reader 答案加原始证据与 refs，且只基于被准入的记录。

## 4. 我该怎么用

### 要求

- `PATH` 上的 Python 3.12+，以及用于远程一行命令的 `git`。`uv` 是可选的：有 uv 时安装器执行 `uv python install 3.12` 和 `uv venv`；没有 uv 时用 `python3 -m venv` 创建 `plugin/.venv`，再用 venv 自带的 pip 安装。两种方式都把依赖装进 `plugin/.venv`，不使用全局 Python 包。设置 `SEAMEM_INSTALL_UV=1` 会优先尝试 uv。
- macOS、Linux 或原生 Windows（PowerShell）。Windows 上用 `plugin/get.ps1` 或 `plugin/install.ps1`；启动器是 `plugin\bin\seamem-run.cmd`，监听服务是当前用户的 Scheduled Task。不需要管理员权限，也不需要 WSL；WSL 仍是替代路径。CI 在 `windows-latest` 上运行 Windows 安全的单元子集和 `compileall`；Windows 手工冒烟（包括从 POSIX 命名的模板加载 hook/MCP）尚未执行。见 [windows.md](windows.md)。
- `paper` 模式和 deep recall 有可选依赖：执行 `seamem-plugin bootstrap --paper` 安装 `plugin/requirements-paper.txt`；`fast` 模式不需要。
- 首次运行会下载引擎依赖和 `o200k` 分词器。之后快速路径完全本地。深度召回和代理是 opt-in，需要一个 OpenAI 兼容 endpoint。

### 每个 harness 一条命令

在希望 SeaMem 记住的项目中执行命令。发布仓库是 `StaryMu/Seamem-Plugin`；fork 的用户应在 manifest 和 `plugin/get.sh` / `plugin/get.ps1` 中替换它。

**Windows（原生 PowerShell）。** 需要 Python 3.12+；`uv` 可选。

```powershell
# 没有 checkout：先取到 %USERPROFILE%\.seamem\src，再安装
& ([scriptblock]::Create((irm https://raw.githubusercontent.com/StaryMu/Seamem-Plugin/main/plugin/get.ps1))) claude-code

# 从 checkout 安装
powershell -NoProfile -ExecutionPolicy Bypass -File .\plugin\install.ps1 claude-code
powershell -NoProfile -ExecutionPolicy Bypass -File .\plugin\install.ps1 codex --watch --apply
powershell -NoProfile -ExecutionPolicy Bypass -File .\plugin\install.ps1 dsh --watch --apply --project <dsh-workspace>
```

**macOS / Linux。**

```bash
# without a checkout: fetch into ~/.seamem/src, then install
curl -fsSL https://raw.githubusercontent.com/StaryMu/Seamem-Plugin/main/plugin/get.sh | sh -s -- claude-code

# from a checkout
plugin/install.sh claude-code        # or: plugin/bin/seamem-plugin install claude-code
plugin/bin/seamem-plugin install codex
plugin/bin/seamem-plugin install codex --watch --apply   # Codex full-auto ingest
plugin/bin/seamem-plugin install deepseek --config /path/to/harness-config.json
plugin/bin/seamem-plugin install dsh --watch --apply --project <dsh-workspace>
```

下文的 `seamem-plugin` 是 checkout 内 `plugin/bin/seamem-plugin` 的简称。安装器不会往 `PATH` 中添加全局命令。

| Harness | 命令写入的内容 |
|---|---|
| `claude-code` | 一条有记录、可撤销的 `~/.claude/skills/seamem` 符号链接；项目已启用 |
| `codex` | 备份后在 `~/.codex/config.toml` 中写入受管理的 `[mcp_servers.seamem]` 块；安装 `seamem@seamem` Codex 插件；项目已启用。加 `--watch --apply` 可安装 launchd/systemd（Windows 上为当前用户的 Scheduled Task）摄入服务 |
| `deepseek` | 备份后在 `--config` 指定的配置中写入受管理的 `base_url` 条目（或 TOML 块）；项目已启用 |
| `dsh` | 备份后在 `~/.dsh/profiles/desktop/cordis.patch.yml` 中写入受管理的 MCP 和 Cordis 插件条目；安装 `@seamem/dsh-plugin`；项目已启用。加 `--watch --apply` 可安装 launchd/systemd（Windows 上为当前用户的 Scheduled Task）摄入服务 |

之后重启 harness：Claude Code 执行 `/reload-plugins`（或重启）；Codex 先在 `/hooks` 里信任 SeaMem 再重启；DSH 重启桌面应用。Codex 0.131+ 提供插件 hooks：`install codex` 还会安装 `seamem@seamem` 插件，通过 `SessionStart`、`UserPromptSubmit`、`Stop` 做指针注入和结束时摄入。Codex 不会自动信任插件 hooks，首次进入 `/hooks` 信任 SeaMem。watcher 仍是不依赖信任、兼容旧版 Codex 的路径：`install codex --watch --apply` 会写入并加载 macOS 的 `com.seamem.watch.<project>.plist`、Linux 的 `seamem-watch-<project>.service`，或 Windows 上当前用户的 Scheduled Task，运行 `seamem-plugin watch --harness codex`，轮询 `~/.codex/sessions`，自动增量摄入并构建分片。`install codex --watch` 只写服务的 sandbox 副本；普通 `install codex` 不装服务。`uninstall codex` 会移除插件、marketplace 条目、受管理 MCP 块和服务；Windows 上 `plugin\bin\seamem-run.cmd uninstall codex` 还会删除 Scheduled Task 并保留配置备份。

`install dsh --watch --apply --project <dsh-workspace>` 会把 `@seamem/dsh-plugin` 安装进 desktop profile，并写入受管理的 MCP 与 Cordis 插件条目。插件监听 `agent/pre-step`，运行 `seamem-run recall`，并通过 `createUserMessage` 追加 `<seamem-memory>` 块；watcher（与 Codex 同形，哈希按 harness 区分；Windows 上是当前用户的 Scheduled Task）轮询 `<DSH_HOME>/sessions/**/session.v4.jsonl.zstd` 做捕获。`--max-builds` 限制并发构建数（默认 2）。MCP 与 DSH 的模型 provider 是两个独立协议，不需要改写代理。安装后重启 DSH。

### 安装性能 / 慢网络（A100）

- 安装后用 `seamem-plugin doctor`（或 `doctor --json`）验证。它是只读检查，约
  0.06 秒，不会运行 deep recall。不要把 `seamem-plugin deep` 当作安装冒烟测试。
- `plugin/get.sh` 给每一步网络操作设了上限：`SEAMEM_GIT_FETCH_TIMEOUT`（30 秒）、
  `SEAMEM_GIT_CLONE_TIMEOUT`（120 秒）、`SEAMEM_DOWNLOAD_TIMEOUT`（180 秒）。fetch
  失败会保留现有 checkout 不变；clone 失败会回退到 tarball。
- 离线或已预取：`SEAMEM_OFFLINE=1` 复用现有 `$SEAMEM_SRC`，不做 checkout 网络访问；
  `SEAMEM_SKIP_UPDATE=1` 跳过 fetch；`SEAMEM_SRC` / `SEAMEM_REPO` /
  `SEAMEM_TARBALL_URL` 可覆盖 checkout 路径、git 源和归档源。
- `SEAMEM_BOOTSTRAP_TIMEOUT` 覆盖每个 bootstrap 阶段的超时（默认：venv 300 秒、
  pip 600 秒、tokenizer 60 秒）。已有 venv 且 base imports 可用时跳过 pip；
  tokenizer 缓存命中时跳过下载；paper extras 已安装时跳过 paper pip。tokenizer
  网络失败只是警告，不会让安装失败。
- Windows 的 `plugin/get.ps1` 行为一致。它的归档回退是 zip，因此在 Windows 上
  覆盖 `SEAMEM_TARBALL_URL` 时必须也是 zip。
- Deep 路径：`SEAMEM_DEEP_MAX_SECONDS` 是软截止时间，只在阶段之间检查，无法中断
  正在进行的 HTTP 调用；`SEAMEM_DEEP_SCHEMA_RETRIES` 默认 2；构建默认 128 次调用，
  输入 token 的默认值和硬上限均为 272000。完整细节见
  [docs/DEEP-ROBUSTNESS.md](DEEP-ROBUSTNESS.md)。
- 能返回 gzip 的 endpoint 会被自动处理（gzip magic bytes 或
  `Content-Encoding`），不需要本地补丁。
- `SEAMEM_DEEP_*` 只配置 endpoint，不会把项目切到 `paper` 模式。要让
  `seamem_search` 默认路由到论文深度路径，执行
  `seamem-plugin enable --mode paper`（或安装时加 `--mode paper`）。默认仍是
  `fast`。

### 工具与生命周期

| 工具 | 用途 |
|---|---|
| `seamem_search` | 结构化的历史召回；返回原始段落加一份 JSON trace。`fast` 模式下走本地 BM25，0 次模型调用；`paper` 模式下路由到论文深度路径；`off` 模式下所有 MCP 工具都以 `project_disabled` 拒绝。 |
| `seamem_recall_deep` | 可选的 Planner 深度召回，在配置好的 endpoint 上运行；返回证据和 refs，或 `deep_recall_unavailable`。 |
| `seamem_remember` | 在凭据脱敏后，把一条持久笔记存入项目的证据库。 |
| `seamem_stats` | 会话、记录、笔记、分片和大小计数。 |

`seamem-plugin doctor [--harness dsh]` 检查安装并报告 DSH 补丁路径。`seamem-plugin uninstall <harness>` 是一条命令撤销，同时会停止并删除该 harness 的监听服务（包括 Windows Scheduled Task），并保留备份；Windows 上运行 `plugin\bin\seamem-run.cmd uninstall <harness>`。`seamem-plugin install <harness> --dry-run` 打印确切计划，不写任何东西。

深度召回和 `paper` 模式只能通过 `SEAMEM_DEEP_BASE_URL`、`SEAMEM_DEEP_API_KEY` 和 `SEAMEM_DEEP_MODEL` 配置，可加预算参数（`--budget-calls`、`--budget-usd`）。它们只在模拟后端上测试过。没有 endpoint 时 `seamem_recall_deep` 返回明确错误，绝不伪造答案。

### 隐私

会话记录、索引和分片位于 `~/.seamem`（可用 `SEAMEM_HOME` 覆盖）。存储前机密信息会被替换为 `<redacted>`。没有遥测、没有账户，快速路径没有网络。深度召回和代理会把存储的会话文本发往你配置的 endpoint，且仅在你运行它们时。见 [plugin/docs/PRIVACY.md](../plugin/docs/PRIVACY.md)。

### 五分钟导览

- `plugin/` 是实际交付的部分：`src/seamem_plugin/`（hooks、MCP、recall、安装器）、`hooks/hooks.json`、`.mcp.json`、`bin/`、`install.sh`、`get.sh` 和 `tests/`。
- `engine/` 是论文引擎。MemoryAgentBench 的构建与查询脚本在 `paper-code` 分支。
- `plugin/evals/memory-recall/` 是夹具、A/B 运行器和打分器。
- `docs/` 包含本页和 [PAPERS.md](PAPERS.md)。

接下来读：[plugin/README.md](../plugin/README.md) 了解完整接口面，[plugin/INTEGRATION.md](../plugin/INTEGRATION.md) 了解设计契约，[plugin/evals/memory-recall/README.md](../plugin/evals/memory-recall/README.md) 了解夹具及其限制。
