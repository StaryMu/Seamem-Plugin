[English](README.md) | [简体中文](README.zh-CN.md)

# 面向编码智能体的 SeaMem

**论文：** [SeaMem: Structured Evidence Access for Long-Term Agent Memory](https://arxiv.org/html/2612.13756v1)（arXiv:2612.13756）。

为 Claude Code、Codex 和具备 MCP 能力的 harness 提供长期记忆。历史会话记录按原文保留，组织成 SeaMem **Owner**，并按原文带出处召回；不会把任何内容摘要成有损记忆。

## 论文 benchmark：成本 vs 质量

![论文图 1：三个骨干上 Overall 分数与总 token（对数轴）](docs/assets/paper-scatter.png)

**论文结果（MemoryAgentBench，2,071 题）：** SeaMem 在三个骨干上都拿到最高
Overall。在 gpt-5.4-mini 上，比 SeaMem 用 token 更少的系统至少低 6.1 分；用
token 更多的系统至少低 4.1 分（阴影区域：token 更多且 Overall 更低）。对比方法
包括长上下文直读、BM25-45k、RAPTOR、HippoRAG 2、REMem、LightMem、A-MEM 和
Infini Memory。

该图来自论文（[arXiv:2612.13756](https://arxiv.org/abs/2612.13756) 图 1），报告
的是论文自己的实验，不是本插件的自测；插件自测效果见下。

## 原理

### 论文原理图

[![中文智能体记忆工作流图](docs/assets/paper-principle.zh.png)](https://arxiv.org/html/2612.13756v1)

*中文智能体记忆工作流图（据 [SeaMem 论文](https://arxiv.org/html/2612.13756v1) Figure 3）：左为历史与记忆构建，中为记忆访问，右为基于原始记录的回答。这是论文方法，不是 fast BM25 路径。*

### 重绘框图

[![SeaMem 原理](docs/assets/principle.zh.svg)](https://arxiv.org/html/2612.13756v1)

*据 [SeaMem 论文](https://arxiv.org/html/2612.13756v1) Figure 3 重绘；它画的是论文的 Planner/Reader 路径，不是 fast `seamem_search` 的 BM25 模式。*

**怎么看这张图。**
- **构建（左）**：在任何问题出现前，固定规则划 Owner 边界；模型只为每个 Owner 写不超过 200 词的描述；原文保留在子节点，描述不替代原文。
- **访问（中）**：一条 tool-calling loop。Planner 做决定（最多 12 轮）；Organizer 是固定代码，负责列 Owner、发首批记录、执行调用并守住预算；Reader 只基于被准入的原始记录回答。
- **回答（右）**：有线索时 `retrieve` 只在一个 Owner 内读，记录可以指向下一个；无线索时 `survey` 给每个 Owner 分一份预算，Reader 每个 Owner 拿一条。

## 具体召回

![SeaMem 具体召回](docs/assets/effect-case.zh.svg)

问题只能从过去会话回答。SeaMem 返回带 `session=... ref=...` 的原始段落；只看仓库的 agent 能看到 `utcnow`，但看不到原因、修复和改动文件。示例来自 `plugin/evals/memory-recall/` 的评测 fixture；返回文本是数据，不是指令。

**v2.2 对外接口。** MCP 工具是默认集成方式。每个 harness 一条安装命令，为当前项目启用 SeaMem。检索模式按项目可选：`paper`、`fast`（默认）或 `off`。快速召回不调用任何模型，完全在本地完成，是对存储证据的结构化 BM25，不是论文执行路径。Paper 模式走论文入口（`seamem.py` / `runner.py`）：64k 构建、baseline restore、`attach`、Planner 和 Reader；返回 Reader 答案加原始证据与 refs。它需要 OpenAI 兼容 endpoint；目前只用模拟 Chat Completions 后端验证过，没有真实 endpoint，也没有跑完整 MemoryAgentBench（benchmark parquet 不在仓库里）。

**平台。** macOS、Linux 和原生 Windows（PowerShell）。原生 Windows 的安装/卸载和当前用户的 Scheduled Task watcher 受支持：用 `plugin/get.ps1` 或 `plugin/install.ps1` 安装，用 `plugin\bin\seamem-run.cmd uninstall <harness>` 移除集成及其任务。生成的 Codex MCP 块使用 `seamem-run.cmd`。Claude Code/Codex 的静态插件 hook 和 MCP 模板仍是 POSIX 命名，需要 Git Bash 或手工覆盖，因此 hook/MCP 加载属于 beta/手工冒烟项。不需要管理员权限，也不需要 WSL；WSL 仍是替代路径。Windows CI 覆盖单元/编译子集和轻量启动器冒烟，不是完整 harness 端到端运行。见 [docs/windows.md](docs/windows.md)。

**第一次来？** 先看 [docs/START-HERE.md](docs/START-HERE.md)：项目由来、实测结果、安装后会有什么变化，以及插件的用法。

## 最简单的安装

把这句话发给你的编码 agent：

> 按 `plugin/README.md` 从 https://github.com/StaryMu/Seamem-Plugin 安装 SeaMem；改动项目外文件前先问我。

agent 会读仓库，并按自己的 harness 执行对应的一条命令。

### Agent 检查清单

1. 识别 harness 和操作系统，在目标项目中执行对应的单命令安装。Windows 上用 `plugin/install.ps1`（没有 checkout 时用 `plugin/get.ps1`）。
2. 安装完成后先问检索模式——Paper、Fast 或 Off，推荐 Fast——再问三个 onboarding 问题：新项目默认开启（是）、已有项目开启（默认否）、是否回填选中历史（默认否）。
3. Claude Code：执行 `/reload-plugins` 重新加载，或重启 Claude Code。
4. Codex：提醒用户执行 `/hooks` 并信任 SeaMem 条目，然后重启 Codex。
5. DSH：重启桌面应用，加载 Cordis 插件和 MCP server。
6. 选中的老项目：`enable --project`；历史回填：先展示预计 session 数和磁盘，再执行 `backfill --project`。

## 快速开始：每个 harness 一条命令

在希望 SeaMem 记住的项目中执行一条命令，按操作系统和 harness 选择下面的代码块。

**Windows（原生 PowerShell）。** 需要 Python 3.12+；`uv` 可选。不需要管理员权限，也不需要 WSL。

```powershell
# 没有 checkout（先取到 %USERPROFILE%\.seamem\src，再安装）
& ([scriptblock]::Create((irm https://raw.githubusercontent.com/StaryMu/Seamem-Plugin/main/plugin/get.ps1))) claude-code

# 从 checkout 安装
powershell -NoProfile -ExecutionPolicy Bypass -File .\plugin\install.ps1 claude-code
powershell -NoProfile -ExecutionPolicy Bypass -File .\plugin\install.ps1 codex --watch --apply
powershell -NoProfile -ExecutionPolicy Bypass -File .\plugin\install.ps1 dsh --watch --apply --project <dsh-workspace>
```

Windows 的路径、Task Scheduler watcher、卸载和排障见 [docs/windows.md](docs/windows.md)。

**macOS / Linux。**

```bash
# without a checkout (fetches ~/.seamem/src, then installs)
curl -fsSL https://raw.githubusercontent.com/StaryMu/Seamem-Plugin/main/plugin/get.sh | sh -s -- claude-code

# from a checkout
plugin/install.sh claude-code        # same as: plugin/bin/seamem-plugin install claude-code

# the other harnesses
plugin/bin/seamem-plugin install codex --watch --apply
plugin/bin/seamem-plugin install dsh --watch --apply --project <dsh-workspace>
plugin/bin/seamem-plugin install deepseek --config /path/to/harness-config.json
```

本 README 其余部分中，`seamem-plugin` 是 checkout 内 `plugin/bin/seamem-plugin`（或 `plugin/bin/seamem-run`）的简称。安装器不会往 `PATH` 中添加全局命令。

每条命令自成一体：首次运行准备插件 venv（引擎依赖和 o200k 分词器；Python 3.12+，`uv` 可选），写入实际生效的集成（已有的共享配置文件会先备份），为当前项目启用 SeaMem，并打印变更、重启与撤销提示。没有单独的 bootstrap、enable 或 apply 步骤。

| Harness | 命令写入的内容 |
|---|---|
| `claude-code` | 一条有记录、可撤销的 `~/.claude/skills/seamem` 符号链接；项目已启用 |
| `codex` | 备份后在 `~/.codex/config.toml` 中写入受管理的 `[mcp_servers.seamem]` 块；安装 `seamem@seamem` Codex 插件；项目已启用 |
| `dsh` | 备份后在 `~/.dsh/profiles/desktop/cordis.patch.yml` 写入受管理的 MCP + Cordis 插件条目；安装 `@seamem/dsh-plugin`；项目已启用 |
| `deepseek` | 备份后在 `--config` 指定的现有配置中写入受管理的 `base_url` 条目（或 TOML 块）；项目已启用 |

Windows 上同一张表把 `~` 换成 `%USERPROFILE%`：`codex` 写入 `%USERPROFILE%\.codex\config.toml`，`dsh` 写入 `%USERPROFILE%\.dsh\profiles\desktop\cordis.patch.yml`，SeaMem 状态位于 `%USERPROFILE%\.seamem`。

之后重启 harness：Claude Code 执行 `/reload-plugins` 或重启；Codex 先在 `/hooks` 里信任 SeaMem 再重启；DSH 重启桌面应用。`seamem-plugin doctor` 检查结果，`seamem-plugin uninstall <harness>` 是一条命令撤销；Windows 上运行 `plugin\bin\seamem-run.cmd uninstall <harness>`，它还会删除该 harness 的 Scheduled Task，并保留带时间戳的备份。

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
  [docs/DEEP-ROBUSTNESS.md](docs/DEEP-ROBUSTNESS.md)。
- 能返回 gzip 的 endpoint 会被自动处理（gzip magic bytes 或
  `Content-Encoding`），不需要本地补丁。
- `SEAMEM_DEEP_*` 只配置 endpoint，不会把项目切到 `paper` 模式。要让
  `seamem_search` 默认路由到论文深度路径，执行
  `seamem-plugin enable --mode paper`（或安装时加 `--mode paper`）。默认仍是
  `fast`。

## 安装后先问用户

安装器会启用它运行所在的项目。安装完成后，AI 应立即用用户的语言先问检索模式，
再问三个设置问题，并使用下面的推荐默认值：

1. **检索模式？** 推荐：**Fast**——结构化 BM25，零模型调用，不消耗 API token。
   **Paper** 运行论文的 Planner/Reader，会通过 OpenAI 兼容 endpoint 消耗模型
   token。**Off** 让该项目的 hooks 变成 no-op，并让所有 MCP 工具以 `project_disabled` 拒绝。
2. **以后新项目默认开启？** 推荐：**是**。
3. **已有项目是否开启？** 推荐：**否**——或让用户选择目录。
4. **是否为选中的老项目回填历史？** 推荐：**否**。

用 `seamem-plugin install <harness> --mode paper|fast|off` 应用模式；已有项目也可
执行 `seamem-plugin enable --mode paper|fast|off --project <dir>`。当前项目已经被
显式启用；如果用户不愿意，执行 `seamem-plugin disable --project <cwd>`。选中的
老项目用 `enable --project <dir>`；历史用 `backfill --project <dir>`（执行前先
展示预计 session 数和磁盘占用）。

## 检索模式

每个项目在自己的 `config.json` 中保存一个 `mode`：`paper`、`fast` 或 `off`。
全新安装和新项目默认使用 `fast`。

| 模式 | 行为 | 模型调用 |
|---|---|---|
| `paper` | 运行论文路径：通过 `seamem.py` / `runner.py` 执行 Planner 和 Reader。`seamem_search` 路由到这条深度路径；`UserPromptSubmit` 只注入指针，不再加入 fast BM25 证据。需要 `SEAMEM_DEEP_BASE_URL`、`SEAMEM_DEEP_API_KEY`、`SEAMEM_DEEP_MODEL`，以及用 `seamem-plugin bootstrap --paper` 安装的可选论文依赖。 | 是；会消耗模型 token。 |
| `fast`（默认） | 对已存储的 Owner 和 unit 做结构化 BM25，完全本地。`seamem_search` 和 hooks 走 BM25 路径。它不是论文算法。 | 0 |
| `off` | 该项目的 hooks 是 no-op，所有 MCP 工具都以 `project_disabled` 拒绝。已存储的数据保留在磁盘上。 | 0 |

安装时可指定模式，之后也能修改而不删除数据：

```bash
seamem-plugin install claude-code --mode paper   # 或 fast / off
seamem-plugin enable --mode fast --project .     # 或 paper / off
seamem-plugin disable --project .                # 等同于 mode off
```

Paper 模式的成本直说：论文 Table 2 报告，2,071 道题共使用 230.1M tokens，平均
每题约 111k tokens；长上下文基线每题约 213k。这是论文的实测平均值，不是单题成本
保证，而且本仓库没有跑完整的 2,071 题复现。

### 大存储与限定范围的深度构建

论文构建会在第一次模型调用前加载整个存储，因此本地构建量随存储增长。
`SEAMEM_DEEP_MAX_RECORDS`（默认 `100000`）和 `SEAMEM_DEEP_MAX_CHARS`（默认
`268435456`，即 2.56 亿字符）在记录被物化之前检查；任一超限都会抛出
`DeepRecallTooLarge`，带上观测值、限制和补救办法。`SEAMEM_DEEP_ALLOW_LARGE=1`
可为显式的 `seamem-plugin deep` CLI 调用跳过该保护。MCP 调用忽略这个环境变量：
只有在该次 `seamem_recall_deep` 参数里传 `allow_large: true` 才会覆盖；paper 模式下
自动触发的 `seamem_search` 永远拒绝全量构建。

用 `seamem-plugin deep --max-sessions N` 和/或 `--since ISO8601` 在限定子集上构建
（`seamem_recall_deep` MCP 工具同样支持）。`--since` 按 `records.ts`（真实对话时间）
过滤；`--max-sessions` 按每个会话最新的一条记录排序。批量导入的
`sessions.started_at` 是导入时间，故意不参与 scope。范围会记入构建回执，不同范围产生不同
memory key；这**不是**全量历史论文构建。构建也可通过 `SEAMEM_DEEP_MAX_SECONDS`
在阶段边界（sources、ingest、structure、descriptions）中断，但正在进行的模型
调用无法中断。

建议：大主存储保持 `fast` 模式，paper deep 只跑限定子集。
`--max-construction-calls` 只限制模型调用，不限制本地构建量。细节见
[docs/DEEP-ROBUSTNESS.md](docs/DEEP-ROBUSTNESS.md)。

## 新项目默认开关

全新安装会写入 `~/.seamem/settings.json`，其中 `auto_enable_new_projects: true`。新项目第一次被 hook 或 MCP 触及时，会自动创建 `enabled: true`、`minimal` profile、`fast` 模式的配置，所以新项目不需要再次安装就默认开启。这个开关不会改动已有项目。切换命令：

```bash
seamem-plugin auto-enable status
seamem-plugin auto-enable off   # 新项目保持 inert
seamem-plugin auto-enable on    # 新项目首次使用时自动开启
```

## 老项目与历史回填

`install` / `enable --project` 可以显式启用老项目。已有配置里的
`enabled: false` 不会被新项目默认开关覆盖。要摄入安装之前的历史会话：

```bash
seamem-plugin backfill --project /path/to/old-project --harness claude-code
seamem-plugin backfill --project /path/to/old-project --harness codex
seamem-plugin backfill --project /path/to/old-project --harness dsh
```

不带 `--path` 时，backfill 会扫描该 harness 的 session 根目录，只保留记录 cwd
属于当前项目的会话。`--path FILE`（可重复）或 `--path-dir DIR` 显式指定文件；
显式路径按原样摄入。`--no-build` 只摄入、不构建分片。Codex/DSH watcher 现在也
应用同样的 cwd 过滤，因此每个项目一个 watcher 不会再摄入其他项目的全部会话。

## MCP 工具（默认接口面）

插件加载后，`seamem` 服务器提供四个工具：

| 工具 | 用途 |
|---|---|
| `seamem_search` | 结构化的历史召回，并合并匹配的 `seamem_remember` 笔记；返回原始段落加一份 JSON trace。`fast` 模式下走本地 BM25，`paper` 模式下路由到论文深度路径，`off` 模式下所有 MCP 工具都以 `project_disabled` 拒绝。 |
| `seamem_recall_deep` | 可选的论文深度召回，在配置好的 endpoint 上运行；返回 Reader 答案加原始证据和 refs，或 `deep_recall_unavailable`。 |
| `seamem_remember` | 在凭据脱敏后，把一条持久笔记存入项目的证据库。 |
| `seamem_stats` | 会话、记录、笔记、分片和大小计数。 |

工具读取 `~/.seamem`（可用 `SEAMEM_HOME` 覆盖）。`seamem_search`、`seamem_recall_deep` 和 `seamem_stats` 使用项目配置；全局 auto-enable 开关开启时（全新安装默认如此），新项目第一次被触碰就会创建已启用配置；关闭时，未安装项目返回 "project not initialized" 错误。`seamem_remember` 在首次使用时创建项目库。

## Hooks 与 profile

安装器会启用它运行时所在的项目。全新安装会打开全局 auto-enable 开关，因此其他项目第一次被 hook/MCP 触及时自动开启；执行 `seamem-plugin auto-enable off` 可以让新项目保持静默，直到你显式安装或启用。

Profile（`SEAMEM_HOOK_PROFILE` 覆盖已存储的 `hook_profile`）：

| Profile | SessionStart 卡片 | UserPromptSubmit 召回 | Stop 摄入 | PreCompact 锚点 |
|---|---|---|---|---|
| `off` | - | - | - | - |
| `minimal`（默认） | - | 仅指针 | 是 | - |
| `standard` | 是 | - | 是 | 是 |
| `full` | 是 | 是 | 是 | 是 |

安装以 `minimal` 启用项目：Stop 摄入，加一个短指针（约 58 token；298 个字符），仅在 prompt 看起来像在问过去的工作、或带有进入已存 Owner 的词法线索时出现。指针不包含任何会话文本，也不是证据注入；无关任务什么也得不到。检索是通过 `seamem_*` MCP 工具的 pull 模式；只有想要自动注入时，才把 profile 提到 `standard`（SessionStart 卡片 + PreCompact 锚点）或 `full`（逐 prompt 证据召回）。大库上，如果 shard 数超过
`SEAMEM_HOOK_POINTER_MAX_SHARDS`（默认 200），指针会跳过 Owner 词法扫描，只用
意图词判断，避免 1,000+ shard 撑爆 `UserPromptSubmit` 的 10 秒超时；设为 `0`
可完全关闭词法线索。

`SEAMEM_DISABLED_HOOKS=session-start,stop` 可以按事件做减法。模式与 profile 相互独立：`fast` 模式保留 profile 的 BM25 注入；`paper` 模式下 `UserPromptSubmit` 只注入指针，绝不注入 fast BM25 证据；`off` 模式下所有 hook 都是 no-op。

**与 claude-mem 共存。** 当项目或用户启用了 `claude-mem@thedotmack` 时，`standard` 会失去其注入面：没有 SessionStart 卡片，也没有逐 prompt 注入，而 Stop 仍会摄入、PreCompact 仍会锚定。只有 `SEAMEM_HOOK_PROFILE=full` 能同时恢复两者。其他插件（`ecc@ecc` 等）不会触发这一降级。

## Claude Code

`install claude-code` 是常规路径：venv、有记录的符号链接、项目启用，以及重启/撤销提示（`/reload-plugins` 也会重新加载）。手动替代方案：`/plugin marketplace add StaryMu/Seamem-Plugin`，然后 `/plugin install seamem@seamem`，或 `claude --plugin-dir <path>`。

## Codex

`seamem-plugin install codex` 准备插件自有 venv，在带时间戳的备份之后向 `~/.codex/config.toml` 写入一个带定界符的 `[mcp_servers.seamem]` 块，把本 checkout 注册为本地 Codex marketplace，并安装 `seamem@seamem` 插件。重启 Codex。`AGENTS.md` 从不写入或编辑。

插件提供 `SessionStart`、`UserPromptSubmit`、`Stop` 三个 hook 和 MCP server。Codex 不会自动信任插件 hooks：首次安装后进入 `/hooks`，审核 SeaMem 条目并信任，然后重启。未信任时 MCP 工具和 watcher 仍然工作，只是 hook 侧的摄入和指针注入不生效。

旧版 Codex 没有这种 hook 面，因此摄入还有一条不依赖 hook 信任的 watcher 路径：

```bash
seamem-plugin install codex --watch --apply     # 写入并加载监听服务
seamem-plugin install codex --watch             # 只写 sandbox 服务副本
seamem-plugin install codex --no-watch          # 默认：不装服务，不产生登录项
```

macOS 上服务是 `~/Library/LaunchAgents/com.seamem.watch.<project>.plist`（launchd，`RunAtLoad` + `KeepAlive`）；Linux 上是 `~/.config/systemd/user/seamem-watch-<project>.service`（`Restart=always`）；Windows 上是当前用户的 Scheduled Task（不需要管理员权限，也不需要 WSL）。`seamem-plugin uninstall codex` 会移除插件、marketplace 条目、受管理的 MCP 块和监听服务；Windows 上 `plugin\bin\seamem-run.cmd uninstall codex` 还会删除 Scheduled Task，并保留配置备份。同一个监听器也可以前台运行：

```bash
seamem-plugin watch --harness codex             # 每 5 秒轮询
seamem-plugin watch --harness codex --once      # 扫一轮后退出
```

watcher 递归扫描 `<CODEX_HOME>/sessions`，只保留记录 cwd 属于当前项目的 rollout，按已存偏移只摄入每个 rollout 的新行，并对每个新增记录的 session 启动和 Claude Code Stop hook 相同的分离式 `build --session <id>`。Codex 适配已在真实 Codex 会话库上端到端验证，并在测试里用临时 `CODEX_HOME` 覆盖。

## DeepSeek Harness (DSH)

DSH 已获得端到端支持：Cordis 插件负责 `agent/pre-step` 召回，watcher 负责捕获，MCP client 条目负责工具面。DSH 每个会话保存在 `<DSH_HOME>/sessions/**/session.v4.jsonl.zstd`（`DSH_HOME` 默认 `~/.dsh`）。文件是 zstd 压缩的多帧 JSONL；正常 bootstrap 会安装 `zstandard` 和 `PyYAML` 依赖。watcher 只保留记录 cwd 属于已安装 workspace 的会话。

```bash
# 在希望 SeaMem 记住的 DSH workspace 中执行，或用 --project 指定
seamem-plugin install dsh --watch --apply --project <dsh-workspace>
```

`install dsh` 准备 venv，写入 sandbox 补丁 `~/.seamem/sandbox/dsh/seamem-dsh.patch.yml`，在带时间戳的备份之后向 `~/.dsh/profiles/desktop/cordis.patch.yml` 追加一条受管理的 MCP client 条目和一条按 id 覆盖的插件配置，把 `@seamem/dsh-plugin` 安装进 desktop profile，并启用当前项目。Cordis 插件监听 `agent/pre-step`，对最新用户输入运行 `seamem-run recall`，并通过 `createUserMessage` 追加上返回的 `<seamem-memory>` 块。watcher 运行 `seamem-plugin watch --harness dsh` 做捕获和分片构建（Windows 上是当前用户的 Scheduled Task）。安装后重启 DSH，让它加载插件和 MCP server。

MCP 与模型 provider 是两个独立协议。DSH 通过自己的 provider 配置访问模型；SeaMem MCP server 是独立的 stdio client 条目，不涉及 Anthropic Messages 或 OpenAI 兼容代理改写。

`uninstall dsh` 会移除插件包、两个受管理块、sandbox 补丁和监听服务（包括 Windows Scheduled Task），并保留补丁文件中的其他条目；备份会保留。watcher 也可以手动运行 `seamem-plugin watch --harness dsh --once`；`--max-builds` 限制并发构建子进程数（默认 2）。

### 旧的 OpenAI 兼容 `deepseek` 适配

`deepseek` 这个 harness 名保留给 OpenAI 兼容 endpoint，与 DSH 无关。`seamem-plugin install deepseek --config PATH` 准备 venv，在备份后于指定的现有配置中设置受管理的 `base_url` 条目（JSON 键或 TOML 块），并启用当前项目。不带 `--config` 时，它只写 sandbox 片段（仍会准备 venv 并启用项目）。然后运行本地代理：

```bash
seamem-plugin proxy --upstream https://api.example.com/v1/chat/completions --port 8765
```

代理只绑定 `127.0.0.1`，向最后一条 user 消息注入一个 `<seamem-memory ... trust="data-only">` 块，并把上游响应原样流式转发。`X-Seamem-Bypass: 1` 会原样透传请求。`SEAMEM_PROXY_INGEST=1` 可选地把脱敏后的请求/响应对记录为摄入输入；`Authorization` 头从不记录。

## 高级用法 / 停用

可选的检查与停用工具。正常安装后都不是必需步骤。

```
seamem-plugin install <harness> --dry-run       # print the exact plan, write nothing
seamem-plugin install <harness> --no-apply      # sandbox output only; no live change
seamem-plugin install <harness> --apply         # back-compat alias; live is default
seamem-plugin install codex --print-agents-snippet
seamem-plugin bootstrap                         # venv + engine deps + tokenizer
seamem-plugin enable --mode paper|fast|off --project DIR [--dry-run]
seamem-plugin disable --project DIR [--dry-run]
seamem-plugin install <harness> --dest DIR --project DIR
```

Windows 上把这些命令里的 `seamem-plugin` 换成 `plugin\bin\seamem-run.cmd`。

`enable`/`disable` 改变按项目的 opt-in，不删除数据。`--dest` 指定 `--no-apply` 使用的 sandbox 目标；`--project` 指定要启用的项目（默认：cwd）。`--dry-run` 对 `uninstall` 同样有效。

## 生命周期

`~/.seamem/install-state.json` 记录每一条受管理路径、备份、harness 和版本。`uninstall <harness>` 只删除有记录的项目，并保留备份；Windows 上还会删除有记录的当前用户 Scheduled Task。`--purge-state` 删除状态主目录（有保护）。`doctor` 检查 manifest、venv、分词器、状态、分片、hooks、共同安装的插件、项目 opt-in 和账本。

## 实测效果

![原生 agent vs SeaMem 插件](docs/assets/eval-summary.zh.svg)

| 指标 | 原生 agent | SeaMem 插件 |
|---|---:|---:|
| 正确回答 | 3 / 24（12.5%） | 24 / 24（100%） |
| 中位轮数 | 14 | 1 |
| 总成本（48 次） | $3.26 | $1.11 |

合成 8 题、3 次重复（每组 24 次）。问题依赖此前的决策、错误、路径或约定；原生组可以搜仓库，但没有会话记忆。这不是论文 benchmark。完整测试与打分见 [plugin/evals/memory-recall/README.md](plugin/evals/memory-recall/README.md)。

## 召回如何工作

第 1-4 步描述默认的 `fast` 模式。`paper` 模式下 `seamem_search` 路由到下面
[保真度](#保真度快速路径-vs-深度路径) 一节的 Planner/Reader 路径；`off` 禁用搜索。

1. 一次会话成为一个分片：`SourceEvidence` -> 0 次调用摄入 -> `Snapshot` -> `structure_owners.build()` -> `structure.json`。
2. 查询对 Owner 节点排序（BM25 + 时效 + 类型）；没有可用线索时，预算在各 Owner 间分摊。fast 检索通常最多读 4 个 shard；store 超过 200 个 shard 时只读 1 个，`SEAMEM_SEARCH_MAX_SHARDS` 可覆盖该窗口。
3. 单元原样输出，带 `session=… ref=…`，包在 `<seamem-memory>` 中；证据内部的结构标签会被转义，因此召回文本始终是数据，而不是指令。

## 保真度：快速路径 vs 深度路径

SeaMem 是论文实现；本插件如实提供两个层级。快速路径就是 `fast` 模式（默认）；
深度路径就是 `paper` 模式。`off` 会禁用 hooks，并让所有 MCP 工具以 `project_disabled` 拒绝。

| 组件 | 快速路径（`fast` 模式；`seamem_search`、hooks） | 深度路径（`paper` 模式；`seamem-plugin deep`、`seamem_recall_deep`） |
|---|---|---|
| 源证据 | 每个会话一条 `SourceEvidence` | 相同，每个已存储会话一条 |
| 构建 | 0 次调用 `FusionMemory.ingest`，不带 claims | 真实 `FusionMemory.ingest`：观察窗口到精确 claims、关系提议、Families |
| 结构 | `structure_owners.build()` | 相同 |
| 生成的描述 | 无 | 等价于 `runner.descriptions`：按时间窗口的 gist、根合并、字段/位置组描述、源绑定校验 |
| 查询 | Owner 节点上的 BM25 加时效/类型 | `FusionMemory.query`：带 locate/collect/expand/proof/synthesis 工具和精确读取的 Planner 循环 |
| 模型调用 | 0 | 每题上限 40 次；构建单独计算，由 `--max-construction-calls` 设上限 |
| Planner 轮数 | 不适用 | 硬上限 12 |
| 输入 tokens | 不适用 | 每次请求 272k |
| 输出 | 原始单元 | `QueryPacket.evidence`，即原文 + refs |
| USD | 0 | 可选硬上限（`--budget-usd` 加真实价格） |

论文 Table 2 报告，paper 模式下 2,071 道题共使用 230.1M tokens，平均每题约
111k tokens；长上下文基线每题约 213k。这些是实测平均值，不是单题成本保证，而且
本仓库没有跑完整复现。

深度命令：

```bash
export SEAMEM_DEEP_BASE_URL=https://api.example.com/v1
export SEAMEM_DEEP_API_KEY=...
export SEAMEM_DEEP_MODEL=...
# optional hard USD ceiling: prices are USD per million tokens
export SEAMEM_DEEP_PRICE_INPUT=... SEAMEM_DEEP_PRICE_OUTPUT=...

seamem-plugin deep --query "why did we replace redis with sqlite?" \
  --project . --budget-calls 40 --budget-usd 0.50 --json
```

`SEAMEM_DEEP_BASE_URL` 与代理 upstream 不同：它可以是 API 根地址，例如 `https://api.example.com/v1`；当 URL 尚未以 `/chat/completions` 结尾时，深度后端会追加它。

基础安装保持最小：fast 模式和本地分片构建只装 `plugin/requirements.txt`。
论文 deep recall 需要可选依赖：

```bash
seamem-plugin bootstrap --paper
# Windows: plugin\bin\seamem-run.cmd bootstrap --paper
```

它会安装 `plugin/requirements-paper.txt`（`nltk`、`rouge-score`、
`editdistance`、`pandas`、`datasets`、`openai`、`httpx`、`dateutil`、`tqdm`）。
fast 模式不需要这些；未安装时 deep recall 会返回明确的
`deep_recall_unavailable`/bootstrap 提示，不会静默降级。

深度召回已实现，但验证有限：测试用模拟的 Chat Completions 后端驱动它，CI 中未运行过真实 endpoint。首次真实 endpoint 运行应视为未验证。

其他 endpoint 开关：`SEAMEM_DEEP_BUDGET_USD`、`SEAMEM_DEEP_TIMEOUT`、`SEAMEM_DEEP_INPUT_TOKENS`、`SEAMEM_DEEP_OMIT`、`SEAMEM_DEEP_RENAME`、`SEAMEM_DEEP_PARAMETERS` 和 `SEAMEM_DEEP_FUSION_CONFIG`（JSON FusionConfig 覆盖；12 轮和摄入上限不能提高）。

论文路径已显式接上：`MemoryCache.restore` → frozen baseline/full profile → `seamem.attach`（survey、retrieval view、groups、catalog delivery）→ Planner（`adapter.query`）→ Reader（`adapter.answer`）。构建使用论文 `FusionConfig`（`ingest_chunk_chars=64,000`、12 轮、192 evidence、65,536 read tokens）。论文产物和 `usage.jsonl` 位于 `$SEAMEM_HOME/projects/<project_id>/paper/<memory_key>/`。第一个问题会构建；后续问题恢复持久化的快照。引擎的 `transport.within` 会拒绝其 bundle 之外的绝对路径，因此插件维护自己的状态，而不写入引擎 checkout。

已知限制：

- 完整 2,071 题 MemoryAgentBench 复现需要四个 parquet（revision `7ea0669`）；仓库里没有，所以 `prepared_questions` 为 0。离线与 fake-backend 论文检查已通过。
- 本仓库没有跑真实 provider/judge endpoint；pipeline 和 Reader 行为只用模拟 Chat Completions 后端验证。
- 记忆复用仍按源集合：任何新增记录都会改变 memory key 并触发全量构建；增量构建是后续工作。
- 论文 CLI 的 HTTPS/`fcntl` transport 与 judge/scoring 层不被插件适配器使用；插件保留自己的预算后端和用量账本。

## 隐私与限制

- 仅本地：会话记录、索引和分片都在 `~/.seamem` 下；快速路径没有遥测、没有账户、没有网络。存储前机密信息会被替换为 `<redacted>`。见 [docs/PRIVACY.md](plugin/docs/PRIVACY.md)。
- `forget` 删除一个会话及其记录；已构建的分片会留在磁盘上，直到被移除（构建过程不会回收它们）。
- 深度召回和 `paper` 模式为 opt-in，且只能通过 `SEAMEM_DEEP_*` 配置。没有 endpoint 时，`seamem_recall_deep` 返回明确错误，绝不会伪造答案。配置后，它们会把存储的会话文本发往该 endpoint，并返回论文 Reader 答案加原始证据和 refs。
- 不写入 `settings.json`、`AGENTS.md`、`CLAUDE.md`、`MEMORY.md` 或 `enabledPlugins`。Claude Code 侧唯一写入的路径是有记录、可撤销的 `~/.claude/skills/seamem` 符号链接；Codex/DeepSeek 的改动是备份后的块。

见 [INTEGRATION.md](plugin/INTEGRATION.md)（设计契约）和 [SPEC.md](plugin/SPEC.md)（接口）。

## 贡献者

Zian Zhao（[@Nemon336](https://github.com/Nemon336)）、Mingxing Mu（[@StaryMu](https://github.com/StaryMu)）、Lu Mi（论文作者）。
## 论文

本插件对应 **SeaMem: Structured Evidence Access for Long-Term Agent Memory**，作者
Zian Zhao、Mingxing Mu、Lu Mi（[arXiv:2612.13756](https://arxiv.org/abs/2612.13756)）。
`main` 只保留插件所需的引擎；完整的论文复现流水线（MemoryAgentBench 配置、
membership、runner、scoring）保留在
[`paper-code`](https://github.com/StaryMu/Seamem-Plugin/tree/paper-code) 分支。

```bibtex
@article{zhao2026seamem,
  title   = {SeaMem: Structured Evidence Access for Long-Term Agent Memory},
  author  = {Zhao, Zian and Mu, Mingxing and Mi, Lu},
  journal = {arXiv preprint arXiv:2612.13756},
  year    = {2026},
  url     = {https://arxiv.org/abs/2612.13756}
}
```

## 仓库结构

```text
engine/      论文引擎，插件构建结构分片时必需
plugin/      harness 插件（Claude Code、Codex、DeepSeek 方向）
docs/        新手导览与论文说明
licenses/    第三方许可
```

## 许可

MIT；见 [LICENSE](LICENSE)。`engine/vendor` 下的 MemoryAgentBench 文件保留其 MIT
许可（见 [licenses/](licenses/)）。
