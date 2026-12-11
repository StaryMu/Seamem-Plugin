[English](windows.md) | [简体中文](windows.zh-CN.md)

# 原生 Windows 上的 SeaMem

SeaMem v2 在 Windows 上用 PowerShell 原生安装和卸载，不再依赖 POSIX 启动器；
WSL 仍可用，但不再是必需路径。

**验证状态。** CI（`.github/workflows/ci.yml` 的 `windows` job）会在
`windows-latest` 上用 Python 3.12 安装 `plugin/requirements.txt`、运行
`compileall`、Windows 安全的单元子集，以及一个轻量原生冒烟（启动器存在性、
PowerShell 语法解析、venv/Task Scheduler 布局）。这不是运行时验证：完整的
Windows 手工冒烟（真实 harness 安装、hook/MCP 加载、hook 信任、Task Scheduler
watcher、卸载）目前还没有记录。仅 POSIX 的测试（install、lifecycle、service、
package smoke）仍只在 Ubuntu/macOS job 运行。

**Beta 限制：hook/MCP 模板。** 静态 Claude Code hook 和 MCP 模板仍然写着 POSIX
启动器（`.../bin/seamem-run`）；原生 Windows 依赖 `.cmd`/shell 解析这些条目。CI
刻意不在 Windows 上断言这些模板路径。hook/MCP 加载和第一次原生 Windows 安装请按
beta/手工冒烟对待，并保留安装器打印的备份路径。

## 要求

- Windows 10 或 11（64 位）。CI 在 `windows-latest` 上运行。
- PowerShell 5.1 或更新版本（PowerShell 7 也可以）。
- `PATH` 上有 Python 3.12+（64 位）。用 `python --version` 或
  `py -3.12 --version` 检查。`uv` 可选：可用时安装器可能使用它；否则用
  `python -m venv` 创建 `plugin\.venv`，再用 venv 自带的 pip 安装。
- 远程一行安装需要 `PATH` 上有 `git`。
- 不需要管理员权限、不需要 Windows 服务账户、不需要 WSL。watcher 是当前用户的
  Task Scheduler 任务。

## 一条命令安装

在希望 SeaMem 记住的项目中执行。

### 没有 checkout（推荐）

PowerShell 先把仓库取到 `%USERPROFILE%\.seamem\src`，再运行 checkout 内的安装器。
第一个参数是 harness，后面的参数原样转发给安装器。

```powershell
# Claude Code
& ([scriptblock]::Create((irm https://raw.githubusercontent.com/StaryMu/Seamem-Plugin/main/plugin/get.ps1))) claude-code

# Codex，同时注册当前用户的 Task Scheduler watcher
& ([scriptblock]::Create((irm https://raw.githubusercontent.com/StaryMu/Seamem-Plugin/main/plugin/get.ps1))) codex --watch --apply

# DSH，为指定 workspace 注册 watcher
& ([scriptblock]::Create((irm https://raw.githubusercontent.com/StaryMu/Seamem-Plugin/main/plugin/get.ps1))) dsh --watch --apply --project <dsh-workspace>
```

### 从 checkout 安装

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\plugin\install.ps1 claude-code
powershell -NoProfile -ExecutionPolicy Bypass -File .\plugin\install.ps1 codex --watch --apply
powershell -NoProfile -ExecutionPolicy Bypass -File .\plugin\install.ps1 dsh --watch --apply --project <dsh-workspace>
```

如果执行策略已经允许本地脚本，`.\plugin\install.ps1 codex --watch --apply`
等价。

每条命令都会准备插件 venv（引擎依赖和 o200k 分词器）、在带时间戳的备份之后写入
实际生效的集成、启用当前项目，并打印变更路径和重启提示。没有单独的 bootstrap、
enable 或 apply 步骤。

## 写入了哪些路径

| Harness | Windows 路径 / 变更 |
|---|---|
| `claude-code` | 有记录、可撤销的 skill 条目 `%USERPROFILE%\.claude\skills\seamem`；项目已启用 |
| `codex` | 备份后在 `%USERPROFILE%\.codex\config.toml` 写入受管理的 `[mcp_servers.seamem]` 块；安装 `seamem@seamem` Codex 插件；项目已启用 |
| `dsh` | 备份后在 `%USERPROFILE%\.dsh\profiles\desktop\cordis.patch.yml` 写入受管理的 MCP + Cordis 插件条目；安装 `@seamem/dsh-plugin`；项目已启用 |
| SeaMem 状态 | `%USERPROFILE%\.seamem`（可用 `SEAMEM_HOME` 覆盖） |
| 远程 checkout | `%USERPROFILE%\.seamem\src`（可用 `SEAMEM_SRC` 覆盖） |

安装器不会往 `PATH` 添加全局命令。Windows 入口是
`plugin\bin\seamem-run.cmd`，接受与 `plugin/bin/seamem-plugin` 相同的子命令
（`doctor`、`enable`、`backfill`、`watch`、`uninstall` 等）。

## Watcher：当前用户的 Task Scheduler

`--watch --apply` 会为每个项目注册一个当前用户下的 Scheduled Task。任务在登录时
启动，运行 `plugin\bin\seamem-run.cmd watch --harness codex`（或
`--harness dsh`），轮询 harness 的会话目录、增量摄入并构建分片。不需要管理员权限、
服务账户或 WSL。`--watch` 不加 `--apply` 时只写服务定义的 sandbox 副本。安装器会
打印确切的任务名（`seamem-watch-<project-id>`）。

## 安装后：先问用户

用用户的语言问三个 onboarding 问题，推荐默认值如下：

1. **以后新项目默认开启？** 推荐：**是**。
2. **已有项目是否开启？** 推荐：**否**。
3. **是否为选中的老项目回填历史？** 推荐：**否**。

然后给出对应 harness 的重启或信任步骤：

- **Claude Code：** 执行 `/reload-plugins`，或重启 Claude Code。
- **Codex：** 执行一次 `/hooks`，信任 SeaMem 条目，再重启 Codex。未信任时 MCP
  工具和 watcher 仍然工作，只是 hook 侧的摄入和指针注入不生效。
- **DSH：** 重启桌面应用，让它加载 Cordis 插件和 MCP server。

## 检查安装

```powershell
& "$env:USERPROFILE\.seamem\src\plugin\bin\seamem-run.cmd" doctor --harness codex
```

从 checkout 安装时，把 `%USERPROFILE%\.seamem\src` 换成 checkout 路径。

## 卸载

原生 Windows 卸载与 macOS/Linux 使用同一份账本：SeaMem 只删除自己记录过的路径，
删除该 harness 的当前用户 Scheduled Task，并保留带时间戳的备份。

```powershell
# 远程安装：checkout 位于 %USERPROFILE%\.seamem\src
& "$env:USERPROFILE\.seamem\src\plugin\bin\seamem-run.cmd" uninstall codex
& "$env:USERPROFILE\.seamem\src\plugin\bin\seamem-run.cmd" uninstall dsh
& "$env:USERPROFILE\.seamem\src\plugin\bin\seamem-run.cmd" uninstall claude-code

# 从 checkout 安装
.\plugin\bin\seamem-run.cmd uninstall codex
```

`plugin\uninstall.ps1 <harness>` 是同一条命令的薄封装，额外提供 `-DryRun` 和
`-PurgeState`。

| 命令 | 删除 | 保留 |
|---|---|---|
| `seamem-run.cmd uninstall codex` | 受管理的 Codex MCP 块、`seamem@seamem` 插件/marketplace 条目、Codex Scheduled Task | 带时间戳的配置备份、`%USERPROFILE%\.seamem` |
| `seamem-run.cmd uninstall dsh` | 受管理的 DSH MCP 和 Cordis 条目、`@seamem/dsh-plugin`、DSH Scheduled Task | 带时间戳的补丁备份、`%USERPROFILE%\.seamem` |
| `seamem-run.cmd uninstall claude-code` | 有记录的 Claude Code skill 条目 | `%USERPROFILE%\.seamem` |

`--dry-run` 只打印确切的卸载计划，不做任何修改。`--purge-state` 是另一个有保护的
显式选项，会删除状态主目录；除非用户也想删掉已存记忆，否则不要使用。

## 排障

### “cannot be loaded because running scripts is disabled on this system”

Windows PowerShell 在默认执行策略下会拦截 `.ps1` 文件。安装时用一次性的进程级
绕过：

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\plugin\install.ps1 codex --watch --apply
```

也可以只对当前用户放开本地脚本：

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

不要为了 SeaMem 修改机器级策略。远程的
`& ([scriptblock]::Create((irm ...)))` 形式不是 `.ps1` 文件，不受脚本执行策略
拦截。

### 找不到 Python 或版本不对

安装器要求 Python 3.12 或更新版本。

```powershell
python --version
py -3.12 --version
```

两者都失败时，从 <https://www.python.org/downloads/windows/> 安装 64 位
Python 3.12+，勾选 “Add python.exe to PATH”，然后新开终端。如果 `python`
打开的是 Microsoft Store，改用 `py -3.12`，或安装 python.org 的版本。`uv`
可选：存在时安装器可能使用它，否则回退到 `python -m venv`。

### 安装器无法创建 venv

确认当前用户对 `%USERPROFILE%\.seamem` 和 checkout 有写权限。阻止
`python -m venv` 的公司策略通常会在安装器输出里显示失败的命令；请修策略，
不要用管理员权限运行安装器。

## WSL 备选方案

WSL 仍然受支持。在 WSL 内按 Linux 的 POSIX 路径操作：

```bash
curl -fsSL https://raw.githubusercontent.com/StaryMu/Seamem-Plugin/main/plugin/get.sh | sh -s -- codex --watch --apply
```

v2 的默认路径是原生 Windows；WSL 不再是必需的。

## 另见

- [仓库 README](../README.zh-CN.md)
- [插件 README](../plugin/README.zh-CN.md)
- [START-HERE](START-HERE.zh-CN.md)
