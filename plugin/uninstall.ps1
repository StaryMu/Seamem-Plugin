# SeaMem uninstaller for native Windows.
#
# Usage:
#   .\uninstall.ps1 [all|claude-code|codex|deepseek|dsh] [-DryRun] [-PurgeState]
#   .\uninstall.ps1 codex -DryRun
#   .\bin\seamem-run.cmd uninstall codex --dry-run
#
# It forwards to bin\seamem-run.cmd uninstall and therefore removes only items
# recorded in install-state.json; backups are kept unless -PurgeState is given.
# If PowerShell blocks scripts, run this file with:
#   powershell -ExecutionPolicy Bypass -File .\uninstall.ps1 codex

param(
    [string]$Harness = 'all',
    [switch]$DryRun,
    [switch]$PurgeState
)

$ErrorActionPreference = 'Stop'

# Forward extra flags verbatim; restore a double dash if PowerShell handed
# the long option to us as -dry-run instead of --dry-run.
$Rest = @()
foreach ($item in $args) {
    if ($item -match '^-[A-Za-z][A-Za-z0-9-]+$') {
        $Rest += '-' + $item
    } else {
        $Rest += $item
    }
}

$Allowed = @('all', 'claude-code', 'codex', 'deepseek', 'dsh')
if ($Allowed -notcontains $Harness) {
    [Console]::Error.WriteLine('usage: uninstall.ps1 [all|claude-code|codex|deepseek|dsh] [-DryRun] [-PurgeState]')
    exit 2
}

$Root = $PSScriptRoot
if (-not $Root) {
    $Root = Split-Path -Parent $MyInvocation.MyCommand.Path
}

$Launcher = Join-Path $Root 'bin\seamem-run.cmd'
if (-not (Test-Path -LiteralPath $Launcher)) {
    [Console]::Error.WriteLine("error: launcher not found: $Launcher")
    exit 1
}

$Forward = @('uninstall', $Harness)
if ($DryRun) { $Forward += '--dry-run' }
if ($PurgeState) { $Forward += '--purge-state' }
$Forward += $Rest

& $Launcher @Forward
exit $LASTEXITCODE
