# SeaMem one-command installer for native Windows (PowerShell 5.1+ or 7+).
#
# Usage:
#   powershell -ExecutionPolicy Bypass -File .\install.ps1 [claude-code|codex|deepseek|dsh] [install flags]
#   .\install.ps1 codex --watch --apply
#   .\install.ps1 deepseek --config C:\path\to\config.json
#
# Execution policy: if PowerShell blocks scripts, allow them for this process
# only with:
#   Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
# or start PowerShell with -ExecutionPolicy Bypass as shown above.
#
# Python 3.12+ is the only required runtime. The script prefers an existing
# <plugin>\.venv\Scripts\python.exe, then `py -3.12` (or `py -3`), then any
# `python` 3.12+, and exports SEAMEM_PYTHON so the venv bootstrap reuses the
# same interpreter. uv is optional: set SEAMEM_INSTALL_UV=1 to try the official
# uv installer first; if that fails the Python 3.12+ path is used anyway.
#
# Uninstall (removes only recorded install items and keeps backups):
#   .\bin\seamem-run.cmd uninstall codex
#   .\uninstall.ps1 codex                 # same, with -DryRun / -PurgeState
#   .\uninstall.ps1 all -DryRun

param(
    [string]$Harness = 'claude-code'
)

$ErrorActionPreference = 'Stop'

# Forward install flags verbatim. If PowerShell passed a long option as
# -watch, restore the double dash the CLI expects (--watch); already-correct
# --watch/--apply tokens are left alone.
$Rest = @()
foreach ($item in $args) {
    if ($item -match '^-[A-Za-z][A-Za-z0-9-]+$') {
        $Rest += '-' + $item
    } else {
        $Rest += $item
    }
}

$Allowed = @('claude-code', 'codex', 'deepseek', 'dsh')
if ($Allowed -notcontains $Harness) {
    [Console]::Error.WriteLine('usage: install.ps1 [claude-code|codex|deepseek|dsh] [install flags]')
    exit 2
}

$Root = $PSScriptRoot
if (-not $Root) {
    $Root = Split-Path -Parent $MyInvocation.MyCommand.Path
}
$VenvPython = Join-Path $Root '.venv\Scripts\python.exe'

function Try-InstallUv {
    if ($env:SEAMEM_INSTALL_UV -ne '1') { return }
    if (Test-Path -LiteralPath $VenvPython) { return }
    if (Get-Command uv -ErrorAction SilentlyContinue) { return }
    $uvTimeout = 0
    if (-not [int]::TryParse([string]$env:SEAMEM_UV_DOWNLOAD_TIMEOUT, [ref]$uvTimeout) -or $uvTimeout -le 0) {
        $uvTimeout = 120
    }
    Write-Host "installing uv from https://astral.sh/uv/ (optional, timeout ${uvTimeout}s)"
    try {
        Invoke-RestMethod -Uri 'https://astral.sh/uv/install.ps1' -TimeoutSec $uvTimeout | Invoke-Expression
    } catch {
        Write-Warning "uv install failed: $($_.Exception.Message)"
    }
    $env:Path = "$HOME\.local\bin;$HOME\.cargo\bin;$env:Path"
}

function Resolve-Python {
    if ($env:SEAMEM_PYTHON) { return $env:SEAMEM_PYTHON }
    if (Test-Path -LiteralPath $VenvPython) { return $VenvPython }

    $py = Get-Command py -ErrorAction SilentlyContinue
    if ($py) {
        foreach ($tag in @('-3.12', '-3')) {
            $probeExit = 1
            $output = $null
            try {
                $output = & $py.Source $tag -c "import sys; print(sys.executable)" 2>$null
                $probeExit = $LASTEXITCODE
            } catch {
                $probeExit = 1
            }
            if ($probeExit -eq 0 -and $output) {
                $env:SEAMEM_PYTHON = ([string]$output).Trim()
                return $env:SEAMEM_PYTHON
            }
        }
    }

    $python = Get-Command python -ErrorAction SilentlyContinue
    if ($python) {
        $probeExit = 1
        try {
            & $python.Source -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 12) else 1)" 2>$null
            $probeExit = $LASTEXITCODE
        } catch {
            $probeExit = 1
        }
        if ($probeExit -eq 0) {
            $env:SEAMEM_PYTHON = $python.Source
            return $env:SEAMEM_PYTHON
        }
    }
    return $null
}

Try-InstallUv
$Python = Resolve-Python
if (-not $Python) {
    [Console]::Error.WriteLine('error: SeaMem needs Python 3.12+; neither py -3.12 nor python 3.12+ was found.')
    [Console]::Error.WriteLine('install it from https://www.python.org/downloads/ (tick "Add python.exe to PATH"), then rerun.')
    exit 127
}

$Launcher = Join-Path $Root 'bin\seamem-run.cmd'
if (-not (Test-Path -LiteralPath $Launcher)) {
    [Console]::Error.WriteLine("error: launcher not found: $Launcher")
    exit 1
}

$Forward = @('install', $Harness) + $Rest
& $Launcher @Forward
exit $LASTEXITCODE
