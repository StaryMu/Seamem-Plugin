# SeaMem remote one-command installer for native Windows.
#
# Download and run:
#   Invoke-RestMethod 'https://raw.githubusercontent.com/StaryMu/Seamem-Plugin/main/plugin/get.ps1' -OutFile get.ps1
#   powershell -ExecutionPolicy Bypass -File .\get.ps1 [claude-code|codex|deepseek|dsh] [install flags]
#
# Or without saving the file:
#   powershell -ExecutionPolicy Bypass -Command "& ([scriptblock]::Create((Invoke-RestMethod 'https://raw.githubusercontent.com/StaryMu/Seamem-Plugin/main/plugin/get.ps1'))) codex --watch --apply"
#
# Execution policy: the spawned install.ps1 is started with
# -ExecutionPolicy Bypass, so only this get.ps1 needs an allowed policy (use
# the -ExecutionPolicy Bypass flag above, or
#   Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
# for the current session).
#
# Fetches the repository into $HOME\.seamem\src (override SEAMEM_SRC /
# SEAMEM_REPO), then runs plugin\install.ps1 with every argument forwarded.
# uv is optional; without it the installer uses Python 3.12+ and the venv's
# own pip. Set SEAMEM_INSTALL_UV=1 to try installing uv first.

param(
    [string]$Harness = 'claude-code'
)

$ErrorActionPreference = 'Stop'

# Forward install flags verbatim; restore a double dash if PowerShell handed
# the long option to us as -watch instead of --watch.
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
    [Console]::Error.WriteLine('usage: get.ps1 [claude-code|codex|deepseek|dsh] [install flags]')
    exit 2
}

$git = Get-Command git -ErrorAction SilentlyContinue
if (-not $git) {
    [Console]::Error.WriteLine('error: git is required')
    exit 1
}

$Src = $env:SEAMEM_SRC
if (-not $Src) {
    $Src = Join-Path $HOME '.seamem\src'
}

if ($env:SEAMEM_INSTALL_UV -eq '1' -and
        -not (Test-Path -LiteralPath (Join-Path $Src 'plugin\.venv\Scripts\python.exe')) -and
        -not (Get-Command uv -ErrorAction SilentlyContinue)) {
    Write-Host 'installing uv from https://astral.sh/uv/ (optional)'
    try {
        Invoke-RestMethod -Uri 'https://astral.sh/uv/install.ps1' | Invoke-Expression
    } catch {
        Write-Warning "uv install failed: $($_.Exception.Message)"
    }
    $env:Path = "$HOME\.local\bin;$HOME\.cargo\bin;$env:Path"
}

$RepoUrl = $env:SEAMEM_REPO
if (-not $RepoUrl) {
    $RepoUrl = 'https://github.com/StaryMu/Seamem-Plugin.git'
}

if (Test-Path -LiteralPath (Join-Path $Src '.git')) {
    Write-Host "updating $Src"
    & $git.Source -C $Src fetch --depth 1 origin
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    & $git.Source -C $Src reset --hard FETCH_HEAD
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
} else {
    Write-Host "fetching $RepoUrl -> $Src"
    $Parent = Split-Path -Parent $Src
    if ($Parent -and -not (Test-Path -LiteralPath $Parent)) {
        New-Item -ItemType Directory -Force -Path $Parent | Out-Null
    }
    & $git.Source clone --depth 1 $RepoUrl $Src
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

$Install = Join-Path $Src 'plugin\install.ps1'
if (-not (Test-Path -LiteralPath $Install)) {
    [Console]::Error.WriteLine("error: installer not found: $Install")
    exit 1
}

$Forward = @($Harness) + $Rest
$HostExe = (Get-Process -Id $PID).Path
if (-not $HostExe) { $HostExe = 'powershell.exe' }
& $HostExe -NoProfile -ExecutionPolicy Bypass -File $Install @Forward
exit $LASTEXITCODE
