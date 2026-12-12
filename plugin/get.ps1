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
#
# Slow or filtered networks must not hang the installer:
#   * git fetch/clone are bounded; a failed fetch keeps the existing checkout
#     untouched (no reset --hard) and only warns;
#   * a failed clone falls back to a bounded codeload zip download;
#   * SEAMEM_OFFLINE=1 never touches the network and requires a checkout;
#   * SEAMEM_SKIP_UPDATE=1 keeps an existing checkout as-is.
#
# Environment:
#   SEAMEM_SRC                 checkout path (default $HOME\.seamem\src)
#   SEAMEM_REPO                git URL (default GitHub StaryMu/Seamem-Plugin)
#   SEAMEM_TARBALL_URL         zip archive override (default codeload main zip)
#   SEAMEM_OFFLINE=1           no network at all; reuse an existing checkout
#   SEAMEM_SKIP_UPDATE=1       do not fetch an existing checkout
#   SEAMEM_GIT_FETCH_TIMEOUT   seconds for git fetch (default 30)
#   SEAMEM_GIT_CLONE_TIMEOUT   seconds for git clone (default 120)
#   SEAMEM_DOWNLOAD_TIMEOUT    seconds for the archive download (default 180)
#   SEAMEM_INSTALL_UV=1        try the optional uv installer first (bounded)
# uv is optional; without it the installer uses Python 3.12+ and the venv's
# own pip.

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

function Test-Flag {
    param([string]$Value)
    if ([string]::IsNullOrEmpty($Value)) { return $false }
    return @('1', 'true', 'yes', 'on') -contains $Value.ToLowerInvariant()
}

function Get-PositiveInt {
    param([string]$Value, [int]$Default)
    $parsed = 0
    if ([int]::TryParse([string]$Value, [ref]$parsed) -and $parsed -gt 0) { return $parsed }
    return $Default
}

function Invoke-ProcessBounded {
    # Start a process, wait at most TimeoutSeconds, then kill it. Returns the
    # exit code, 124 on timeout, or 127 when the process could not start.
    param(
        [Parameter(Mandatory = $true)][string]$FilePath,
        [string[]]$Arguments = @(),
        [int]$TimeoutSeconds = 120
    )
    $quoted = @()
    foreach ($a in $Arguments) {
        if ($a -match '[\s"]') {
            $quoted += ('"' + ($a -replace '"', '\"') + '"')
        } else {
            $quoted += $a
        }
    }
    $startArgs = @{
        FilePath   = $FilePath
        NoNewWindow = $true
        PassThru   = $true
    }
    if ($quoted.Count -gt 0) { $startArgs['ArgumentList'] = ($quoted -join ' ') }
    try {
        $proc = Start-Process @startArgs
    } catch {
        Write-Warning "could not start ${FilePath}: $($_.Exception.Message)"
        return 127
    }
    if (-not $proc.WaitForExit($TimeoutSeconds * 1000)) {
        try { $proc.Kill() } catch { }
        return 124
    }
    return $proc.ExitCode
}

function Install-Archive {
    # Download a codeload zip and unpack its single top-level directory into
    # $Dest. Returns $true on success. The default Windows archive is a zip
    # because Expand-Archive needs no extra tar; a SEAMEM_TARBALL_URL override
    # must therefore also be a zip.
    param(
        [string]$Url,
        [string]$Dest,
        [int]$TimeoutSeconds = 180
    )
    $tmp = Join-Path ([System.IO.Path]::GetTempPath()) ('seamem-get-' + [Guid]::NewGuid().ToString('N'))
    New-Item -ItemType Directory -Force -Path $tmp | Out-Null
    try {
        $archive = Join-Path $tmp 'source.zip'
        Write-Host "downloading $Url (timeout ${TimeoutSeconds}s)"
        try {
            Invoke-WebRequest -Uri $Url -OutFile $archive -TimeoutSec $TimeoutSeconds -UseBasicParsing
        } catch {
            Write-Warning "download failed or timed out: $($_.Exception.Message)"
            return $false
        }
        $extract = Join-Path $tmp 'extract'
        try {
            Expand-Archive -LiteralPath $archive -DestinationPath $extract -Force
        } catch {
            Write-Warning "could not extract ${Url}: $($_.Exception.Message)"
            return $false
        }
        $top = Get-ChildItem -LiteralPath $extract -Directory | Select-Object -First 1
        if (-not $top -or -not (Test-Path -LiteralPath (Join-Path $top.FullName 'plugin\install.ps1'))) {
            Write-Warning "${Url} has no plugin\install.ps1 in its top-level directory"
            return $false
        }
        if (Test-Path -LiteralPath $Dest) {
            $existing = Get-ChildItem -LiteralPath $Dest -Force | Select-Object -First 1
            if (-not $existing) {
                Remove-Item -LiteralPath $Dest -Force
            } else {
                $backup = $Dest + '.bak.' + [DateTime]::UtcNow.ToString('yyyyMMddHHmmss')
                Write-Warning "$Dest exists but is not a SeaMem checkout; moving it to $backup"
                Move-Item -LiteralPath $Dest -Destination $backup
            }
        }
        $parent = Split-Path -Parent $Dest
        if ($parent -and -not (Test-Path -LiteralPath $parent)) {
            New-Item -ItemType Directory -Force -Path $parent | Out-Null
        }
        Move-Item -LiteralPath $top.FullName -Destination $Dest
        Write-Host "archive checkout extracted into $Dest"
        return $true
    } finally {
        Remove-Item -LiteralPath $tmp -Recurse -Force -ErrorAction SilentlyContinue
    }
}

function Invoke-GitBounded {
    param(
        [Parameter(Mandatory = $true)][string]$GitExe,
        [string[]]$Arguments,
        [int]$TimeoutSeconds
    )
    return Invoke-ProcessBounded -FilePath $GitExe -Arguments $Arguments -TimeoutSeconds $TimeoutSeconds
}

$Src = $env:SEAMEM_SRC
if (-not $Src) {
    $Src = Join-Path $HOME '.seamem\src'
}
$RepoUrl = $env:SEAMEM_REPO
if (-not $RepoUrl) {
    $RepoUrl = 'https://github.com/StaryMu/Seamem-Plugin.git'
}
$Offline = Test-Flag $env:SEAMEM_OFFLINE
$SkipUpdate = Test-Flag $env:SEAMEM_SKIP_UPDATE
$FetchTimeout = Get-PositiveInt $env:SEAMEM_GIT_FETCH_TIMEOUT 30
$CloneTimeout = Get-PositiveInt $env:SEAMEM_GIT_CLONE_TIMEOUT 120
$DownloadTimeout = Get-PositiveInt $env:SEAMEM_DOWNLOAD_TIMEOUT 180
$UvTimeout = Get-PositiveInt $env:SEAMEM_UV_DOWNLOAD_TIMEOUT 120

if ((Test-Flag $env:SEAMEM_INSTALL_UV) -and
        -not (Test-Path -LiteralPath (Join-Path $Src 'plugin\.venv\Scripts\python.exe')) -and
        -not (Get-Command uv -ErrorAction SilentlyContinue)) {
    Write-Host "installing uv from https://astral.sh/uv/ (optional, timeout ${UvTimeout}s)"
    try {
        Invoke-RestMethod -Uri 'https://astral.sh/uv/install.ps1' -TimeoutSec $UvTimeout | Invoke-Expression
    } catch {
        Write-Warning "uv install failed: $($_.Exception.Message)"
    }
    $env:Path = "$HOME\.local\bin;$HOME\.cargo\bin;$env:Path"
}

$git = Get-Command git -ErrorAction SilentlyContinue
$gitSource = $null
if ($git) { $gitSource = $git.Source }

if (Test-Path -LiteralPath (Join-Path $Src '.git')) {
    if (-not (Test-Path -LiteralPath (Join-Path $Src 'plugin\install.ps1'))) {
        [Console]::Error.WriteLine("error: $Src has a .git directory but is not a SeaMem checkout (missing plugin\install.ps1); set SEAMEM_SRC to a SeaMem checkout or move that repository aside")
        exit 1
    }
    if ($Offline) {
        Write-Host "offline: reusing the existing checkout at $Src without fetching"
    } elseif ($SkipUpdate) {
        Write-Host "skip-update: reusing the existing checkout at $Src without fetching"
    } elseif (-not $git) {
        Write-Warning 'git is not available; keeping the existing checkout unchanged'
    } else {
        Write-Host "updating the existing checkout at $Src (fetch timeout ${FetchTimeout}s)"
        $fetchCode = Invoke-GitBounded -GitExe $gitSource -Arguments @('-C', $Src, 'fetch', '--depth', '1', 'origin') -TimeoutSeconds $FetchTimeout
        if ($fetchCode -eq 0) {
            # A depth-1 clone's FETCH_HEAD has no shared ancestry, so
            # merge --ff-only aborts with "unrelated histories". Advance only a
            # clean checkout, exactly like get.sh; leave local edits alone.
            $dirty = @(& $gitSource -C $Src status --porcelain --untracked-files=no 2>$null)
            if ($LASTEXITCODE -ne 0) { $dirty = @('status-failed') }
            if ($dirty.Count -eq 0) {
                $resetCode = Invoke-GitBounded -GitExe $gitSource -Arguments @('-C', $Src, 'reset', '--hard', 'FETCH_HEAD') -TimeoutSeconds $FetchTimeout
                if ($resetCode -eq 0) {
                    Write-Host 'checkout updated to FETCH_HEAD'
                } else {
                    Write-Warning 'fetch succeeded but the checkout could not be updated; keeping it unchanged'
                }
            } else {
                Write-Warning 'checkout has local changes; not resetting it (set SEAMEM_SKIP_UPDATE=1 to skip the fetch)'
            }
        } else {
            Write-Warning "git fetch failed or timed out after ${FetchTimeout}s; continuing with the existing checkout unchanged"
        }
    }
} elseif (Test-Path -LiteralPath (Join-Path $Src 'plugin\install.ps1')) {
    Write-Warning "$Src has no git metadata (archive install); using it unchanged"
} elseif ($Offline) {
    [Console]::Error.WriteLine("error: SEAMEM_OFFLINE=1 but no SeaMem checkout exists at $Src")
    exit 1
} else {
    $Cloned = $false
    if ($git) {
        Write-Host "cloning $RepoUrl -> $Src (clone --depth 1, timeout ${CloneTimeout}s)"
        if (Test-Path -LiteralPath $Src) {
            $existing = Get-ChildItem -LiteralPath $Src -Force | Select-Object -First 1
            if (-not $existing) {
                Remove-Item -LiteralPath $Src -Force
            } else {
                $backup = $Src + '.bak.' + [DateTime]::UtcNow.ToString('yyyyMMddHHmmss')
                Write-Warning "$Src exists but is not a SeaMem checkout; moving it to $backup"
                Move-Item -LiteralPath $Src -Destination $backup
            }
        }
        $parent = Split-Path -Parent $Src
        if ($parent -and -not (Test-Path -LiteralPath $parent)) {
            New-Item -ItemType Directory -Force -Path $parent | Out-Null
        }
        $cloneCode = Invoke-GitBounded -GitExe $gitSource -Arguments @('clone', '--depth', '1', $RepoUrl, $Src) -TimeoutSeconds $CloneTimeout
        if ($cloneCode -eq 0) {
            Write-Host 'clone complete'
            $Cloned = $true
        } else {
            Write-Warning "git clone failed or timed out after ${CloneTimeout}s; trying the archive fallback"
            if (Test-Path -LiteralPath $Src) {
                Remove-Item -LiteralPath $Src -Recurse -Force -ErrorAction SilentlyContinue
            }
        }
    } else {
        Write-Warning 'git is not installed; using the archive fallback'
    }
    if (-not $Cloned) {
        $Urls = @()
        if ($env:SEAMEM_TARBALL_URL) {
            $Urls += $env:SEAMEM_TARBALL_URL
        } else {
            $Urls += 'https://codeload.github.com/StaryMu/Seamem-Plugin/zip/refs/heads/main'
            $Urls += 'https://api.github.com/repos/StaryMu/Seamem-Plugin/zipball/main'
        }
        $Expanded = $false
        foreach ($url in $Urls) {
            if (Install-Archive -Url $url -Dest $Src -TimeoutSeconds $DownloadTimeout) {
                $Expanded = $true
                break
            }
        }
        if (-not $Expanded) {
            [Console]::Error.WriteLine('error: could not download a usable SeaMem checkout; set SEAMEM_TARBALL_URL or clone manually')
            exit 1
        }
    }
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
