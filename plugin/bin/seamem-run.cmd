@echo off
rem SeaMem launcher for native Windows (CMD or PowerShell).
rem Prefer <plugin>\.venv\Scripts\python.exe, then py -3.12 (or py -3) and
rem python, and forward every argument to bin\seamem-plugin. Works for every
rem subcommand: install, uninstall, hook, mcp, build, ingest, recall, proxy.
rem Exit codes are preserved.
setlocal EnableExtensions
set "BIN_DIR=%~dp0"
for %%I in ("%BIN_DIR%..") do set "ROOT=%%~fI"

rem Codex copies a local plugin into its cache and drops symlinks, so the
rem copied .venv cannot run. Delegate to the checkout recorded by the
rem installer, exactly like the POSIX launcher. Set SEAMEM_NO_DELEGATE=1 to
rem keep execution inside this checkout.
if defined SEAMEM_NO_DELEGATE goto :delegate_done
set "REAL_ROOT=%SEAMEM_PLUGIN_ROOT%"
if not defined REAL_ROOT call :read_pointer
if not defined REAL_ROOT goto :delegate_done
if "%REAL_ROOT:~-1%"=="\" set "REAL_ROOT=%REAL_ROOT:~0,-1%"
if /I "%REAL_ROOT%"=="%ROOT%" goto :delegate_done
if exist "%REAL_ROOT%\bin\seamem-run.cmd" goto :delegate

:delegate_done
set "VENV_PY=%ROOT%\.venv\Scripts\python.exe"
if exist "%VENV_PY%" goto :run_venv
set "PY="
set "PY_ARGS="
call :find_py_launcher
if defined PY goto :run_fallback
call :find_python
if defined PY goto :run_fallback
goto :missing_python

:run_venv
"%VENV_PY%" "%ROOT%\bin\seamem-plugin" %*
exit /b %ERRORLEVEL%

:run_fallback
if /I "%~1"=="build" goto :needs_venv
if /I "%~1"=="deep" goto :needs_venv
>&2 echo seamem-run: warning: "%VENV_PY%" is missing; using the fallback Python. Hooks, ingest, recall and MCP work, but building shards requires: "%ROOT%\bin\seamem-plugin" bootstrap
set "SEAMEM_FALLBACK_PYTHON=1"
"%PY%" %PY_ARGS% "%ROOT%\bin\seamem-plugin" %*
exit /b %ERRORLEVEL%

:needs_venv
>&2 echo seamem-run: "%VENV_PY%" is missing and '%~1' needs the plugin virtualenv (engine dependencies).
>&2 echo seamem-run: run: "%ROOT%\bin\seamem-plugin" bootstrap
exit /b 2

:missing_python
>&2 echo seamem-run: no "%VENV_PY%" and no Python 3.12+ on PATH; install Python 3.12, then run: "%ROOT%\bin\seamem-plugin" bootstrap
exit /b 127

:read_pointer
if defined SEAMEM_HOME (set "POINTER=%SEAMEM_HOME%\plugin-root") else (set "POINTER=%USERPROFILE%\.seamem\plugin-root")
if not exist "%POINTER%" exit /b 0
for /f "usebackq delims=" %%R in ("%POINTER%") do if not defined REAL_ROOT set "REAL_ROOT=%%R"
exit /b 0

:delegate
call "%REAL_ROOT%\bin\seamem-run.cmd" %*
exit /b %ERRORLEVEL%

:find_py_launcher
for /f "delims=" %%I in ('where py 2^>nul') do (
    if not defined PY (
        "%%~fI" -3.12 -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 12) else 1)" >nul 2>nul
        if not errorlevel 1 (
            set "PY=%%~fI"
            set "PY_ARGS=-3.12"
        ) else (
            "%%~fI" -3 -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 12) else 1)" >nul 2>nul
            if not errorlevel 1 (
                set "PY=%%~fI"
                set "PY_ARGS=-3"
            )
        )
    )
)
if defined PY if not defined SEAMEM_PYTHON call :capture_py
exit /b 0

:capture_py
for /f "delims=" %%O in ('py %PY_ARGS% -c "import sys; print(sys.executable)" 2^>nul') do if not defined SEAMEM_PYTHON set "SEAMEM_PYTHON=%%O"
exit /b 0

:find_python
for %%I in (python.exe) do if not defined PY set "PY=%%~$PATH:I"
if not defined PY exit /b 0
"%PY%" -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 12) else 1)" >nul 2>nul
if errorlevel 1 (set "PY=") else (if not defined SEAMEM_PYTHON set "SEAMEM_PYTHON=%PY%")
exit /b 0
