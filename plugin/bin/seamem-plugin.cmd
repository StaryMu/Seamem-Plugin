@echo off
rem SeaMem CLI entry for native Windows; mirrors bin\seamem-plugin on POSIX.
rem The venv / py -3.12 / python selection and exit-code handling live in
rem seamem-run.cmd, so every subcommand (install, uninstall, hook, mcp, ...)
rem behaves exactly like the main launcher.
setlocal EnableExtensions
call "%~dp0seamem-run.cmd" %*
exit /b %ERRORLEVEL%
