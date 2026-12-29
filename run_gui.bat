@echo off
setlocal
cd /d "%~dp0"
where pythonw >nul 2>&1
if %errorlevel%==0 (
    start "" pythonw -m overlay_remover.gui %*
) else (
    python -m overlay_remover.gui %*
)
endlocal
