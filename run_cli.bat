@echo off
setlocal
cd /d "%~dp0"
python -m overlay_remover %*
exit /b %ERRORLEVEL%
