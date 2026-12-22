@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set "PYTHONPATH="
set "PYTHONHOME="
if not exist "work\EVA\.venv\Scripts\python.exe" (
 echo Run work\EVA\Setup-Daily.ps1 first.
 pause
 exit /b 2
)
"work\EVA\.venv\Scripts\python.exe" -B -X utf8 Run-Local.py %*
set "rc=%errorlevel%"
if "%~1"=="" pause
exit /b %rc%
