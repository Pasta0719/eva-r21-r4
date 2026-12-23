@echo off
setlocal
cd /d "%~dp0"
if not exist local-run.json (echo See START-R4-JA.md & pause & exit /b 2)
if not exist work\EVA\.venv\Scripts\python.exe (echo Run work\EVA\Setup-Daily.ps1 & pause & exit /b 2)
work\EVA\.venv\Scripts\python.exe -B -X utf8 Run-Growth.py %*
set "EVA_EXIT=%errorlevel%"
if not "%EVA_EXIT%"=="0" (echo EVA exited with code %EVA_EXIT%. & pause)
exit /b %EVA_EXIT%
