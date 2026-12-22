@echo off
setlocal
cd /d "%~dp0"
if not exist local-run.json (echo See START-R4-JA.md & exit /b 2)
if not exist work\EVA\.venv\Scripts\python.exe (echo Run work\EVA\Setup-Daily.ps1 & exit /b 2)
work\EVA\.venv\Scripts\python.exe -B -X utf8 Run-Growth.py %*
exit /b %errorlevel%
