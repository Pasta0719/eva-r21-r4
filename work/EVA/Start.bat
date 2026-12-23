@echo off
setlocal
cd /d "%~dp0"
set "EVA_PYTHON=%~dp0.venv\Scripts\python.exe"
if not exist "%EVA_PYTHON%" (
    echo Run Setup.ps1 before starting EVA.
    pause
    exit /b 1
)
"%EVA_PYTHON%" -X utf8 -m eva %*
set "EVA_EXIT=%ERRORLEVEL%"
if not "%EVA_EXIT%"=="0" (echo EVA exited with code %EVA_EXIT%. & pause)
exit /b %EVA_EXIT%
