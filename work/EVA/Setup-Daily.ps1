# Web search is a default public input channel, so its browser dependency
# (Playwright, driving the installed Edge on Windows) is installed by
# default. Pass -NoWebBrowser only for a setup that will never enable Web.
[CmdletBinding()]
param([string]$Python = "", [switch]$WebBrowser, [switch]$NoWebBrowser)

$ErrorActionPreference = "Stop"
# One relative-path rule for every EVA entry point: relative paths
# resolve against the repository root, never the caller's cwd.
$repoRoot = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..\..'))
if ($Python -and -not [IO.Path]::IsPathRooted($Python)) {
    $Python = [IO.Path]::GetFullPath((Join-Path $repoRoot $Python))
}
if (-not $Python) {
    $launcher = Get-Command py -ErrorAction SilentlyContinue
    if ($launcher) { $Python = & $launcher.Source -3.12 -c "import sys; print(sys.executable)" }
    if (-not $Python) { $Python = (Get-Command python -ErrorAction Stop).Source }
}
$Python = $Python.Trim()
& $Python -c "import sys; sys.exit(sys.version_info[:2] != (3, 12))"
if ($LASTEXITCODE -ne 0) { throw "Python 3.12 is required." }
$dailyVenv = Join-Path $PSScriptRoot ".venv"
Write-Output "=== setup target: repo=$repoRoot python=$Python venv=$dailyVenv =="
$dailyPython = Join-Path $dailyVenv "Scripts\python.exe"
if (-not (Test-Path -LiteralPath $dailyPython -PathType Leaf)) {
    & $Python -m venv $dailyVenv
    if ($LASTEXITCODE -ne 0) { throw "Could not create the daily virtual environment." }
}
# An existing venv from an older Python must not be reused silently.
& $dailyPython -c "import sys; sys.exit(sys.version_info[:2] != (3, 12))"
if ($LASTEXITCODE -ne 0) {
    throw "Existing .venv is not Python 3.12: $dailyVenv. Delete that folder and re-run Setup-Daily.ps1 to recreate it."
}
Push-Location -LiteralPath $PSScriptRoot
try {
    $package = if ($NoWebBrowser) { ".[test]" } else { ".[test,web-browser]" }
    & $dailyPython -m pip --disable-pip-version-check install $package
    if ($LASTEXITCODE -ne 0) { throw "Dependency installation failed." }
    $importCheck = if ($NoWebBrowser) { "import PySide6" } else { "import PySide6, playwright.async_api" }
    & $dailyPython -c $importCheck
    if ($LASTEXITCODE -ne 0) { throw "Installed environment cannot import its GUI/Web dependencies; see the error above." }
} finally {
    Pop-Location
}
