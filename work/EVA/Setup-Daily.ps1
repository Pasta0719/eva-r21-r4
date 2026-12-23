# Web search is a default public input channel, so its browser dependency
# (Playwright, driving the installed Edge on Windows) is installed by
# default. Pass -NoWebBrowser only for a setup that will never enable Web.
[CmdletBinding()]
param([string]$Python = "", [switch]$WebBrowser, [switch]$NoWebBrowser)

$ErrorActionPreference = "Stop"
if (-not $Python) {
    $launcher = Get-Command py -ErrorAction SilentlyContinue
    if ($launcher) { $Python = & $launcher.Source -3.12 -c "import sys; print(sys.executable)" }
    if (-not $Python) { $Python = (Get-Command python -ErrorAction Stop).Source }
}
$Python = $Python.Trim()
& $Python -c "import sys; sys.exit(sys.version_info[:2] != (3, 12))"
if ($LASTEXITCODE -ne 0) { throw "Python 3.12 is required." }
$dailyVenv = Join-Path $PSScriptRoot ".venv"
$dailyPython = Join-Path $dailyVenv "Scripts\python.exe"
if (-not (Test-Path -LiteralPath $dailyPython -PathType Leaf)) {
    & $Python -m venv $dailyVenv
    if ($LASTEXITCODE -ne 0) { throw "Could not create the daily virtual environment." }
}
Push-Location -LiteralPath $PSScriptRoot
try {
    $package = if ($NoWebBrowser) { ".[test]" } else { ".[test,web-browser]" }
    & $dailyPython -m pip --disable-pip-version-check install $package
    if ($LASTEXITCODE -ne 0) { throw "Dependency installation failed." }
} finally {
    Pop-Location
}
