[CmdletBinding()]
param(
    [switch]$WithTests,
    [string]$Python = "",
    [string]$VirtualEnv = ""
)

$ErrorActionPreference = "Stop"
$projectRoot = $PSScriptRoot
# One relative-path rule for every EVA entry point: relative paths
# resolve against the repository root, never the caller's cwd.
$repoRoot = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..\..'))
if (-not $VirtualEnv) { $VirtualEnv = Join-Path $projectRoot ".venv" }
elseif (-not [IO.Path]::IsPathRooted($VirtualEnv)) {
    $VirtualEnv = [IO.Path]::GetFullPath((Join-Path $repoRoot $VirtualEnv))
}
$VirtualEnv = [System.IO.Path]::GetFullPath($VirtualEnv)
if ($Python -and -not [IO.Path]::IsPathRooted($Python)) {
    $Python = [IO.Path]::GetFullPath((Join-Path $repoRoot $Python))
}
Write-Output "=== setup target: repo=$repoRoot venv=$VirtualEnv =="

function Invoke-Checked {
    param([string]$Executable, [string[]]$Arguments)
    & $Executable @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "$Executable exited with code $LASTEXITCODE"
    }
}

if (-not $Python) {
    $launcher = Get-Command py -ErrorAction SilentlyContinue
    if ($launcher) {
        $resolved = & $launcher.Source -3.12 -c "import sys; print(sys.executable)" 2>$null
        if ($LASTEXITCODE -eq 0 -and $resolved) { $Python = $resolved.Trim() }
    }
    if (-not $Python) {
        $cmd = Get-Command python -ErrorAction SilentlyContinue
        if ($cmd) { $Python = $cmd.Source }
    }
}
if (-not $Python) { throw "Install Python 3.12 and run Setup.ps1 again." }
Invoke-Checked $Python @("-c", "import sys; print(sys.version); sys.exit(sys.version_info[:2] != (3, 12))")

$venvPython = Join-Path $VirtualEnv "Scripts\python.exe"
if (-not (Test-Path -LiteralPath $venvPython)) {
    Invoke-Checked $Python @("-m", "venv", $VirtualEnv)
}
Invoke-Checked $venvPython @("-c", "import sys; sys.exit(sys.version_info[:2] != (3, 12))")
$installTarget = if ($WithTests) { ".[test]" } else { "." }
Push-Location -LiteralPath $projectRoot
try {
    Invoke-Checked $venvPython @("-m", "pip", "--disable-pip-version-check", "install", $installTarget)
    New-Item -ItemType Directory -Force -Path @("data", "experiments") | Out-Null
    Invoke-Checked $venvPython @("-X", "utf8", "-m", "eva", "--probe")
}
finally {
    Pop-Location
}
Write-Host "Setup complete. Launch EVA with Start.bat."
