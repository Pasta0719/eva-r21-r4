# Manual fallback: review/sign generated drafts without hand-setting PYTHONPATH.
# Normal operation signs automatically via the auto reviewer resident
# (Start-Reviewer.ps1); this remains for inspection and manual signing.
# Usage:
#   Review-Supply.ps1                      list drafts (problems must be none)
#   Review-Supply.ps1 -Request <64-hex-id> sign one draft (type APPROVE xxxxxxxx)
# Extra arguments are passed through to daily_supply_review.py.
[CmdletBinding()]
param(
    [string]$Root = 'C:\EVA-Eval',
    [string]$Repo = '',
    [string]$Request = '',
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$Rest
)

$ErrorActionPreference = 'Stop'
if (-not $Repo) { $Repo = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..\..')) }
$python = Join-Path $Repo 'work\EVA\.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
    throw "venv python not found: $python (run Setup-Daily.ps1 first)"
}
$env:PYTHONPATH = "$(Join-Path $Repo 'work\EVA');$(Join-Path $Repo 'work\operator')"
$arguments = @('-B', '-X', 'utf8',
    (Join-Path $Repo 'work\operator\daily_supply_review.py'),
    '--root', $Root)
if ($Request) { $arguments += @('--request', $Request) }
if ($Rest) { $arguments += $Rest }
& $python @arguments
$global:LASTEXITCODE = $LASTEXITCODE
