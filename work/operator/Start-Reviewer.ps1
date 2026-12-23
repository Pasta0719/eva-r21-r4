# Resident automatic reviewer: signs generated drafts that pass the full
# mechanical re-check, under the standing grant written by
# daily_supply_provision.py --authorize-auto-review (or --authorize-all).
# Separate process and separate key from the supply resident: this script
# never touches the issuer key.  Register with Register-Supply.ps1 or run
# in the foreground; -Once does a single pass.
[CmdletBinding()]
param(
    [string]$Profile = '',
    [string]$Root = 'C:\EVA-Eval',
    [string]$Repo = '',
    [string]$Python = '',
    [switch]$Once
)

$ErrorActionPreference = 'Stop'
if (-not $Repo) { $Repo = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..\..')) }
# Default matches Start-Daily.ps1's default profile; pass -Profile explicitly for any other profile.
if (-not $Profile) { $Profile = Join-Path $Repo 'work\EVA\daily-profile' }
elseif (-not [IO.Path]::IsPathRooted($Profile)) { $Profile = [IO.Path]::GetFullPath((Join-Path $Repo $Profile)) }
if (-not [IO.Path]::IsPathRooted($Root)) { $Root = [IO.Path]::GetFullPath((Join-Path $Repo $Root)) }
if (-not $Python) { $Python = Join-Path $Repo 'work\EVA\.venv\Scripts\python.exe' }
if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) {
    throw "Python 3.12 environment missing. Run work\EVA\Setup-Daily.ps1 first."
}
foreach ($required in @(
        (Join-Path $Root 'reviewer\reviewer.pem'),
        (Join-Path $Root 'reviewer\auto-review-standing.json'),
        (Join-Path $Root 'public\reviewer.pub.hex'),
        (Join-Path $Root 'public\issuer.pub.hex'))) {
    if (-not (Test-Path -LiteralPath $required -PathType Leaf)) {
        throw "Auto reviewer deployment incomplete: $required missing. Run daily_supply_provision.py --root $Root --authorize-all first."
    }
}
$env:PYTHONPATH = "$(Join-Path $Repo 'work\EVA');$(Join-Path $Repo 'work\operator')"
$log = Join-Path $Root 'reviewer\reviewer.log'
function Rotate-Log([string]$Path) {
    if ((Test-Path -LiteralPath $Path -PathType Leaf) -and (Get-Item -LiteralPath $Path).Length -gt 5MB) {
        Move-Item -LiteralPath $Path -Destination "$Path.1" -Force
    }
}
Rotate-Log $log
$arguments = @('-B', '-X', 'utf8',
    (Join-Path $Repo 'work\operator\daily_supply_auto_review.py'),
    '--root', $Root,
    '--profile', $Profile)
if (-not $Once) { $arguments += '--watch' }
"=== auto reviewer start $(Get-Date -Format o) profile=$Profile root=$Root once=$Once" |
    Out-File -LiteralPath $log -Append -Encoding utf8
$ErrorActionPreference = 'Continue'
$lineCount = 0
& $Python @arguments 2>&1 | ForEach-Object {
    "$(Get-Date -Format o) $_" | Out-File -LiteralPath $log -Append -Encoding utf8
    Write-Output $_
    $lineCount++
    if ($lineCount % 1000 -eq 0) { Rotate-Log $log }
}
exit $LASTEXITCODE
