# Resident ordinary-route evaluation supply.
# Provision first (daily_supply_provision.py), then register with
# Register-Supply.ps1 or run this in the foreground.  A second instance on
# the same ledger refuses to start (single-instance lock in the supply
# process), so a manual -Once check cannot race the resident process.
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
        (Join-Path $Root 'issuer\policy-standing.json'),
        (Join-Path $Root 'issuer\issuer.pem'),
        (Join-Path $Root 'public\reviewer.pub.hex'))) {
    if (-not (Test-Path -LiteralPath $required -PathType Leaf)) {
        throw "Supply deployment incomplete: $required missing. Run daily_supply_provision.py --root $Root first."
    }
}
$reviewer = (Get-Content -LiteralPath (Join-Path $Root 'public\reviewer.pub.hex') -Raw).Trim()
if ($reviewer -notmatch '^[0-9a-f]{64}$') {
    throw "Reviewer public key file is not 64 lower-case hex digits."
}
$env:PYTHONPATH = "$(Join-Path $Repo 'work\EVA');$(Join-Path $Repo 'work\operator')"
$log = Join-Path $Root 'issuer\supply.log'
function Rotate-Log([string]$Path) {
    if ((Test-Path -LiteralPath $Path -PathType Leaf) -and (Get-Item -LiteralPath $Path).Length -gt 5MB) {
        Move-Item -LiteralPath $Path -Destination "$Path.1" -Force
    }
}
Rotate-Log $log
$arguments = @('-B', '-X', 'utf8',
    (Join-Path $Repo 'work\operator\daily_evaluation_supply.py'),
    '--requests', (Join-Path $Profile 'evaluation-requests.json'),
    '--pool', (Join-Path $Root 'issuer\pool'),
    '--inbox', (Join-Path $Root 'inbox'),
    '--ledger', (Join-Path $Root 'issuer\ledger.sqlite'),
    '--private-key', (Join-Path $Root 'issuer\issuer.pem'),
    '--review-queue', (Join-Path $Root 'issuer\review-queue.json'),
    '--reviewed-dir', (Join-Path $Root 'reviewer\reviewed'),
    '--reviewer-public-key', $reviewer,
    '--generated-domain', (Join-Path $Root 'issuer\policy-standing.json'),
    '--domain-records', (Join-Path $Root 'issuer\records'),
    '--draft-dir', (Join-Path $Root 'reviewer\drafts'))
if (-not $Once) { $arguments += '--watch' }
"=== supply start $(Get-Date -Format o) profile=$Profile root=$Root once=$Once" |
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
