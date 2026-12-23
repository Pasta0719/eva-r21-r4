# Resident self-rewrite operator (watch): evaluates proposals and adopts
# only what passes the independent probes, same resident shape as supply.
# Registered by Register-Supply.ps1 when the self-rewrite root exists;
# -Once runs a single auto cycle instead.
[CmdletBinding()]
param(
    [string]$Profile = '',
    [string]$Root = 'C:\EVA-Eval\self-rewrite',
    [string]$Repo = '',
    [string]$Python = '',
    [switch]$Once
)

$ErrorActionPreference = 'Stop'
if (-not $Repo) { $Repo = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..\..')) }
if (-not $Profile) { $Profile = Join-Path $Repo 'work\EVA\daily-profile' }
elseif (-not [IO.Path]::IsPathRooted($Profile)) { $Profile = [IO.Path]::GetFullPath((Join-Path $Repo $Profile)) }
if (-not [IO.Path]::IsPathRooted($Root)) { $Root = [IO.Path]::GetFullPath((Join-Path $Repo $Root)) }
if (-not $Python) { $Python = Join-Path $Repo 'work\EVA\.venv\Scripts\python.exe' }
if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) {
    throw "Python 3.12 environment missing. Run work\EVA\Setup-Daily.ps1 first."
}
if (-not (Test-Path -LiteralPath $Root -PathType Container)) {
    throw "Self-rewrite root not provisioned: $Root"
}
$env:PYTHONPATH = "$(Join-Path $Repo 'work\EVA');$(Join-Path $Repo 'work\operator')"
$log = Join-Path $Root 'self-rewrite.log'
function Rotate-Log([string]$Path) {
    if ((Test-Path -LiteralPath $Path -PathType Leaf) -and (Get-Item -LiteralPath $Path).Length -gt 5MB) {
        Move-Item -LiteralPath $Path -Destination "$Path.1" -Force
    }
}
Rotate-Log $log
$arguments = @('-B', '-X', 'utf8',
    (Join-Path $Repo 'work\operator\self_rewrite_operator.py'),
    '--root', $Root, '--profile', $Profile,
    $(if ($Once) { 'auto' } else { 'watch' }))
"=== self-rewrite start $(Get-Date -Format o) profile=$Profile root=$Root once=$Once" |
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
