# Resident automatic reviewer: signs generated drafts that pass the full
# mechanical re-check, under the standing grant written by
# daily_supply_provision.py --authorize-auto-review (or --authorize-all).
# Separate process and separate key from the supply resident: this script
# never touches the issuer key.  Register with Register-Supply.ps1 or run
# in the foreground; -Once does a single pass.
[CmdletBinding()]
param(
    [string]$Profile = '',
    [string]$Root = 'D:\EVA\EVA-Eval',
    [string]$Repo = '',
    [string]$Python = '',
    [switch]$Once
)

$ErrorActionPreference = 'Stop'
# One relative-path rule for every EVA entry point: relative paths
# resolve against the repository root, never the caller's cwd and
# never the script's own folder.  A relative -Repo resolves against
# this script's own repository root; other relative paths then
# resolve against $Repo.  Absolute paths are untouched.
$repoBase = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..\..'))
if (-not $Repo) { $Repo = $repoBase }
elseif (-not [IO.Path]::IsPathRooted($Repo)) { $Repo = [IO.Path]::GetFullPath((Join-Path $repoBase $Repo)) }
# Default matches Start-Daily.ps1's default profile; pass -Profile explicitly for any other profile.
if (-not $Profile) { $Profile = Join-Path $Repo 'work\EVA\daily-profile' }
elseif (-not [IO.Path]::IsPathRooted($Profile)) { $Profile = [IO.Path]::GetFullPath((Join-Path $Repo $Profile)) }
if (-not [IO.Path]::IsPathRooted($Root)) { $Root = [IO.Path]::GetFullPath((Join-Path $Repo $Root)) }
if (-not $Python) { $Python = Join-Path $Repo 'work\EVA\.venv\Scripts\python.exe' }
elseif (-not [IO.Path]::IsPathRooted($Python)) { $Python = [IO.Path]::GetFullPath((Join-Path $Repo $Python)) }
Write-Output "=== auto reviewer target: repo=$Repo profile=$Profile root=$Root python=$Python ==="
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
# Resident restart lives HERE, not only in the scheduled task: the
# task's RestartCount is finite, so a resident that kept crashing
# eventually stayed dead with supply silently stopped.  In watch
# mode a nonzero exit restarts forever with a growing delay
# (30s doubling to a 15-minute cap; a run that stayed up over
# 10 minutes resets the delay).  Exit 0 means a duplicate found the
# current resident already holding the lock, so this wrapper exits
# instead of fighting it.  Stopping still works: Stop-Supply.ps1 /
# Register-Supply.ps1 -Start stop the task (this wrapper) first and
# only then kill the Python orphan, so nothing restarts it.
$attempt = 0
while ($true) {
    $startedAt = Get-Date
    $lineCount = 0
    & $Python @arguments 2>&1 | ForEach-Object {
        "$(Get-Date -Format o) $_" | Out-File -LiteralPath $log -Append -Encoding utf8
        Write-Output $_
        $lineCount++
        if ($lineCount % 1000 -eq 0) { Rotate-Log $log }
    }
    $code = $LASTEXITCODE
    if ($Once -or $code -eq 0) { exit $code }
    $ranSeconds = [int]((Get-Date) - $startedAt).TotalSeconds
    if ($ranSeconds -gt 600) { $attempt = 0 }
    $attempt++
    $delay = [Math]::Min(900, 30 * [Math]::Pow(2, [Math]::Min($attempt - 1, 5)))
    $restartLine = "=== wrapper: resident exited code=$code after ${ranSeconds}s; restarting in ${delay}s (attempt $attempt) $(Get-Date -Format o)"
    $restartLine | Out-File -LiteralPath $log -Append -Encoding utf8
    Write-Output $restartLine
    Start-Sleep -Seconds $delay
    Rotate-Log $log
}
