# Register the resident evaluation supply as a logon scheduled task with
# restart-on-failure.  Re-running replaces the registration (idempotent).
# Provision the evaluator root first (daily_supply_provision.py).
[CmdletBinding()]
param(
    [string]$Profile = '',
    [string]$Root = 'C:\EVA-Eval',
    [string]$Repo = '',
    [string]$TaskName = 'EVA-Evaluation-Supply',
    [switch]$Start
)

$ErrorActionPreference = 'Stop'
function Stop-SupplyOrphan {
    param([string]$Root)
    # Stop-ScheduledTask stops the PowerShell wrapper, not the Python
    # child it launched.  The orphan keeps the ledger lock and the code
    # it started with, so every later instance refuses to start and
    # supply stays sealed on stale code.  Kill it by the pid recorded
    # beside the lock, after checking it really is the supply process.
    $holderFile = Join-Path $Root 'issuer\ledger.holder.json'
    $lockFile = Join-Path $Root 'issuer\ledger.lock'
    $holderPid = $null
    if (Test-Path -LiteralPath $holderFile -PathType Leaf) {
        try { $holderPid = (Get-Content -LiteralPath $holderFile -Raw -Encoding UTF8 | ConvertFrom-Json).pid } catch { }
    }
    if (-not $holderPid -and (Test-Path -LiteralPath $lockFile -PathType Leaf)) {
        try { $holderPid = [int]((Get-Content -LiteralPath $lockFile -Raw -Encoding UTF8).Trim() -split '\s+')[0] } catch { }
    }
    if (-not $holderPid) {
        # Pre-holder residents leave no pid record; find them by command
        # line instead of silently leaving the stale process in place.
        $found = @(Get-CimInstance Win32_Process -ErrorAction SilentlyContinue |
            Where-Object { $_.CommandLine -match 'daily_evaluation_supply\.py' })
        if (-not $found) {
            Write-Output 'No supply holder record and no supply process found.'
            return
        }
        foreach ($candidate in $found) {
            Write-Output "Stopping orphaned supply process $($candidate.ProcessId) (found by command line)."
            Stop-Process -Id $candidate.ProcessId -Force -ErrorAction SilentlyContinue
        }
        Start-Sleep -Seconds 2
        $left = @(Get-CimInstance Win32_Process -ErrorAction SilentlyContinue |
            Where-Object { $_.CommandLine -match 'daily_evaluation_supply\.py' })
        if ($left) { throw "Supply process still running: $($left.ProcessId -join ', ')" }
        return
    }
    $proc = Get-CimInstance Win32_Process -Filter "ProcessId = $holderPid" -ErrorAction SilentlyContinue
    if (-not $proc) { return }
    if ($proc.CommandLine -notmatch 'daily_evaluation_supply\.py') {
        Write-Output "Lock pid $holderPid is not the supply process; leaving it alone."
        return
    }
    Write-Output "Stopping orphaned supply process $holderPid (started $($proc.CreationDate))."
    Stop-Process -Id $holderPid -Force -ErrorAction SilentlyContinue
    for ($i = 0; $i -lt 20; $i++) {
        if (-not (Get-Process -Id $holderPid -ErrorAction SilentlyContinue)) { break }
        Start-Sleep -Milliseconds 500
    }
    if (Get-Process -Id $holderPid -ErrorAction SilentlyContinue) {
        throw "Orphaned supply process $holderPid is still running."
    }
}
if (-not $Repo) { $Repo = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..\..')) }
# Default matches Start-Daily.ps1's default profile; pass -Profile explicitly for any other profile.
if (-not $Profile) { $Profile = Join-Path $Repo 'work\EVA\daily-profile' }
$startScript = Join-Path $Repo 'work\operator\Start-Supply.ps1'
if (-not (Test-Path -LiteralPath $startScript -PathType Leaf)) {
    throw "Start-Supply.ps1 not found: $startScript"
}
foreach ($required in @(
        (Join-Path $Root 'issuer\policy-standing.json'),
        (Join-Path $Root 'public\reviewer.pub.hex'))) {
    if (-not (Test-Path -LiteralPath $required -PathType Leaf)) {
        throw "Supply deployment incomplete: $required missing. Run daily_supply_provision.py --root $Root first."
    }
}
$argument = '-NoProfile -ExecutionPolicy Bypass -File "{0}" -Profile "{1}" -Root "{2}" -Repo "{3}"' -f `
    $startScript, $Profile, $Root, $Repo
$action = New-ScheduledTaskAction -Execute 'powershell.exe' -Argument $argument
$trigger = New-ScheduledTaskTrigger -AtLogOn -User $env:USERNAME
# Parallel, not the IgnoreNew default: a replacement start while the old
# wrapper is still shutting down must not be silently discarded.  The
# ledger lock and takeover protocol arbitrate between instances.
$settings = New-ScheduledTaskSettingsSet -RestartCount 999 `
    -RestartInterval (New-TimeSpan -Minutes 1) `
    -ExecutionTimeLimit (New-TimeSpan -Seconds 0) `
    -MultipleInstances Parallel `
    -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
Register-ScheduledTask -TaskName $TaskName -Action $action `
    -Trigger $trigger -Settings $settings -Force | Out-Null
$venvPython = Join-Path $Repo 'work\EVA\.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $venvPython -PathType Leaf)) {
    throw "venv python not found: $venvPython (run Setup-Daily.ps1 first)"
}
if (-not (Test-Path -LiteralPath $Profile -PathType Container)) {
    throw "Profile directory not found: $Profile"
}
$requestFile = Join-Path $Profile 'evaluation-requests.json'
if (Test-Path -LiteralPath $requestFile -PathType Leaf) {
    try {
        $requestCount = @((Get-Content -LiteralPath $requestFile -Raw -Encoding UTF8 |
            ConvertFrom-Json).requests).Count
    } catch { $requestCount = 'unreadable' }
} else { $requestCount = 'none (file missing)' }
Write-Output "=== Supply target: profile=$Profile root=$Root requests=$requestCount ==="
Write-Output "Registered $TaskName (profile=$Profile root=$Root)."
if ($Start) {
    # Replace any running instance: an old process keeps old code and the
    # old profile/root, and the single-instance lock would refuse the new
    # one, so re-registering alone never took effect.
    try { Stop-ScheduledTask -TaskName $TaskName -ErrorAction Stop } catch { }
    Start-Sleep -Seconds 2
    Stop-SupplyOrphan -Root $Root
    Start-ScheduledTask -TaskName $TaskName
    # "Started" must mean a live holder appeared, not just a task launch.
    $holderFile = Join-Path $Root 'issuer\ledger.holder.json'
    $deadline = (Get-Date).AddSeconds(60)
    $alive = $false
    while ((Get-Date) -lt $deadline) {
        Start-Sleep -Seconds 3
        if (Test-Path -LiteralPath $holderFile -PathType Leaf) {
            try {
                $holder = Get-Content -LiteralPath $holderFile -Raw -Encoding UTF8 | ConvertFrom-Json
                if ($holder.pid -and (Get-Process -Id $holder.pid -ErrorAction SilentlyContinue)) {
                    Write-Output "Supply resident alive: pid=$($holder.pid) started_at=$($holder.started_at)"
                    $alive = $true; break
                }
            } catch { }
        }
    }
    if (-not $alive) {
        throw "Supply resident did not start within 60s. Check $(Join-Path $Root 'issuer\supply.log') and Status-Supply.ps1 -Check."
    }
    Write-Output "Started $TaskName. Check with Status-Supply.ps1."
}
