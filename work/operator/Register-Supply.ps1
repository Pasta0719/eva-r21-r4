# Register the resident evaluation supply and the resident automatic
# reviewer as logon scheduled tasks with restart-on-failure.  Re-running
# replaces the registrations (idempotent).  Provision first with
# daily_supply_provision.py --authorize-all (the standing grant is what
# lets the auto reviewer sign without a human phrase each time).
[CmdletBinding()]
param(
    [string]$Profile = '',
    [string]$Root = 'C:\EVA-Eval',
    [string]$Repo = '',
    [string]$TaskName = 'EVA-Evaluation-Supply',
    [string]$ReviewerTaskName = 'EVA-Evaluation-Reviewer',
    [switch]$Start
)

$ErrorActionPreference = 'Stop'
function Stop-SupplyOrphan {
    param(
        [string]$Root,
        [string]$HolderRelative = 'issuer\ledger.holder.json',
        [string]$LockRelative = 'issuer\ledger.lock',
        [string]$Pattern = 'daily_evaluation_supply\.py',
        [string]$Label = 'supply'
    )
    # Stop-ScheduledTask stops the PowerShell wrapper, not the Python
    # child it launched.  The orphan keeps the ledger lock and the code
    # it started with, so every later instance refuses to start and
    # supply stays sealed on stale code.  Kill it by the pid recorded
    # beside the lock, after checking it really is the supply process.
    $holderFile = Join-Path $Root $HolderRelative
    $lockFile = Join-Path $Root $LockRelative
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
            Where-Object { $_.CommandLine -match $Pattern -and $_.CommandLine -like "*$Root*" })
        if (-not $found) {
            Write-Output "No $Label holder record and no $Label process found."
            return
        }
        foreach ($candidate in $found) {
            Write-Output "Stopping orphaned $Label process $($candidate.ProcessId) (found by command line)."
            Stop-Process -Id $candidate.ProcessId -Force -ErrorAction SilentlyContinue
        }
        Start-Sleep -Seconds 2
        $left = @(Get-CimInstance Win32_Process -ErrorAction SilentlyContinue |
            Where-Object { $_.CommandLine -match $Pattern -and $_.CommandLine -like "*$Root*" })
        if ($left) { throw "$Label process still running: $($left.ProcessId -join ', ')" }
        return
    }
    $proc = Get-CimInstance Win32_Process -Filter "ProcessId = $holderPid" -ErrorAction SilentlyContinue
    if (-not $proc) { return }
    if ($proc.CommandLine -notmatch $Pattern) {
        Write-Output "Lock pid $holderPid is not the $Label process; leaving it alone."
        return
    }
    Write-Output "Stopping orphaned $Label process $holderPid (started $($proc.CreationDate))."
    Stop-Process -Id $holderPid -Force -ErrorAction SilentlyContinue
    for ($i = 0; $i -lt 20; $i++) {
        if (-not (Get-Process -Id $holderPid -ErrorAction SilentlyContinue)) { break }
        Start-Sleep -Milliseconds 500
    }
    if (Get-Process -Id $holderPid -ErrorAction SilentlyContinue) {
        throw "Orphaned $Label process $holderPid is still running."
    }
}
if (-not $Repo) { $Repo = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..\..')) }
# Default matches Start-Daily.ps1's default profile; pass -Profile explicitly for any other profile.
if (-not $Profile) { $Profile = Join-Path $Repo 'work\EVA\daily-profile' }
$startScript = Join-Path $Repo 'work\operator\Start-Supply.ps1'
$reviewerStartScript = Join-Path $Repo 'work\operator\Start-Reviewer.ps1'
foreach ($script in @($startScript, $reviewerStartScript)) {
    if (-not (Test-Path -LiteralPath $script -PathType Leaf)) {
        throw "Start script not found: $script"
    }
}
foreach ($required in @(
        (Join-Path $Root 'issuer\policy-standing.json'),
        (Join-Path $Root 'reviewer\reviewer.pem'),
        (Join-Path $Root 'reviewer\auto-review-standing.json'),
        (Join-Path $Root 'public\reviewer.pub.hex'))) {
    if (-not (Test-Path -LiteralPath $required -PathType Leaf)) {
        throw "Supply deployment incomplete: $required missing. Run daily_supply_provision.py --root $Root --authorize-all first."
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
$reviewerArgument = '-NoProfile -ExecutionPolicy Bypass -File "{0}" -Profile "{1}" -Root "{2}" -Repo "{3}"' -f `
    $reviewerStartScript, $Profile, $Root, $Repo
$reviewerAction = New-ScheduledTaskAction -Execute 'powershell.exe' -Argument $reviewerArgument
Register-ScheduledTask -TaskName $ReviewerTaskName -Action $reviewerAction `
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
Write-Output "Registered $TaskName and $ReviewerTaskName (profile=$Profile root=$Root)."
if ($Start) {
    # Replace any running instances: an old process keeps old code and
    # the old profile/root, and the single-instance locks would refuse
    # the new ones, so re-registering alone never took effect.
    foreach ($name in @($TaskName, $ReviewerTaskName)) {
        try { Stop-ScheduledTask -TaskName $name -ErrorAction Stop } catch { }
    }
    Start-Sleep -Seconds 2
    Stop-SupplyOrphan -Root $Root
    Stop-SupplyOrphan -Root $Root -HolderRelative 'reviewer\review.holder.json' `
        -LockRelative 'reviewer\review.lock' `
        -Pattern 'daily_supply_auto_review\.py' -Label 'auto reviewer'
    Start-ScheduledTask -TaskName $ReviewerTaskName
    Start-ScheduledTask -TaskName $TaskName
    # "Started" must mean live holders appeared, not just task launches.
    $holders = @(
        @{ Label = 'Supply resident'; File = (Join-Path $Root 'issuer\ledger.holder.json');
           Log = (Join-Path $Root 'issuer\supply.log') },
        @{ Label = 'Auto reviewer'; File = (Join-Path $Root 'reviewer\review.holder.json');
           Log = (Join-Path $Root 'reviewer\reviewer.log') }
    )
    foreach ($entry in $holders) {
        $deadline = (Get-Date).AddSeconds(60)
        $alive = $false
        while ((Get-Date) -lt $deadline) {
            Start-Sleep -Seconds 3
            if (Test-Path -LiteralPath $entry.File -PathType Leaf) {
                try {
                    $holder = Get-Content -LiteralPath $entry.File -Raw -Encoding UTF8 | ConvertFrom-Json
                    if ($holder.pid -and (Get-Process -Id $holder.pid -ErrorAction SilentlyContinue)) {
                        Write-Output "$($entry.Label) alive: pid=$($holder.pid) started_at=$($holder.started_at)"
                        $alive = $true; break
                    }
                } catch { }
            }
        }
        if (-not $alive) {
            throw "$($entry.Label) did not start within 60s. Check $($entry.Log) and Status-Supply.ps1 -Check."
        }
    }
    Write-Output "Started $TaskName and $ReviewerTaskName. Check with Status-Supply.ps1."
}
