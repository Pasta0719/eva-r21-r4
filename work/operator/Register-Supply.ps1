# Register the resident evaluation supply and the resident automatic
# reviewer as logon scheduled tasks with restart-on-failure.  Re-running
# replaces the registrations (idempotent).  Provision first with
# daily_supply_provision.py --authorize-all (the standing grant is what
# lets the auto reviewer sign without a human phrase each time).
[CmdletBinding()]
param(
    [string]$Profile = '',
    [string]$Root = 'D:\EVA\EVA-Eval',
    [string]$Repo = '',
    [string]$TaskName = 'EVA-Evaluation-Supply',
    [string]$ReviewerTaskName = 'EVA-Evaluation-Reviewer',
    [string]$SelfRewriteRoot = '',
    [string]$SelfRewriteTaskName = 'EVA-SelfRewrite-Watch',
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
    if ($proc.CommandLine -notmatch $Pattern -or $proc.CommandLine -notlike "*$Root*") {
        # Same script name under a different root is a different
        # deployment; never force-kill it from here.
        Write-Output "Lock pid $holderPid is not the $Label process for root $Root; leaving it alone."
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
if (-not $SelfRewriteRoot) { $SelfRewriteRoot = Join-Path $Root 'self-rewrite' }
elseif (-not [IO.Path]::IsPathRooted($SelfRewriteRoot)) { $SelfRewriteRoot = [IO.Path]::GetFullPath((Join-Path $Repo $SelfRewriteRoot)) }
$startScript = Join-Path $Repo 'work\operator\Start-Supply.ps1'
$reviewerStartScript = Join-Path $Repo 'work\operator\Start-Reviewer.ps1'
$selfRewriteStartScript = Join-Path $Repo 'work\operator\Start-SelfRewrite.ps1'
$selfRewriteProvisioned = Test-Path -LiteralPath $SelfRewriteRoot -PathType Container
# Validate EVERYTHING before registering anything: a half-registered
# deployment that crash-loops on a missing venv/profile/requests file is
# worse than a loud refusal here.
foreach ($script in @($startScript, $reviewerStartScript, $selfRewriteStartScript)) {
    if (-not (Test-Path -LiteralPath $script -PathType Leaf)) {
        throw "Start script not found: $script"
    }
}
foreach ($required in @(
        (Join-Path $Root 'issuer\policy-standing.json'),
        (Join-Path $Root 'issuer\issuer.pem'),
        (Join-Path $Root 'reviewer\reviewer.pem'),
        (Join-Path $Root 'reviewer\auto-review-standing.json'),
        (Join-Path $Root 'public\reviewer.pub.hex'),
        (Join-Path $Root 'public\issuer.pub.hex'))) {
    if (-not (Test-Path -LiteralPath $required -PathType Leaf)) {
        throw "Supply deployment incomplete: $required missing. Run daily_supply_provision.py --root $Root --authorize-all first."
    }
}
if (-not (Test-Path -LiteralPath (Join-Path $Root 'inbox') -PathType Container)) {
    throw "Supply deployment incomplete: $(Join-Path $Root 'inbox') missing. Run daily_supply_provision.py --root $Root --authorize-all first."
}
$venvPython = Join-Path $Repo 'work\EVA\.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $venvPython -PathType Leaf)) {
    throw "venv python not found: $venvPython (run Setup-Daily.ps1 first)"
}
& $venvPython -c "import sys; sys.exit(sys.version_info[:2] != (3, 12))"
if ($LASTEXITCODE -ne 0) { throw "venv python is not 3.12: $venvPython. Re-run Setup-Daily.ps1." }
if (-not (Test-Path -LiteralPath $Profile -PathType Container)) {
    throw "Profile directory not found: $Profile"
}
if (-not (Test-Path -LiteralPath (Join-Path $Profile 'daily-profile.json') -PathType Leaf)) {
    throw "Not a daily profile (no daily-profile.json): $Profile. Check -Profile before registering residents against it."
}
$requestFile = Join-Path $Profile 'evaluation-requests.json'
if (-not (Test-Path -LiteralPath $requestFile -PathType Leaf)) {
    throw "evaluation-requests.json missing: $requestFile. Start EVA once with this profile (or check -Profile) before registering the supply resident."
}
try {
    $requestDoc = Get-Content -LiteralPath $requestFile -Raw -Encoding UTF8 | ConvertFrom-Json
    if ($null -eq $requestDoc.requests) { throw "no requests array" }
    $requestCount = @($requestDoc.requests).Count
} catch {
    throw "evaluation-requests.json unreadable: $requestFile ($($_.Exception.Message))"
}
Write-Output "=== Supply target: repo=$Repo profile=$Profile root=$Root requests=$requestCount selfRewriteRoot=$SelfRewriteRoot (provisioned: $selfRewriteProvisioned) ==="
$argument = '-NoProfile -ExecutionPolicy Bypass -File "{0}" -Profile "{1}" -Root "{2}" -Repo "{3}"' -f `
    $startScript, $Profile, $Root, $Repo
$action = New-ScheduledTaskAction -Execute 'powershell.exe' -Argument $argument
$trigger = New-ScheduledTaskTrigger -AtLogOn -User $env:USERNAME
# Parallel, not the IgnoreNew default: a replacement start while the old
# wrapper is still shutting down must not be silently discarded.  The
# ledger lock and takeover protocol arbitrate between instances.
# RestartCount is the task-level backstop only: the Start-*.ps1
# wrappers restart the resident themselves, forever, with a growing
# delay, so a crashing resident never stays dead for good.  The old
# 20 restarts / 2 minutes gave up after ~40 minutes of crash-looping
# and supply stopped silently; 999 (the Task Scheduler maximum) at
# 5 minutes covers the wrapper itself dying, for days.
$settings = New-ScheduledTaskSettingsSet -RestartCount 999 `
    -RestartInterval (New-TimeSpan -Minutes 5) `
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
if ($selfRewriteProvisioned) {
    $selfRewriteArgument = '-NoProfile -ExecutionPolicy Bypass -File "{0}" -Profile "{1}" -Root "{2}" -Repo "{3}"' -f `
        $selfRewriteStartScript, $Profile, $SelfRewriteRoot, $Repo
    $selfRewriteAction = New-ScheduledTaskAction -Execute 'powershell.exe' -Argument $selfRewriteArgument
    Register-ScheduledTask -TaskName $SelfRewriteTaskName -Action $selfRewriteAction `
        -Trigger $trigger -Settings $settings -Force | Out-Null
} else {
    Write-Warning "Self-rewrite root not provisioned ($SelfRewriteRoot); $SelfRewriteTaskName not registered."
}
Write-Output "Registered $TaskName and $ReviewerTaskName$(if ($selfRewriteProvisioned) { " and $SelfRewriteTaskName" }) (profile=$Profile root=$Root)."
if ($Start) {
    # Replace any running instances: an old process keeps old code and
    # the old profile/root, and the single-instance locks would refuse
    # the new ones, so re-registering alone never took effect.
    foreach ($name in @($TaskName, $ReviewerTaskName, $SelfRewriteTaskName)) {
        try { Stop-ScheduledTask -TaskName $name -ErrorAction Stop } catch { }
    }
    Start-Sleep -Seconds 2
    Stop-SupplyOrphan -Root $Root
    Stop-SupplyOrphan -Root $Root -HolderRelative 'reviewer\review.holder.json' `
        -LockRelative 'reviewer\review.lock' `
        -Pattern 'daily_supply_auto_review\.py' -Label 'auto reviewer'
    if ($selfRewriteProvisioned) {
        Stop-SupplyOrphan -Root $SelfRewriteRoot -HolderRelative 'auto.lock' `
            -LockRelative 'auto.lock' `
            -Pattern 'self_rewrite_operator\.py' -Label 'self-rewrite watch'
    }
    Start-ScheduledTask -TaskName $ReviewerTaskName
    Start-ScheduledTask -TaskName $TaskName
    if ($selfRewriteProvisioned) { Start-ScheduledTask -TaskName $SelfRewriteTaskName }
    # "Started" must mean live holders appeared, not just task launches.
    $holders = @(
        @{ Label = 'Supply resident'; File = (Join-Path $Root 'issuer\ledger.holder.json');
           Log = (Join-Path $Root 'issuer\supply.log') },
        @{ Label = 'Auto reviewer'; File = (Join-Path $Root 'reviewer\review.holder.json');
           Log = (Join-Path $Root 'reviewer\reviewer.log') }
    )
    if ($selfRewriteProvisioned) {
        $holders += @{ Label = 'Self-rewrite watch'; File = (Join-Path $SelfRewriteRoot 'auto.lock');
                       Log = (Join-Path $SelfRewriteRoot 'self-rewrite.log'); PlainPid = $true; RootCheck = $SelfRewriteRoot }
    }
    foreach ($entry in $holders) {
        $deadline = (Get-Date).AddSeconds(60)
        $alive = $false
        while ((Get-Date) -lt $deadline) {
            Start-Sleep -Seconds 3
            if (Test-Path -LiteralPath $entry.File -PathType Leaf) {
                try {
                    if ($entry.PlainPid) {
                        $holderPid = [int]((Get-Content -LiteralPath $entry.File -Raw -Encoding UTF8).Trim())
                        $holder = @{ pid = $holderPid; started_at = '' }
                    } else {
                        $holder = Get-Content -LiteralPath $entry.File -Raw -Encoding UTF8 | ConvertFrom-Json
                    }
                    $holderProc = if ($holder.pid) {
                        Get-CimInstance Win32_Process -Filter "ProcessId = $($holder.pid)" -ErrorAction SilentlyContinue
                    }
                    # Alive is not enough: the pid must be this deployment's
                    # resident (script + root on its command line).
                    if ($holderProc -and $holderProc.CommandLine -like "*$(if ($entry.RootCheck) { $entry.RootCheck } else { $Root })*") {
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
    Write-Output "Started residents. Check with Status-Supply.ps1."
}
