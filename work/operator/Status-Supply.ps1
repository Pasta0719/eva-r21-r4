# Status of the resident evaluation supply and automatic reviewer:
# scheduled tasks, holders, log tails.
# With -Check, also runs the static deployment check (daily_supply_check.py,
# including reference-drift display).
[CmdletBinding()]
param(
    [string]$Profile = '',
    [string]$Root = 'D:\EVA\EVA-Eval',
    [string]$Repo = '',
    [string]$Python = '',
    [string]$TaskName = 'EVA-Evaluation-Supply',
    [string]$ReviewerTaskName = 'EVA-Evaluation-Reviewer',
    [string]$SelfRewriteRoot = '',
    [string]$SelfRewriteTaskName = 'EVA-SelfRewrite-Watch',
    [switch]$Check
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
if (-not $SelfRewriteRoot) { $SelfRewriteRoot = Join-Path $Root 'self-rewrite' }
elseif (-not [IO.Path]::IsPathRooted($SelfRewriteRoot)) { $SelfRewriteRoot = [IO.Path]::GetFullPath((Join-Path $Repo $SelfRewriteRoot)) }
$selfRewriteProvisioned = Test-Path -LiteralPath $SelfRewriteRoot -PathType Container
Write-Output "=== Supply target: repo=$Repo profile=$Profile root=$Root selfRewriteRoot=$SelfRewriteRoot ==="
$requestFile = Join-Path $Profile 'evaluation-requests.json'
$failures = @()
# A resident between restarts is WAITING, not FAIL: either the task
# has a restart scheduled (Ready/Queued with a future NextRunTime)
# or its Start-*.ps1 wrapper is sleeping between attempts (recent
# 'wrapper: resident exited' line in its log).  Only a resident with
# no restart coming is a failure.
$waiting = @()
$taskWaiting = @{}
$supplyLog = Join-Path $Root 'issuer\supply.log'
$reviewerLog = Join-Path $Root 'reviewer\reviewer.log'
$selfRewriteLog = Join-Path $SelfRewriteRoot 'self-rewrite.log'
function Test-WrapperRestartWaiting([string]$LogPath) {
    if (-not (Test-Path -LiteralPath $LogPath -PathType Leaf)) { return $false }
    $item = Get-Item -LiteralPath $LogPath
    if (((Get-Date) - $item.LastWriteTime).TotalMinutes -gt 20) { return $false }
    $tail = Get-Content -LiteralPath $LogPath -Tail 5 -Encoding UTF8 -ErrorAction SilentlyContinue
    return [bool]($tail -match 'wrapper: resident exited')
}
function Get-LogAgeMinutes([string]$LogPath) {
    if (-not (Test-Path -LiteralPath $LogPath -PathType Leaf)) { return $null }
    return ((Get-Date) - (Get-Item -LiteralPath $LogPath).LastWriteTime).TotalMinutes
}
# A live pid is not proof of life: a wedged resident keeps its holder
# and passes pid checks while doing nothing.  Supply/reviewer logs
# get a heartbeat line at least every ~10 minutes (ChangeLogger),
# self-rewrite logs every cycle (~30s); older than the limit while
# the holder is alive means wedged, not healthy.
function Test-LogFresh([string]$Label, [string]$LogPath, [double]$LimitMinutes, [bool]$Alive) {
    if (-not $Alive) { return }
    $age = Get-LogAgeMinutes $LogPath
    if ($null -eq $age) {
        $script:failures += "$Label log missing while resident is alive"
        Write-Output "FAIL: $Label log missing while its resident holder is alive: $LogPath"
    } elseif ($age -gt $LimitMinutes) {
        $script:failures += "$Label resident may be wedged (log stale)"
        Write-Output ("FAIL: $Label resident holder is alive but its log has not " +
            "updated for $([int]$age) minutes (limit $LimitMinutes): $LogPath. " +
            "The resident may be wedged; restart it with Register-Supply.ps1 -Start.")
    } else {
        Write-Output "$Label log updated $([int]$age) minute(s) ago."
    }
}
function Test-HolderAlive([string]$File, [bool]$PlainPid, [string]$RootCheck) {
    if (-not (Test-Path -LiteralPath $File -PathType Leaf)) { return $false }
    try {
        $holderPid = if ($PlainPid) {
            [int]((Get-Content -LiteralPath $File -Raw -Encoding UTF8).Trim())
        } else {
            (Get-Content -LiteralPath $File -Raw -Encoding UTF8 | ConvertFrom-Json).pid
        }
        if (-not $holderPid) { return $false }
        $cim = Get-CimInstance Win32_Process -Filter "ProcessId = $holderPid" -ErrorAction SilentlyContinue
        return [bool]($cim -and $cim.CommandLine -like "*$RootCheck*")
    } catch { return $false }
}
# A resident can be alive under a replacement wrapper while its own
# task is idle (takeover yield); that is running, not failed.
$holderAlive = @{
    $TaskName = Test-HolderAlive (Join-Path $Root 'issuer\ledger.holder.json') $false $Root
    $ReviewerTaskName = Test-HolderAlive (Join-Path $Root 'reviewer\review.holder.json') $false $Root
    $SelfRewriteTaskName = Test-HolderAlive (Join-Path $SelfRewriteRoot 'auto.lock') $true $SelfRewriteRoot
}
if (Test-Path -LiteralPath $requestFile -PathType Leaf) {
    try {
        $requestCount = @((Get-Content -LiteralPath $requestFile -Raw -Encoding UTF8 |
            ConvertFrom-Json).requests).Count
        Write-Output "Evaluation requests: $requestCount ($requestFile)"
    } catch { $failures += "evaluation-requests.json unreadable" }
} else {
    $failures += "evaluation-requests.json missing: $requestFile (wrong -Profile?)"
    Write-Output "FAIL: evaluation-requests.json missing: $requestFile (wrong -Profile?)"
}
$taskNames = @($TaskName, $ReviewerTaskName)
if ($selfRewriteProvisioned) { $taskNames += $SelfRewriteTaskName }
foreach ($name in $taskNames) {
    $task = Get-ScheduledTask -TaskName $name -ErrorAction SilentlyContinue
    if ($task) {
        $info = Get-ScheduledTaskInfo -TaskName $name
        [pscustomobject]@{
            TaskName       = $name
            State          = $task.State
            LastRunTime    = $info.LastRunTime
            LastTaskResult = $info.LastTaskResult
            NextRunTime    = $info.NextRunTime
        } | Format-List
        $restartScheduled = $task.State -in @('Ready', 'Queued') -and
            $info.NextRunTime -and $info.NextRunTime -gt (Get-Date)
        $taskWaiting[$name] = [bool]$restartScheduled
        if ($task.State -ne 'Running') {
            if ($restartScheduled) {
                $waiting += "scheduled task $name restart scheduled at $($info.NextRunTime)"
                Write-Output "WAITING: Scheduled task $name is between restarts (state: $($task.State), next run $($info.NextRunTime))."
            } elseif ($holderAlive[$name]) {
                Write-Output "Scheduled task $name is not running (state: $($task.State)), but its resident holder is alive under another wrapper."
            } else {
                $failures += "scheduled task $name is not running (state: $($task.State))"
                Write-Output "FAIL: Scheduled task $name is not running (state: $($task.State)). Start it with Register-Supply.ps1 -Start."
            }
        }
        if ($info.LastTaskResult -eq 267009) {
            Write-Output 'LastTaskResult 267009 means: task is currently running.'
        } elseif ($info.LastTaskResult -ne 0 -and $task.State -ne 'Running') {
            if ($restartScheduled -or $holderAlive[$name]) {
                Write-Output "WAITING: LastTaskResult $($info.LastTaskResult) is the exit being restarted from (0 = success)."
            } else {
                $failures += "scheduled task $name last run failed with code $($info.LastTaskResult)"
                Write-Output "FAIL: LastTaskResult $($info.LastTaskResult) means: last run ended with that code (0 = success)."
            }
        }
    } else {
        $failures += "scheduled task $name not registered"
        Write-Output "FAIL: Scheduled task $name is not registered (Register-Supply.ps1)."
    }
}
$holderFile = Join-Path $Root 'issuer\ledger.holder.json'
$supplyWaiting = $taskWaiting[$TaskName] -or (Test-WrapperRestartWaiting $supplyLog)
if (-not (Test-Path -LiteralPath $holderFile -PathType Leaf)) {
    if ($supplyWaiting) {
        $waiting += 'supply resident restart waiting'
        Write-Output "WAITING: Supply holder absent while a restart is pending: $holderFile."
    } else {
        $failures += 'supply holder missing (resident not running)'
        Write-Output "FAIL: Supply holder absent: $holderFile (resident not running)."
    }
} else {
    try {
        $holder = Get-Content -LiteralPath $holderFile -Raw -Encoding UTF8 | ConvertFrom-Json
        $proc = Get-Process -Id $holder.pid -ErrorAction SilentlyContinue
        Write-Output "Supply holder pid: $($holder.pid) started_at: $($holder.started_at) alive: $([bool]$proc)"
        if (-not $proc) {
            if ($supplyWaiting) {
                $waiting += 'supply resident restart waiting'
                Write-Output 'WAITING: Supply resident is between restarts.'
            } else {
                $failures += 'supply resident process is dead'
                Write-Output 'FAIL: Supply resident process is dead.'
            }
        } else {
            $cim = Get-CimInstance Win32_Process -Filter "ProcessId = $($holder.pid)" -ErrorAction SilentlyContinue
            if ($cim -and $cim.CommandLine -notlike "*$Root*") {
                $failures += 'supply holder pid belongs to a different deployment'
                Write-Output 'FAIL: Supply holder pid command line does not reference this root; pid may have been reused.'
            }
        }
        $supplyScript = Join-Path $Repo 'work\operator\daily_evaluation_supply.py'
        if ($proc -and (Test-Path -LiteralPath $supplyScript -PathType Leaf) -and
                $proc.StartTime -lt (Get-Item -LiteralPath $supplyScript).LastWriteTime) {
            $failures += 'resident supply is running stale code'
            Write-Output 'FAIL: resident supply started before the current supply code; it is running stale code. Re-run Register-Supply.ps1 -Start to replace it.'
        }
    } catch {
        $failures += 'supply holder file unreadable'
        Write-Output "FAIL: Supply holder file unreadable: $holderFile"
    }
}
Test-LogFresh 'Supply' $supplyLog 20 $holderAlive[$TaskName]
if (Test-Path -LiteralPath $supplyLog -PathType Leaf) {
    Write-Output '--- supply.log (tail) ---'
    Get-Content -LiteralPath $supplyLog -Tail 10 -Encoding UTF8
} else {
    Write-Output "No supply log yet: $supplyLog"
}
$reviewerHolderFile = Join-Path $Root 'reviewer\review.holder.json'
$reviewerWaiting = $taskWaiting[$ReviewerTaskName] -or (Test-WrapperRestartWaiting $reviewerLog)
if (Test-Path -LiteralPath $reviewerHolderFile -PathType Leaf) {
    try {
        $reviewerHolder = Get-Content -LiteralPath $reviewerHolderFile -Raw -Encoding UTF8 | ConvertFrom-Json
        $reviewerProc = Get-Process -Id $reviewerHolder.pid -ErrorAction SilentlyContinue
        Write-Output "Auto reviewer holder pid: $($reviewerHolder.pid) started_at: $($reviewerHolder.started_at) alive: $([bool]$reviewerProc)"
        if (-not $reviewerProc) {
            if ($reviewerWaiting) {
                $waiting += 'auto reviewer restart waiting'
                Write-Output 'WAITING: Auto reviewer is between restarts.'
            } else {
                $failures += 'auto reviewer process is dead'
                Write-Output 'FAIL: Auto reviewer process is dead.'
            }
        } else {
            $reviewerCim = Get-CimInstance Win32_Process -Filter "ProcessId = $($reviewerHolder.pid)" -ErrorAction SilentlyContinue
            if ($reviewerCim -and $reviewerCim.CommandLine -notlike "*$Root*") {
                $failures += 'auto reviewer holder pid belongs to a different deployment'
                Write-Output 'FAIL: Auto reviewer holder pid command line does not reference this root.'
            }
        }
        $reviewerScript = Join-Path $Repo 'work\operator\daily_supply_auto_review.py'
        if ($reviewerProc -and (Test-Path -LiteralPath $reviewerScript -PathType Leaf) -and
                $reviewerProc.StartTime -lt (Get-Item -LiteralPath $reviewerScript).LastWriteTime) {
            $failures += 'auto reviewer is running stale code'
            Write-Output 'FAIL: auto reviewer started before the current reviewer code; it is running stale code. Re-run Register-Supply.ps1 -Start to replace it.'
        }
    } catch {
        $failures += 'auto reviewer holder file unreadable'
        Write-Output "FAIL: Auto reviewer holder file unreadable: $reviewerHolderFile"
    }
} else {
    if ($reviewerWaiting) {
        $waiting += 'auto reviewer restart waiting'
        Write-Output "WAITING: Auto reviewer holder absent while a restart is pending: $reviewerHolderFile."
    } else {
        $failures += 'auto reviewer holder missing (resident not running)'
        Write-Output "FAIL: Auto reviewer holder absent: $reviewerHolderFile (resident not running)."
    }
}
Test-LogFresh 'Auto reviewer' $reviewerLog 20 $holderAlive[$ReviewerTaskName]
if (Test-Path -LiteralPath $reviewerLog -PathType Leaf) {
    Write-Output '--- reviewer.log (tail) ---'
    Get-Content -LiteralPath $reviewerLog -Tail 10 -Encoding UTF8
} else {
    Write-Output "No auto reviewer log yet: $reviewerLog"
}
if ($selfRewriteProvisioned) {
    $selfRewriteLock = Join-Path $SelfRewriteRoot 'auto.lock'
    $selfRewriteWaiting = $taskWaiting[$SelfRewriteTaskName] -or (Test-WrapperRestartWaiting $selfRewriteLog)
    if (-not (Test-Path -LiteralPath $selfRewriteLock -PathType Leaf)) {
        if ($selfRewriteWaiting) {
            $waiting += 'self-rewrite watch restart waiting'
            Write-Output "WAITING: Self-rewrite watch lock absent while a restart is pending: $selfRewriteLock."
        } else {
            $failures += 'self-rewrite watch holder missing (resident not running)'
            Write-Output "FAIL: Self-rewrite watch lock absent: $selfRewriteLock (resident not running)."
        }
    } else {
        try {
            $selfRewritePid = [int]((Get-Content -LiteralPath $selfRewriteLock -Raw -Encoding UTF8).Trim())
            $selfRewriteProc = Get-Process -Id $selfRewritePid -ErrorAction SilentlyContinue
            Write-Output "Self-rewrite watch pid: $selfRewritePid alive: $([bool]$selfRewriteProc)"
            if (-not $selfRewriteProc) {
                if ($selfRewriteWaiting) {
                    $waiting += 'self-rewrite watch restart waiting'
                    Write-Output 'WAITING: Self-rewrite watch is between restarts.'
                } else {
                    $failures += 'self-rewrite watch process is dead'
                    Write-Output 'FAIL: Self-rewrite watch process is dead.'
                }
            }
        } catch {
            $failures += 'self-rewrite watch lock unreadable'
            Write-Output "FAIL: Self-rewrite watch lock unreadable: $selfRewriteLock"
        }
    }
    Test-LogFresh 'Self-rewrite watch' $selfRewriteLog 5 $holderAlive[$SelfRewriteTaskName]
    if (Test-Path -LiteralPath $selfRewriteLog -PathType Leaf) {
        Write-Output '--- self-rewrite.log (tail) ---'
        Get-Content -LiteralPath $selfRewriteLog -Tail 10 -Encoding UTF8
    } else {
        Write-Output "No self-rewrite log yet: $selfRewriteLog"
    }
}
$checkCode = 0
if ($Check) {
    if (-not $Python) { $Python = Join-Path $Repo 'work\EVA\.venv\Scripts\python.exe' }
    elseif (-not [IO.Path]::IsPathRooted($Python)) { $Python = [IO.Path]::GetFullPath((Join-Path $Repo $Python)) }
    if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) {
        $failures += "venv python not found: $Python"
    } else {
        $env:PYTHONPATH = "$(Join-Path $Repo 'work\EVA');$(Join-Path $Repo 'work\operator')"
        & $Python -B -X utf8 (Join-Path $Repo 'work\operator\daily_supply_check.py') `
            --root $Root --profile $Profile
        $checkCode = $LASTEXITCODE
    }
}
$resultCode = if ($failures.Count -gt 0 -or $checkCode -ne 0) { 1 } else { 0 }
if ($resultCode -ne 0) {
    Write-Output "RESULT: FAIL ($($failures -join '; '))"
} elseif ($waiting.Count -gt 0) {
    # Restart is already scheduled/in progress: distinct from FAIL
    # (exit 0), but named so nobody reads it as fully healthy.
    Write-Output "RESULT: WAITING ($($waiting -join '; '))"
} else {
    Write-Output 'RESULT: OK'
}
$global:LASTEXITCODE = $resultCode
# exit only when run as a child process / -File (call stack depth 1), so
# an interactive dot-source keeps its console but automation gets a code.
if ($env:EVA_SUPPLY_CHILD -eq '1' -or (Get-PSCallStack).Count -le 1) { exit $resultCode }
