# Status of the resident evaluation supply and automatic reviewer:
# scheduled tasks, holders, log tails.
# With -Check, also runs the static deployment check (daily_supply_check.py,
# including reference-drift display).
[CmdletBinding()]
param(
    [string]$Profile = '',
    [string]$Root = 'C:\EVA-Eval',
    [string]$Repo = '',
    [string]$Python = '',
    [string]$TaskName = 'EVA-Evaluation-Supply',
    [string]$ReviewerTaskName = 'EVA-Evaluation-Reviewer',
    [string]$SelfRewriteRoot = '',
    [string]$SelfRewriteTaskName = 'EVA-SelfRewrite-Watch',
    [switch]$Check
)

$ErrorActionPreference = 'Stop'
if (-not $Repo) { $Repo = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..\..')) }
# Default matches Start-Daily.ps1's default profile; pass -Profile explicitly for any other profile.
if (-not $Profile) { $Profile = Join-Path $Repo 'work\EVA\daily-profile' }
elseif (-not [IO.Path]::IsPathRooted($Profile)) { $Profile = [IO.Path]::GetFullPath((Join-Path $Repo $Profile)) }
if (-not [IO.Path]::IsPathRooted($Root)) { $Root = [IO.Path]::GetFullPath((Join-Path $Repo $Root)) }
if (-not $SelfRewriteRoot) { $SelfRewriteRoot = Join-Path $Root 'self-rewrite' }
elseif (-not [IO.Path]::IsPathRooted($SelfRewriteRoot)) { $SelfRewriteRoot = [IO.Path]::GetFullPath((Join-Path $Repo $SelfRewriteRoot)) }
$selfRewriteProvisioned = Test-Path -LiteralPath $SelfRewriteRoot -PathType Container
Write-Output "=== Supply target: profile=$Profile root=$Root ==="
$requestFile = Join-Path $Profile 'evaluation-requests.json'
$failures = @()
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
        if ($task.State -ne 'Running') {
            $failures += "scheduled task $name is not running (state: $($task.State))"
            Write-Output "FAIL: Scheduled task $name is not running (state: $($task.State)). Start it with Register-Supply.ps1 -Start."
        }
        if ($info.LastTaskResult -eq 267009) {
            Write-Output 'LastTaskResult 267009 means: task is currently running.'
        } elseif ($info.LastTaskResult -ne 0 -and $task.State -ne 'Running') {
            $failures += "scheduled task $name last run failed with code $($info.LastTaskResult)"
            Write-Output "FAIL: LastTaskResult $($info.LastTaskResult) means: last run ended with that code (0 = success)."
        }
    } else {
        $failures += "scheduled task $name not registered"
        Write-Output "FAIL: Scheduled task $name is not registered (Register-Supply.ps1)."
    }
}
$holderFile = Join-Path $Root 'issuer\ledger.holder.json'
if (-not (Test-Path -LiteralPath $holderFile -PathType Leaf)) {
    $failures += 'supply holder missing (resident not running)'
    Write-Output "FAIL: Supply holder absent: $holderFile (resident not running)."
} else {
    try {
        $holder = Get-Content -LiteralPath $holderFile -Raw -Encoding UTF8 | ConvertFrom-Json
        $proc = Get-Process -Id $holder.pid -ErrorAction SilentlyContinue
        Write-Output "Supply holder pid: $($holder.pid) started_at: $($holder.started_at) alive: $([bool]$proc)"
        if (-not $proc) {
            $failures += 'supply resident process is dead'
            Write-Output 'FAIL: Supply resident process is dead.'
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
$log = Join-Path $Root 'issuer\supply.log'
if (Test-Path -LiteralPath $log -PathType Leaf) {
    Write-Output '--- supply.log (tail) ---'
    Get-Content -LiteralPath $log -Tail 10 -Encoding UTF8
} else {
    Write-Output "No supply log yet: $log"
}
$reviewerHolderFile = Join-Path $Root 'reviewer\review.holder.json'
if (Test-Path -LiteralPath $reviewerHolderFile -PathType Leaf) {
    try {
        $reviewerHolder = Get-Content -LiteralPath $reviewerHolderFile -Raw -Encoding UTF8 | ConvertFrom-Json
        $reviewerProc = Get-Process -Id $reviewerHolder.pid -ErrorAction SilentlyContinue
        Write-Output "Auto reviewer holder pid: $($reviewerHolder.pid) started_at: $($reviewerHolder.started_at) alive: $([bool]$reviewerProc)"
        if (-not $reviewerProc) {
            $failures += 'auto reviewer process is dead'
            Write-Output 'FAIL: Auto reviewer process is dead.'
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
    $failures += 'auto reviewer holder missing (resident not running)'
    Write-Output "FAIL: Auto reviewer holder absent: $reviewerHolderFile (resident not running)."
}
$reviewerLog = Join-Path $Root 'reviewer\reviewer.log'
if (Test-Path -LiteralPath $reviewerLog -PathType Leaf) {
    Write-Output '--- reviewer.log (tail) ---'
    Get-Content -LiteralPath $reviewerLog -Tail 10 -Encoding UTF8
} else {
    Write-Output "No auto reviewer log yet: $reviewerLog"
}
if ($selfRewriteProvisioned) {
    $selfRewriteLock = Join-Path $SelfRewriteRoot 'auto.lock'
    if (-not (Test-Path -LiteralPath $selfRewriteLock -PathType Leaf)) {
        $failures += 'self-rewrite watch holder missing (resident not running)'
        Write-Output "FAIL: Self-rewrite watch lock absent: $selfRewriteLock (resident not running)."
    } else {
        try {
            $selfRewritePid = [int]((Get-Content -LiteralPath $selfRewriteLock -Raw -Encoding UTF8).Trim())
            $selfRewriteProc = Get-Process -Id $selfRewritePid -ErrorAction SilentlyContinue
            Write-Output "Self-rewrite watch pid: $selfRewritePid alive: $([bool]$selfRewriteProc)"
            if (-not $selfRewriteProc) {
                $failures += 'self-rewrite watch process is dead'
                Write-Output 'FAIL: Self-rewrite watch process is dead.'
            }
        } catch {
            $failures += 'self-rewrite watch lock unreadable'
            Write-Output "FAIL: Self-rewrite watch lock unreadable: $selfRewriteLock"
        }
    }
    $selfRewriteLog = Join-Path $SelfRewriteRoot 'self-rewrite.log'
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
} else {
    Write-Output 'RESULT: OK'
}
$global:LASTEXITCODE = $resultCode
# exit only when run as a child process / -File (call stack depth 1), so
# an interactive dot-source keeps its console but automation gets a code.
if ($env:EVA_SUPPLY_CHILD -eq '1' -or (Get-PSCallStack).Count -le 1) { exit $resultCode }
