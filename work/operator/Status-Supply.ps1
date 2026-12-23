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
    [switch]$Check
)

$ErrorActionPreference = 'Stop'
if (-not $Repo) { $Repo = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..\..')) }
# Default matches Start-Daily.ps1's default profile; pass -Profile explicitly for any other profile.
if (-not $Profile) { $Profile = Join-Path $Repo 'work\EVA\daily-profile' }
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
foreach ($name in @($TaskName, $ReviewerTaskName)) {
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
        if ($info.LastTaskResult -eq 267009) {
            Write-Output 'LastTaskResult 267009 means: task is currently running.'
        } elseif ($info.LastTaskResult -ne 0) {
            Write-Output "LastTaskResult $($info.LastTaskResult) means: last run ended with that code (0 = success)."
        }
    } else {
        $failures += "scheduled task $name not registered"
        Write-Output "FAIL: Scheduled task $name is not registered (Register-Supply.ps1)."
    }
}
$holderFile = Join-Path $Root 'issuer\ledger.holder.json'
if (Test-Path -LiteralPath $holderFile -PathType Leaf) {
    try {
        $holder = Get-Content -LiteralPath $holderFile -Raw -Encoding UTF8 | ConvertFrom-Json
        $proc = Get-Process -Id $holder.pid -ErrorAction SilentlyContinue
        Write-Output "Supply holder pid: $($holder.pid) started_at: $($holder.started_at) alive: $([bool]$proc)"
        $supplyScript = Join-Path $Repo 'work\operator\daily_evaluation_supply.py'
        if ($proc -and (Test-Path -LiteralPath $supplyScript -PathType Leaf) -and
                $proc.StartTime -lt (Get-Item -LiteralPath $supplyScript).LastWriteTime) {
            $failures += 'resident supply is running stale code'
            Write-Output 'FAIL: resident supply started before the current supply code; it is running stale code. Re-run Register-Supply.ps1 -Start to replace it.'
        }
    } catch {
        Write-Output "Supply holder file unreadable: $holderFile"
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
        $reviewerScript = Join-Path $Repo 'work\operator\daily_supply_auto_review.py'
        if ($reviewerProc -and (Test-Path -LiteralPath $reviewerScript -PathType Leaf) -and
                $reviewerProc.StartTime -lt (Get-Item -LiteralPath $reviewerScript).LastWriteTime) {
            $failures += 'auto reviewer is running stale code'
            Write-Output 'FAIL: auto reviewer started before the current reviewer code; it is running stale code. Re-run Register-Supply.ps1 -Start to replace it.'
        }
    } catch {
        Write-Output "Auto reviewer holder file unreadable: $reviewerHolderFile"
    }
} else {
    Write-Output "Auto reviewer holder absent: $reviewerHolderFile"
}
$reviewerLog = Join-Path $Root 'reviewer\reviewer.log'
if (Test-Path -LiteralPath $reviewerLog -PathType Leaf) {
    Write-Output '--- reviewer.log (tail) ---'
    Get-Content -LiteralPath $reviewerLog -Tail 10 -Encoding UTF8
} else {
    Write-Output "No auto reviewer log yet: $reviewerLog"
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
if ($failures.Count -gt 0 -or $checkCode -ne 0) {
    Write-Output "RESULT: FAIL ($($failures -join '; '))"
    # exit would close an interactive console and take the output with
    # it; only set the process code when run as a child process.
    if ($env:EVA_SUPPLY_CHILD -eq '1') { exit 1 }
    $global:LASTEXITCODE = 1
} else {
    Write-Output 'RESULT: OK'
    if ($env:EVA_SUPPLY_CHILD -eq '1') { exit 0 }
}
