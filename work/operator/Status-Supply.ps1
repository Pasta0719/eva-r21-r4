# Status of the resident evaluation supply: scheduled task, lock, log tail.
# With -Check, also runs the static deployment check (daily_supply_check.py,
# including reference-drift display).
[CmdletBinding()]
param(
    [string]$Profile = '',
    [string]$Root = 'C:\EVA-Eval',
    [string]$Repo = '',
    [string]$Python = '',
    [string]$TaskName = 'EVA-Evaluation-Supply',
    [switch]$Check
)

$ErrorActionPreference = 'Stop'
if (-not $Repo) { $Repo = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..\..')) }
# Default matches Start-Daily.ps1's default profile; pass -Profile explicitly for any other profile.
if (-not $Profile) { $Profile = Join-Path $Repo 'work\EVA\daily-profile' }
$task = Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
if ($task) {
    $info = Get-ScheduledTaskInfo -TaskName $TaskName
    [pscustomobject]@{
        TaskName       = $TaskName
        State          = $task.State
        LastRunTime    = $info.LastRunTime
        LastTaskResult = $info.LastTaskResult
        NextRunTime    = $info.NextRunTime
    } | Format-List
} else {
    Write-Output "Scheduled task $TaskName is not registered (Register-Supply.ps1)."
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
            Write-Output 'WARNING: resident supply started before the current supply code; it is running stale code. Re-run Register-Supply.ps1 -Start to replace it.'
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
if ($Check) {
    if (-not $Python) { $Python = Join-Path $Repo 'work\EVA\.venv\Scripts\python.exe' }
    $env:PYTHONPATH = "$(Join-Path $Repo 'work\EVA');$(Join-Path $Repo 'work\operator')"
    & $Python -B -X utf8 (Join-Path $Repo 'work\operator\daily_supply_check.py') `
        --root $Root --profile $Profile
    exit $LASTEXITCODE
}
