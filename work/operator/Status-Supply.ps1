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
$lock = Join-Path $Root 'issuer\ledger.lock'
if (Test-Path -LiteralPath $lock -PathType Leaf) {
    Write-Output "Supply lock pid: $((Get-Content -LiteralPath $lock -Raw).Trim())"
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
