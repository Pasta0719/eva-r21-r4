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
$settings = New-ScheduledTaskSettingsSet -RestartCount 999 `
    -RestartInterval (New-TimeSpan -Minutes 1) `
    -ExecutionTimeLimit (New-TimeSpan -Seconds 0) `
    -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
Register-ScheduledTask -TaskName $TaskName -Action $action `
    -Trigger $trigger -Settings $settings -Force | Out-Null
Write-Output "Registered $TaskName (profile=$Profile root=$Root)."
if ($Start) {
    # Replace any running instance: an old process keeps old code and the
    # old profile/root, and the single-instance lock would refuse the new
    # one, so re-registering alone never took effect.
    try { Stop-ScheduledTask -TaskName $TaskName -ErrorAction Stop } catch { }
    Start-Sleep -Seconds 2
    Start-ScheduledTask -TaskName $TaskName
    Write-Output "Started $TaskName. Check with Status-Supply.ps1."
}
