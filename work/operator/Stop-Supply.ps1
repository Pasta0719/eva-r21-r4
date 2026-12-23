# Stop the resident evaluation supply scheduled task.
# Stopping supply never harms EVA: requests wait, then hold after the wait
# limit, and revive when material arrives after supply resumes.
[CmdletBinding()]
param(
    [string]$TaskName = 'EVA-Evaluation-Supply'
)

$ErrorActionPreference = 'Stop'
$task = Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
if (-not $task) {
    Write-Output "Scheduled task $TaskName is not registered."
    return
}
if ($task.State -eq 'Running') {
    Stop-ScheduledTask -TaskName $TaskName
    Write-Output "Stop requested for $TaskName."
} else {
    Write-Output "$TaskName is not running (state: $($task.State))."
}
Get-ScheduledTask -TaskName $TaskName |
    Select-Object TaskName, State | Format-List
