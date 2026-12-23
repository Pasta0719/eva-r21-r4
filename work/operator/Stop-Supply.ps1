# Stop the resident evaluation supply scheduled task.
# Stopping supply never harms EVA: requests wait, then hold after the wait
# limit, and revive when material arrives after supply resumes.
[CmdletBinding()]
param(
    [string]$TaskName = 'EVA-Evaluation-Supply',
    [string]$Root = 'C:\EVA-Eval'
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
$task = Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
if (-not $task) {
    Write-Output "Scheduled task $TaskName is not registered."
} elseif ($task.State -eq 'Running') {
    Stop-ScheduledTask -TaskName $TaskName
    Write-Output "Stop requested for $TaskName."
} else {
    Write-Output "$TaskName is not running (state: $($task.State))."
}
Stop-SupplyOrphan -Root $Root
if ($task) {
    Get-ScheduledTask -TaskName $TaskName |
        Select-Object TaskName, State | Format-List
}
