# Stop the resident evaluation supply and automatic reviewer tasks.
# Stopping supply never harms EVA: requests wait, then hold after the wait
# limit, and revive when material arrives after supply resumes.
[CmdletBinding()]
param(
    [string]$TaskName = 'EVA-Evaluation-Supply',
    [string]$ReviewerTaskName = 'EVA-Evaluation-Reviewer',
    [string]$SelfRewriteRoot = '',
    [string]$SelfRewriteTaskName = 'EVA-SelfRewrite-Watch',
    [string]$Root = 'D:\EVA\EVA-Eval',
    [string]$Repo = ''
)

$ErrorActionPreference = 'Stop'
# One relative-path rule for every EVA entry point: relative paths
# resolve against the repository root, never the caller's cwd and
# never the script's own folder (this script used to resolve against
# work\operator, unlike every other operator entry point).
# Absolute paths are untouched.
$repoBase = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..\..'))
if (-not $Repo) { $Repo = $repoBase }
elseif (-not [IO.Path]::IsPathRooted($Repo)) { $Repo = [IO.Path]::GetFullPath((Join-Path $repoBase $Repo)) }
$rootRelativeArg = if (-not [IO.Path]::IsPathRooted($Root)) { $Root } else { '' }
if ($rootRelativeArg) { $Root = [IO.Path]::GetFullPath((Join-Path $Repo $Root)) }
if (-not $SelfRewriteRoot) { $SelfRewriteRoot = Join-Path $Root 'self-rewrite' }
elseif (-not [IO.Path]::IsPathRooted($SelfRewriteRoot)) { $SelfRewriteRoot = [IO.Path]::GetFullPath((Join-Path $Repo $SelfRewriteRoot)) }
Write-Output "=== Supply stop target: repo=$Repo root=$Root selfRewriteRoot=$SelfRewriteRoot ==="
if ($rootRelativeArg -and -not (Test-Path -LiteralPath $Root -PathType Container)) {
    $legacyRoot = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot $rootRelativeArg))
    if (Test-Path -LiteralPath $legacyRoot -PathType Container) {
        Write-Warning ("Relative -Root now resolves against the repository root: $Root " +
            "(not found). A folder exists at the old script-folder location: " +
            "$legacyRoot. Pass that absolute path if that is the deployment to stop.")
    }
}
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
foreach ($name in @($TaskName, $ReviewerTaskName, $SelfRewriteTaskName)) {
    $task = Get-ScheduledTask -TaskName $name -ErrorAction SilentlyContinue
    if (-not $task) {
        Write-Output "Scheduled task $name is not registered."
    } elseif ($task.State -eq 'Running') {
        Stop-ScheduledTask -TaskName $name
        Write-Output "Stop requested for $name."
    } else {
        Write-Output "$name is not running (state: $($task.State))."
    }
}
Stop-SupplyOrphan -Root $Root
Stop-SupplyOrphan -Root $Root -HolderRelative 'reviewer\review.holder.json' `
    -LockRelative 'reviewer\review.lock' `
    -Pattern 'daily_supply_auto_review\.py' -Label 'auto reviewer'
if (Test-Path -LiteralPath $SelfRewriteRoot -PathType Container) {
    Stop-SupplyOrphan -Root $SelfRewriteRoot -HolderRelative 'auto.lock' `
        -LockRelative 'auto.lock' `
        -Pattern 'self_rewrite_operator\.py' -Label 'self-rewrite watch'
}
foreach ($name in @($TaskName, $ReviewerTaskName, $SelfRewriteTaskName)) {
    $task = Get-ScheduledTask -TaskName $name -ErrorAction SilentlyContinue
    if ($task) {
        $task | Select-Object TaskName, State | Format-List
    }
}
