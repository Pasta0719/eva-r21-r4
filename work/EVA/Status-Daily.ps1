[CmdletBinding()]
param([string]$Profile = "")

$ErrorActionPreference = "Stop"
# Relative -Profile resolves against this script's folder (same rule as
# Start-Daily.ps1), never the caller's cwd.
if (-not $Profile) {
    $Profile = Join-Path $PSScriptRoot "daily-profile"
    Write-Warning "No -Profile given; using default profile $Profile."
} elseif (-not [IO.Path]::IsPathRooted($Profile)) {
    $Profile = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot $Profile))
}
if (-not (Test-Path -LiteralPath (Join-Path $Profile "daily-profile.json") -PathType Leaf)) {
    throw "Not a daily profile (no daily-profile.json): $Profile. Check -Profile."
}
$state = Join-Path $Profile "daily-status.json"
if (-not (Test-Path -LiteralPath $state -PathType Leaf)) {
    throw "No daily runtime status exists at $state. Check -Profile (resolved: $Profile)."
}
$receipt = Get-Content -Raw -Encoding UTF8 -LiteralPath $state | ConvertFrom-Json
$observed = $receipt.stage
$ageSeconds = $null
try {
    $ageSeconds = [int]((Get-Date) - [DateTimeOffset]::Parse($receipt.at).LocalDateTime).TotalSeconds
} catch { $observed = "status_unreadable_timestamp" }
if ($receipt.stage -eq "running") {
    $proc = Get-CimInstance Win32_Process -Filter "ProcessId = $($receipt.pid)" -ErrorAction SilentlyContinue
    if (-not $proc) {
        $observed = "process_missing"
    } elseif ($proc.CommandLine -and $proc.CommandLine -notlike "*$Profile*" -and
            $proc.CommandLine -notmatch '-m\s+eva') {
        # The pid was reused by an unrelated process; do not call it EVA.
        $observed = "pid_reused_by_other_process"
    } elseif ($null -ne $ageSeconds -and $ageSeconds -gt 120) {
        # Daily rewrites status every ~2s; an old timestamp with a live
        # pid means the loop is hung, not healthy.
        $observed = "stale_status_possible_hang"
    }
}
$receipt | Add-Member -NotePropertyName observed -NotePropertyValue $observed -Force
$receipt | Add-Member -NotePropertyName status_age_seconds -NotePropertyValue $ageSeconds -Force
$receipt | Add-Member -NotePropertyName profile -NotePropertyValue $Profile -Force
$receipt | ConvertTo-Json -Depth 6
$code = if ($observed -eq "running" -or $observed -eq "stopped") { 0 } else { 1 }
$global:LASTEXITCODE = $code
# exit only when run as a child process / -File, not dot-sourced interactively.
if ($env:EVA_SUPPLY_CHILD -eq '1' -or (Get-PSCallStack).Count -le 1) { exit $code }
