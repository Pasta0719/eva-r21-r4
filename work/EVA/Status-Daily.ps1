[CmdletBinding()]
param([string]$Profile = "")

$ErrorActionPreference = "Stop"
# One relative-path rule for every EVA entry point: relative paths
# resolve against the repository root, never the caller's cwd and
# never the script's own folder.  Absolute paths are untouched.
$repoRoot = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..\..'))
$profileRelativeArg = if ($Profile -and -not [IO.Path]::IsPathRooted($Profile)) { $Profile } else { "" }
if (-not $Profile) {
    $Profile = Join-Path $PSScriptRoot "daily-profile"
    Write-Warning "No -Profile given; using default profile $Profile."
} elseif (-not [IO.Path]::IsPathRooted($Profile)) {
    $Profile = [IO.Path]::GetFullPath((Join-Path $repoRoot $Profile))
}
# The resolved absolute profile is in the JSON output (profile field);
# warnings go to the warning stream so the JSON stays parseable.
Write-Warning "EVA target: repo=$repoRoot profile=$Profile"
if ($profileRelativeArg -and
        -not (Test-Path -LiteralPath (Join-Path $Profile "daily-profile.json") -PathType Leaf)) {
    $legacyProfile = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot $profileRelativeArg))
    if (Test-Path -LiteralPath (Join-Path $legacyProfile "daily-profile.json") -PathType Leaf) {
        Write-Warning ("Relative -Profile now resolves against the repository root: $Profile " +
            "(no daily profile there). A daily profile exists at the old script-folder " +
            "location: $legacyProfile. Pass that absolute path to keep using it.")
    }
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
# Lifecycle tail: how the previous run ended (classification,
# stop route/reason, Windows power/sleep cross-check) and the most
# recent lifecycle events, from the append-only lifecycle.jsonl.
# Best-effort; a missing/unreadable file just omits the fields.
try {
    $lifecycleFile = Join-Path $Profile "lifecycle.jsonl"
    if (Test-Path -LiteralPath $lifecycleFile -PathType Leaf) {
        $entries = @(Get-Content -Encoding UTF8 -LiteralPath $lifecycleFile |
            Where-Object { $_ -and $_.Trim() } |
            ForEach-Object { try { $_ | ConvertFrom-Json } catch { } } |
            Where-Object { $_.format -eq "eva-lifecycle/1" })
        $previous = $entries | Where-Object { $_.event -eq "previous_exit" } |
            Select-Object -Last 1
        if ($previous) {
            $receipt | Add-Member -NotePropertyName previous_exit `
                -NotePropertyValue $previous.detail -Force
        }
        $windows = $entries | Where-Object { $_.event -eq "windows_events" } |
            Select-Object -Last 1
        if ($windows) {
            $receipt | Add-Member -NotePropertyName previous_windows_events `
                -NotePropertyValue $windows.detail -Force
        }
        $tail = @($entries | Select-Object -Last 8 | ForEach-Object {
            @{ at = $_.at; event = $_.event; route = $_.route
               reason = $_.reason; reason_status = $_.reason_status
               source = $_.source } })
        $receipt | Add-Member -NotePropertyName lifecycle_tail `
            -NotePropertyValue $tail -Force
    }
} catch { Write-Warning "lifecycle.jsonl unreadable: $($_.Exception.Message)" }
$receipt | Add-Member -NotePropertyName observed -NotePropertyValue $observed -Force
$receipt | Add-Member -NotePropertyName status_age_seconds -NotePropertyValue $ageSeconds -Force
$receipt | Add-Member -NotePropertyName profile -NotePropertyValue $Profile -Force
$receipt | ConvertTo-Json -Depth 6
$code = if ($observed -eq "running" -or $observed -eq "stopped") { 0 } else { 1 }
$global:LASTEXITCODE = $code
# exit only when run as a child process / -File, not dot-sourced interactively.
if ($env:EVA_SUPPLY_CHILD -eq '1' -or (Get-PSCallStack).Count -le 1) { exit $code }
