# Stop EVA gracefully via the stop file.
#
# Procedure (restart/update work, whoever runs it -- owner at the
# console or an agent over SSH): ALWAYS pass the purpose, e.g.
#   .\Stop-Daily.ps1 -Profile '<profile>' -Reason '再起動のため（修正反映）'
# The reason lands in lifecycle.jsonl so the next start can say
# why the previous run stopped.  -Reason is deliberately NOT a
# mandatory parameter: an emergency or automatic stop must never
# be blocked by a missing reason.  Omitting it still stops EVA,
# and the record then says reason_status=not_provided with the
# text below, so "no reason was given" is visible as such instead
# of a blank that could mean the reason was lost.
[CmdletBinding()]
param([string]$Profile = "", [string]$Reason = "")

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
Write-Output "=== EVA target: repo=$repoRoot profile=$Profile ==="
if ($profileRelativeArg -and
        -not (Test-Path -LiteralPath (Join-Path $Profile "daily-profile.json") -PathType Leaf)) {
    $legacyProfile = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot $profileRelativeArg))
    if (Test-Path -LiteralPath (Join-Path $legacyProfile "daily-profile.json") -PathType Leaf) {
        Write-Warning ("Relative -Profile now resolves against the repository root: $Profile " +
            "(no daily profile there). A daily profile exists at the old script-folder " +
            "location: $legacyProfile. Pass that absolute path to keep using it.")
    }
}
$markerFile = Join-Path $Profile "daily-profile.json"
if (-not (Test-Path -LiteralPath $markerFile -PathType Leaf)) {
    throw "Not a daily profile (no daily-profile.json): $Profile. Check -Profile."
}
$marker = Get-Content -Raw -Encoding UTF8 -LiteralPath $markerFile | ConvertFrom-Json
if ($marker.format -ne "eva-daily/1") { throw "The selected profile is not a daily profile." }
$stateFile = Join-Path $Profile "daily-status.json"
if (-not (Test-Path -LiteralPath $stateFile -PathType Leaf)) {
    throw "No daily runtime status exists at $stateFile; EVA may never have run for this profile."
}
$state = Get-Content -Raw -Encoding UTF8 -LiteralPath $stateFile | ConvertFrom-Json
if ($state.format -ne "eva-daily/1" -or -not $state.instance) { throw "Invalid daily instance." }
if ($state.stage -eq "stopped") { Write-Output "EVA is already stopped."; return }
if ($state.stage -ne "running") { throw "EVA has no running daily instance." }
$proc = Get-CimInstance Win32_Process -Filter "ProcessId = $($state.pid)" -ErrorAction SilentlyContinue
if (-not $proc) {
    Write-Output "EVA process $($state.pid) is already gone; nothing to stop."
    Write-Output "Keep the profile, inspect eva.log, then restart with Start-Daily.ps1 -Profile '$Profile'."
    return
}
if ($proc.CommandLine -and $proc.CommandLine -notlike "*$Profile*" -and $proc.CommandLine -notmatch '-m\s+eva') {
    throw "Status pid $($state.pid) now belongs to a different process ($($proc.Name)); refusing to treat it as EVA. Inspect daily-status.json / eva.log."
}
try {
    $age = [int]((Get-Date) - [DateTimeOffset]::Parse($state.at).LocalDateTime).TotalSeconds
    if ($age -gt 120) {
        Write-Warning "daily-status.json is ${age}s old; EVA may be hung. The stop request is still written, but check Status-Daily.ps1 afterwards."
    }
} catch { Write-Warning "daily-status.json timestamp is unreadable; writing the stop request anyway." }
$request = Join-Path $Profile "daily-stop.json"
$temporary = Join-Path $Profile ("daily-stop-" + [guid]::NewGuid().ToString("N") + ".pending")
$requestedBy = "$env:USERNAME@$env:COMPUTERNAME (Stop-Daily.ps1)"
# Same reason/reason_status scheme as eva/lifecycle.py: the
# recorded reason is never blank.  Keep the not-provided text in
# sync with REASON_NOT_PROVIDED_TEXT there.
$reasonProvided = -not [string]::IsNullOrWhiteSpace($Reason)
$reasonStatus = if ($reasonProvided) { "provided" } else { "not_provided" }
$recordedReason = if ($reasonProvided) { $Reason.Trim() } else {
    "理由未指定でStop-Daily.ps1が呼ばれた（-Reason未指定）" }
if (-not $reasonProvided) {
    Write-Warning ("No -Reason given; stopping anyway and recording " +
        "reason_status=not_provided. Pass -Reason '<purpose>' next time.")
}
# Caller detail, as far as it can be observed: parent process and
# whether this shell sits in an SSH session or at the local
# console.  This separates an agent-over-SSH stop from a console
# stop; it does not identify the person.  Best-effort only -- a
# failure here must never block the stop.
$caller = @{ ssh_session = [bool]($env:SSH_CONNECTION -or $env:SSH_CLIENT)
    session_name = $env:SESSIONNAME }
try {
    $self = Get-CimInstance Win32_Process -Filter "ProcessId = $PID" -ErrorAction Stop
    $caller.parent_pid = [int]$self.ParentProcessId
    $parent = Get-CimInstance Win32_Process `
        -Filter "ProcessId = $($self.ParentProcessId)" -ErrorAction SilentlyContinue
    if ($parent) { $caller.parent_process = [string]$parent.Name }
    $caller.session_id = [int](Get-Process -Id $PID).SessionId
} catch { }
$contents = @{ instance = $state.instance; reason = $recordedReason
    reason_status = $reasonStatus; caller = $caller
    requested_by = $requestedBy
    requested_at = [DateTimeOffset]::UtcNow.ToString("o") } |
    ConvertTo-Json -Compress -Depth 4
[IO.File]::WriteAllText($temporary, $contents, [Text.UTF8Encoding]::new($false))
if (Test-Path -LiteralPath $request) {
    $backup = "$temporary.bak"
    [IO.File]::Replace($temporary, $request, $backup)
    Remove-Item -LiteralPath $backup
} else {
    [IO.File]::Move($temporary, $request)
}
# Append the request to the append-only lifecycle record from here
# too: if EVA is hung or killed before its GUI notices the stop
# file, this line is the surviving evidence of who asked and why.
# Best-effort only; a logging failure must not block the stop.
try {
    $entry = @{ format = "eva-lifecycle/1"
        at = [DateTimeOffset]::UtcNow.ToString("o")
        event = "stop_requested"; instance = $state.instance
        pid = $PID; route = "stop_file"; reason = $recordedReason
        reason_status = $reasonStatus
        source = $requestedBy; detail = @{ caller = $caller } } |
        ConvertTo-Json -Compress -Depth 4
    [IO.File]::AppendAllText((Join-Path $Profile "lifecycle.jsonl"),
        $entry + "`n", [Text.UTF8Encoding]::new($false))
} catch { Write-Warning "Could not append to lifecycle.jsonl: $($_.Exception.Message)" }
Write-Output "Graceful stop requested. Use Status-Daily.ps1 to check for stage stopped."
