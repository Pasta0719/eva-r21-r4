[CmdletBinding()]
param([string]$Profile = "")

$ErrorActionPreference = "Stop"
if (-not $Profile) {
    $Profile = Join-Path $PSScriptRoot "daily-profile"
    Write-Warning "No -Profile given; using default profile $Profile."
} elseif (-not [IO.Path]::IsPathRooted($Profile)) {
    # Same rule as Start-Daily.ps1: relative resolves against the script
    # folder, never the caller's cwd.
    $Profile = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot $Profile))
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
$contents = @{ instance = $state.instance } | ConvertTo-Json -Compress
[IO.File]::WriteAllText($temporary, $contents, [Text.UTF8Encoding]::new($false))
if (Test-Path -LiteralPath $request) {
    $backup = "$temporary.bak"
    [IO.File]::Replace($temporary, $request, $backup)
    Remove-Item -LiteralPath $backup
} else {
    [IO.File]::Move($temporary, $request)
}
Write-Output "Graceful stop requested. Use Status-Daily.ps1 to check for stage stopped."
