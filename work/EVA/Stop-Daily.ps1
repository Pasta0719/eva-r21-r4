[CmdletBinding()]
param([string]$Profile = "")

$ErrorActionPreference = "Stop"
if (-not $Profile) { $Profile = Join-Path $PSScriptRoot "daily-profile" }
$marker = Get-Content -Raw -LiteralPath (Join-Path $Profile "daily-profile.json") | ConvertFrom-Json
if ($marker.format -ne "eva-daily/1") { throw "The selected profile is not a daily profile." }
$state = Get-Content -Raw -LiteralPath (Join-Path $Profile "daily-status.json") | ConvertFrom-Json
if ($state.format -ne "eva-daily/1" -or -not $state.instance) { throw "Invalid daily instance." }
if ($state.stage -eq "stopped") { Write-Output "EVA is already stopped."; return }
if ($state.stage -ne "running") { throw "EVA has no running daily instance." }
if (-not (Get-Process -Id $state.pid -ErrorAction SilentlyContinue)) {
    Write-Output "EVA process $($state.pid) is already gone; nothing to stop."
    Write-Output "Keep the profile, inspect eva.log, then restart with Start-Daily.ps1 -Profile '$Profile'."
    return
}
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
