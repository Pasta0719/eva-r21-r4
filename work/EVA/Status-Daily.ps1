[CmdletBinding()]
param([string]$Profile = "")

$ErrorActionPreference = "Stop"
if (-not $Profile) { $Profile = Join-Path $PSScriptRoot "daily-profile" }
$state = Join-Path $Profile "daily-status.json"
if (-not (Test-Path -LiteralPath $state -PathType Leaf)) { throw "No daily runtime status exists." }
$receipt = Get-Content -Raw -Encoding UTF8 -LiteralPath $state | ConvertFrom-Json
$observed = $receipt.stage
if ($receipt.stage -eq "running" -and
        -not (Get-Process -Id $receipt.pid -ErrorAction SilentlyContinue)) {
    $observed = "process_missing"
}
$receipt | Add-Member -NotePropertyName observed -NotePropertyValue $observed
$receipt | ConvertTo-Json -Depth 5
