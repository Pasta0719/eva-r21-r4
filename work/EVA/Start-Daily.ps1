# -PublicResearch alone opens every public input channel by default:
# Crossref, Wikipedia, arXiv and general Web search (Wiby frontend).
# -PublicProvider narrows that set; -WebFrontend overrides the search page.
# Queries are derived from public material only, never from dialogue.
[CmdletBinding()]
param(
    [string]$Profile = "",
    [string]$Python = "",
    [switch]$PublicResearch,
    [string[]]$PublicProvider = @(),
    [string]$WebFrontend = "",
    [string]$MetaApproval = "",
    [string]$MetaSigner = "",
    [string]$EvaluationInbox = "",
    [string]$ProtectedTrainingInbox = "",
    [string]$EvaluationSigner = "",
    [string]$ProtectedVerdictInbox = "",
    [string]$ProtectedVerdictSigner = ""
)

$ErrorActionPreference = "Stop"
if (-not $Profile) { $Profile = Join-Path $PSScriptRoot "daily-profile" }
if (-not $Python) { $Python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe" }
if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) {
    throw "Python 3.12 environment missing. Run Setup-Daily.ps1 first."
}
# Web is enabled by default under -PublicResearch; fail loudly here instead
# of leaving the provider stuck in waiting_provider at runtime.
if ($PublicResearch -and ($PublicProvider.Count -eq 0 -or $PublicProvider -contains "Web")) {
    & $Python -c "import playwright.async_api" 2>$null
    if ($LASTEXITCODE -ne 0) {
        throw "Web provider dependency (Playwright) is not installed. Run Setup-Daily.ps1, or narrow providers with -PublicProvider."
    }
}
$dailyRoot = [System.IO.Path]::GetFullPath($Profile)
$arguments = @("-B", "-X", "utf8", "-m", "eva", "--daily", "--data-dir", $dailyRoot,
    "--experiment-dir", (Join-Path $dailyRoot "experiments"))
if ($PublicResearch) { $arguments += "--public-research" }
foreach ($provider in $PublicProvider) { $arguments += @("--public-provider", $provider) }
if ($WebFrontend) { $arguments += @("--web-frontend", $WebFrontend) }
if ($MetaApproval -or $MetaSigner) {
    if (-not $MetaApproval -or -not $MetaSigner) { throw "Provide MetaApproval and MetaSigner together." }
    $arguments += @("--meta-approval", [IO.Path]::GetFullPath($MetaApproval), "--meta-signer", $MetaSigner)
}
if ($EvaluationInbox -and $ProtectedTrainingInbox) { throw "Choose one evaluation intake mode." }
if ($ProtectedTrainingInbox) {
    if (-not $EvaluationSigner) { throw "Provide ProtectedTrainingInbox and EvaluationSigner together." }
    $arguments += @("--protected-training-inbox", [IO.Path]::GetFullPath($ProtectedTrainingInbox),
                    "--evaluation-signer", $EvaluationSigner)
} elseif ($EvaluationInbox -or $EvaluationSigner) {
    if (-not $EvaluationInbox -or -not $EvaluationSigner) { throw "Provide EvaluationInbox and EvaluationSigner together." }
    $arguments += @("--evaluation-inbox", [IO.Path]::GetFullPath($EvaluationInbox),
                    "--evaluation-signer", $EvaluationSigner)
}
if ($ProtectedVerdictInbox -or $ProtectedVerdictSigner) {
    if (-not $ProtectedTrainingInbox -or -not $ProtectedVerdictInbox -or -not $ProtectedVerdictSigner) {
        throw "Provide the protected training inbox and both verdict options."
    }
    $arguments += @("--protected-verdict-inbox", [IO.Path]::GetFullPath($ProtectedVerdictInbox),
                    "--protected-verdict-signer", $ProtectedVerdictSigner)
}
Push-Location -LiteralPath $PSScriptRoot
try {
    & $Python @arguments
    exit $LASTEXITCODE
} finally {
    Pop-Location
}
