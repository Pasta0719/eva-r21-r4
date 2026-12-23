# -PublicResearch alone opens every public input channel by default:
# Crossref, Wikipedia, arXiv and general Web search (Wiby frontend).
# -PublicProvider narrows that set; -WebFrontend overrides the search page.
# Queries are derived from public material only, never from dialogue.
# -EvaluationRoot C:\EVA-Eval derives the evaluation inbox and signer from
# the provisioned evaluator root (inbox + public\issuer.pub.hex).
# -SelfRewriteRoot C:\EVA-SelfRewrite runs the self-rewrite pre-start
# verification (health check, automatic generation rollback if the tree
# does not boot) before EVA starts; a still-unhealthy tree refuses to start.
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
    [string]$ProtectedVerdictSigner = "",
    [string]$EvaluationRoot = "",
    [string]$SelfRewriteRoot = ""
)

$ErrorActionPreference = "Stop"
if (-not $Profile) {
    $Profile = Join-Path $PSScriptRoot "daily-profile"
    Write-Warning "No -Profile given; using default profile $Profile. Pass -Profile explicitly for the real profile."
}
Write-Output "=== EVA target: profile=$Profile evaluationRoot=$EvaluationRoot ==="
try {
    $models = Invoke-RestMethod -Uri 'http://127.0.0.1:8000/v1/models' -TimeoutSec 5
    Write-Output "LAMQ reachable: $($models.data.id -join ', ')"
} catch {
    Write-Warning "LAMQ not reachable at http://127.0.0.1:8000/v1/models. Start LAMQ first; EVA will wait for the model."
}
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
if ($EvaluationRoot) {
    if ($ProtectedTrainingInbox) { throw "Choose one evaluation intake mode." }
    $derivedInbox = Join-Path $EvaluationRoot "inbox"
    $signerFile = Join-Path $EvaluationRoot "public\issuer.pub.hex"
    if (-not (Test-Path -LiteralPath $derivedInbox -PathType Container)) {
        throw "Evaluation inbox missing: $derivedInbox. Provision the evaluator root first."
    }
    if (-not (Test-Path -LiteralPath $signerFile -PathType Leaf)) {
        throw "Issuer public key missing: $signerFile. Provision the evaluator root first."
    }
    $derivedSigner = (Get-Content -LiteralPath $signerFile -Raw).Trim()
    if ($derivedSigner -notmatch '^[0-9a-f]{64}$') {
        throw "Issuer public key file is not 64 lower-case hex digits."
    }
    if ($EvaluationInbox -and
            [IO.Path]::GetFullPath($EvaluationInbox) -ne [IO.Path]::GetFullPath($derivedInbox)) {
        throw "EvaluationInbox disagrees with EvaluationRoot."
    }
    if ($EvaluationSigner -and $EvaluationSigner -ne $derivedSigner) {
        throw "EvaluationSigner disagrees with EvaluationRoot."
    }
    $EvaluationInbox = $derivedInbox
    $EvaluationSigner = $derivedSigner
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
if ($SelfRewriteRoot) {
    # Pre-start verification: if an adopted self-rewrite broke startup,
    # roll back generations until the tree is healthy; refuse to start
    # on a still-unhealthy tree instead of crash-looping inside EVA.
    $repoRoot = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..\..'))
    $operator = Join-Path $repoRoot 'work\operator\self_rewrite_operator.py'
    if (-not (Test-Path -LiteralPath $operator -PathType Leaf)) {
        throw "Self-rewrite operator missing: $operator"
    }
    $env:PYTHONPATH = "$(Join-Path $repoRoot 'work\EVA');$(Join-Path $repoRoot 'work\operator')"
    & $Python -B -X utf8 $operator --root $SelfRewriteRoot --profile $dailyRoot verify-startup
    if ($LASTEXITCODE -ne 0) {
        throw "Self-rewrite pre-start verification failed; EVA not started. Inspect with self_rewrite_operator.py verify-startup."
    }
}
Push-Location -LiteralPath $PSScriptRoot
try {
    & $Python @arguments
    exit $LASTEXITCODE
} finally {
    Pop-Location
}
