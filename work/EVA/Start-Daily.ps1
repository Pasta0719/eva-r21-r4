# -PublicResearch alone opens every public input channel by default:
# Crossref, Wikipedia, arXiv and general Web search (DuckDuckGo chain).
# -PublicProvider narrows that set; -WebFrontend overrides the search page.
# Queries are derived from public material only, never from dialogue.
# -EvaluationRoot D:\EVA\EVA-Eval derives the evaluation inbox and signer from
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
    [string]$SelfRewriteRoot = "",
    [int]$ModelWaitSeconds = 60
)

$ErrorActionPreference = "Stop"
# One relative-path rule for every EVA entry point (Start-Desktop-EVA,
# Start/Status/Stop-Daily, work\operator\*): relative paths resolve
# against the REPOSITORY ROOT, never the caller's cwd and never the
# script's own folder, so the same relative argument cannot mean a
# different profile depending on which entry point received it.
# Absolute paths (the owner's real-machine procedure) are untouched.
$repoRoot = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..\..'))
function Resolve-FromRepo([string]$Path) {
    if ([IO.Path]::IsPathRooted($Path)) { return [IO.Path]::GetFullPath($Path) }
    return [IO.Path]::GetFullPath((Join-Path $repoRoot $Path))
}
$profileRelativeArg = if ($Profile -and -not [IO.Path]::IsPathRooted($Profile)) { $Profile } else { "" }
if (-not $Profile) {
    # The default profile keeps its historical absolute location.
    $Profile = Join-Path $PSScriptRoot "daily-profile"
    Write-Warning "No -Profile given; using default profile $Profile. Pass -Profile explicitly for the real profile."
} else {
    $Profile = Resolve-FromRepo $Profile
}
if ($profileRelativeArg -and
        -not (Test-Path -LiteralPath (Join-Path $Profile "daily-profile.json") -PathType Leaf)) {
    # A relative profile used to resolve under work\EVA.  If that old
    # location holds a real profile and the repo-root one does not,
    # say so loudly instead of silently creating a new individual.
    $legacyProfile = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot $profileRelativeArg))
    if (Test-Path -LiteralPath (Join-Path $legacyProfile "daily-profile.json") -PathType Leaf) {
        Write-Warning ("Relative -Profile now resolves against the repository root: $Profile " +
            "(no daily profile there). A daily profile exists at the old script-folder " +
            "location: $legacyProfile. Pass that absolute path to keep using it.")
    }
}
if ((Test-Path -LiteralPath $Profile -PathType Container) -and
        -not (Test-Path -LiteralPath (Join-Path $Profile "daily-profile.json") -PathType Leaf) -and
        (Get-ChildItem -LiteralPath $Profile -Force | Select-Object -First 1)) {
    throw "Profile folder exists but is not a daily profile (no daily-profile.json): $Profile. Refusing to start a different individual there; check -Profile."
}
if (-not (Test-Path -LiteralPath $Profile)) {
    Write-Warning "Profile does not exist yet and will be created as a NEW individual: $Profile"
}
if (-not $Python) { $Python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe" }
else { $Python = Resolve-FromRepo $Python }
foreach ($name in @('EvaluationRoot', 'SelfRewriteRoot', 'EvaluationInbox',
        'ProtectedTrainingInbox', 'ProtectedVerdictInbox', 'MetaApproval')) {
    if (Get-Variable $name -ValueOnly) {
        Set-Variable $name (Resolve-FromRepo (Get-Variable $name -ValueOnly))
    }
}
Write-Output ("=== EVA target: repo=$repoRoot profile=$Profile python=$Python " +
    "evaluationRoot=$(if ($EvaluationRoot) { $EvaluationRoot } else { '(none)' }) " +
    "selfRewriteRoot=$(if ($SelfRewriteRoot) { $SelfRewriteRoot } else { '(none)' }) " +
    "evaluationInbox=$(if ($EvaluationInbox) { $EvaluationInbox } else { '(none)' }) " +
    "protectedTrainingInbox=$(if ($ProtectedTrainingInbox) { $ProtectedTrainingInbox } else { '(none)' }) ===")
if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) {
    throw "Python 3.12 environment missing. Run Setup-Daily.ps1 first."
}
& $Python -c "import sys; sys.exit(sys.version_info[:2] != (3, 12))"
if ($LASTEXITCODE -ne 0) { throw "Python 3.12 is required (got a different version from $Python). Re-run Setup-Daily.ps1." }
# Model check against the actual configuration, not one fixed URL: with
# daily-models.json the router on 18081 must serve the IDs the mode
# actually routes to (A: qwen only, B: glimmer only, C/D: both);
# waiting for an unused model only delays startup.  Without the file
# the legacy LAMQ on 8000 must serve the daily model ID.
$dailyModelsFile = Join-Path $repoRoot 'daily-models.json'
$modelCheck = $null
if (Test-Path -LiteralPath $dailyModelsFile -PathType Leaf) {
    try {
        $dailyModels = Get-Content -LiteralPath $dailyModelsFile -Raw -Encoding UTF8 | ConvertFrom-Json
        if ($dailyModels.mode -and $dailyModels.mode -ne 'legacy') {
            $neededIds = @(switch ($dailyModels.mode) {
                'A' { @($dailyModels.qwen) }
                'B' { @($dailyModels.glimmer) }
                'C' { @($dailyModels.qwen, $dailyModels.glimmer) }
                'D' { @($dailyModels.qwen, $dailyModels.glimmer) }
                default { @() }
            })
            if ($neededIds.Count -eq 0) {
                Write-Warning "daily-models.json mode '$($dailyModels.mode)' is not A/B/C/D/legacy; not waiting for any model. EVA startup will report the exact problem."
            }
            if ($dailyModels.endpoints) {
                # Separate-endpoint shape: Qwen on LAMQ, Glimmer on its
                # own llama-server.  Check each needed server at its
                # own URL; a swapped-out server is not waited on.
                $checks = @()
                if ($dailyModels.mode -in @('A','C','D')) {
                    $checks += @{ Url = "$($dailyModels.endpoints.qwen)/models"; Ids = @($dailyModels.qwen); Label = 'Qwen (LAMQ)' }
                }
                if ($dailyModels.mode -in @('B','C','D')) {
                    $checks += @{ Url = "$($dailyModels.endpoints.glimmer)/models"; Ids = @($dailyModels.glimmer); Label = 'Glimmer (llama-server)' }
                }
                $modelCheck = @{ Checks = $checks }
                if ($dailyModels.mode -eq 'B') {
                    # Mode B falls back to Qwen automatically, so a
                    # running LAMQ is enough to start without waiting
                    # for a swapped-out Glimmer.
                    $modelCheck.Fallback = @{ Url = "$($dailyModels.endpoints.qwen)/models"
                                              Ids = @($dailyModels.qwen) }
                }
            } else {
                $modelCheck = @{ Url = 'http://127.0.0.1:18081/v1/models'
                                 Ids = @($neededIds | Where-Object { $_ }) }
            }
        }
    } catch {
        Write-Warning "daily-models.json is unreadable ($($_.Exception.Message)); EVA startup will report the exact problem."
    }
}
if (-not $modelCheck) {
    $modelCheck = @{ Url = 'http://127.0.0.1:8000/v1/models'; Ids = @('qwen4-35b-a3b') }
}
# Wait (bounded) for the model server instead of warning once and
# starting into a stuck-looking EVA: poll until the configured IDs are
# served or the wait expires.  On expiry EVA still starts -- its GUI
# shows the endpoint/error/next retry and it reconnects automatically
# -- but the owner has had a clear window to start the server first.
# -ModelWaitSeconds 0 checks once and proceeds immediately.
$modelDeadline = (Get-Date).AddSeconds([Math]::Max(0, $ModelWaitSeconds))
$modelChecks = if ($modelCheck.Checks) { @($modelCheck.Checks) } else { @($modelCheck) }
$modelReady = @($modelChecks | Where-Object { $_.Ids.Count -gt 0 }).Count -eq 0
$modelProblem = ""
while (-not $modelReady) {
    $problems = @(); $servedAll = @()
    foreach ($check in $modelChecks) {
        try {
            $models = Invoke-RestMethod -Uri $check.Url -TimeoutSec 5
            $servedIds = @($models.data | ForEach-Object { $_.id })
            $servedAll += $servedIds
            $missing = @($check.Ids | Where-Object { $_ -and $servedIds -notcontains $_ })
            if ($missing.Count -gt 0) {
                $label = if ($check.Label) { $check.Label } else { 'model' }
                $problems += "$label model $($missing -join ', ') is not answering at $($check.Url) (serving: $($servedIds -join ', '))"
            }
        } catch {
            $label = if ($check.Label) { $check.Label } else { 'model server' }
            $problems += "Cannot connect to ${label}: $($check.Url) ($($_.Exception.Message))"
        }
    }
    if ($problems.Count -eq 0) {
        $modelReady = $true
        Write-Output "Model server reachable: $($servedAll -join ', ')"
    } else {
        $modelProblem = $problems -join '; '
        if ($modelCheck.Fallback) {
            try {
                $fallbackModels = Invoke-RestMethod -Uri $modelCheck.Fallback.Url -TimeoutSec 5
                $fallbackIds = @($fallbackModels.data | ForEach-Object { $_.id })
                if (@($modelCheck.Fallback.Ids | Where-Object { $fallbackIds -contains $_ }).Count -gt 0) {
                    $modelReady = $true
                    Write-Warning ("Glimmer is not answering ($modelProblem); " +
                        "starting on the Qwen fallback ($($fallbackIds -join ', ')). " +
                        "Stop LAMQ and start Glimmer (.\Start-EVA.ps1) for the efficient default.")
                }
            } catch { }
        }
    }
    if (-not $modelReady) {
        $remaining = [int]($modelDeadline - (Get-Date)).TotalSeconds
        if ($remaining -le 0) { break }
        Write-Output "Waiting for the model server (${remaining}s left): $modelProblem"
        Start-Sleep -Seconds ([Math]::Min(3, $remaining))
    }
}
if (-not $modelReady) {
    Write-Warning "$modelProblem. Starting EVA anyway: the GUI shows model-waiting state with the endpoint and next retry, and EVA reconnects automatically once the server is up. Check daily-models.json / the model server."
}
# Web is enabled by default under -PublicResearch.  A missing Edge or
# Playwright must not stop EVA itself: chat and the other providers
# still work, and the Web provider parks in waiting_provider
# (web_browser_start_failed / web_browser_dependency_missing) and
# retries on its backoff, so installing Edge later revives it without
# an EVA restart.  Warn loudly here, then start anyway.
if ($PublicResearch -and ($PublicProvider.Count -eq 0 -or $PublicProvider -contains "Web")) {
    & $Python -c "import playwright.async_api" 2>$null
    if ($LASTEXITCODE -ne 0) {
        Write-Warning "Web provider dependency (Playwright) is not installed; EVA starts anyway and the Web provider waits. Run Setup-Daily.ps1 to enable Web search, or narrow providers with -PublicProvider."
    }
    $edgeCandidates = @()
    foreach ($base in @(${env:ProgramFiles(x86)}, $env:ProgramFiles, $env:LOCALAPPDATA)) {
        if ($base) { $edgeCandidates += Join-Path $base 'Microsoft\Edge\Application\msedge.exe' }
    }
    try {
        $edgeAppPath = (Get-ItemProperty -LiteralPath 'HKLM:\SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths\msedge.exe' -ErrorAction Stop).'(default)'
        if ($edgeAppPath) { $edgeCandidates += $edgeAppPath }
    } catch { }
    $edgeFound = $edgeCandidates | Where-Object { $_ -and (Test-Path -LiteralPath $_ -PathType Leaf) } | Select-Object -First 1
    if (-not $edgeFound) {
        Write-Warning "Microsoft Edge (msedge.exe) not found; EVA starts anyway, chat and other providers work, and the Web provider waits (waiting_provider) until Edge is installed. Install Edge, or narrow providers with -PublicProvider."
    }
}
$dailyRoot = $Profile
$arguments = @("-B", "-X", "utf8", "-m", "eva", "--daily", "--data-dir", $dailyRoot,
    "--experiment-dir", (Join-Path $dailyRoot "experiments"))
if ($PublicResearch) { $arguments += "--public-research" }
foreach ($provider in $PublicProvider) { $arguments += @("--public-provider", $provider) }
if ($WebFrontend) { $arguments += @("--web-frontend", $WebFrontend) }
if ($MetaApproval -or $MetaSigner) {
    if (-not $MetaApproval -or -not $MetaSigner) { throw "Provide MetaApproval and MetaSigner together." }
    $arguments += @("--meta-approval", (Resolve-FromRepo $MetaApproval), "--meta-signer", $MetaSigner)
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
            (Resolve-FromRepo $EvaluationInbox) -ne (Resolve-FromRepo $derivedInbox)) {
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
    $arguments += @("--protected-training-inbox", (Resolve-FromRepo $ProtectedTrainingInbox),
                    "--evaluation-signer", $EvaluationSigner)
} elseif ($EvaluationInbox -or $EvaluationSigner) {
    if (-not $EvaluationInbox -or -not $EvaluationSigner) { throw "Provide EvaluationInbox and EvaluationSigner together." }
    $arguments += @("--evaluation-inbox", (Resolve-FromRepo $EvaluationInbox),
                    "--evaluation-signer", $EvaluationSigner)
}
if ($ProtectedVerdictInbox -or $ProtectedVerdictSigner) {
    if (-not $ProtectedTrainingInbox -or -not $ProtectedVerdictInbox -or -not $ProtectedVerdictSigner) {
        throw "Provide the protected training inbox and both verdict options."
    }
    $arguments += @("--protected-verdict-inbox", (Resolve-FromRepo $ProtectedVerdictInbox),
                    "--protected-verdict-signer", $ProtectedVerdictSigner)
}
if ($SelfRewriteRoot) {
    # Pre-start verification: if an adopted self-rewrite broke startup,
    # roll back generations until the tree is healthy; refuse to start
    # on a still-unhealthy tree instead of crash-looping inside EVA.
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
# Append-only lifecycle record: the launch request from here, and
# the process exit code when Python returns.  If Python is killed
# or crashes, EVA's own exit_completed line never lands, but this
# launcher line (with the exit code) still does.  Best-effort: a
# logging failure must not block the start.
function Add-LifecycleEntry([hashtable]$Entry) {
    if (-not (Test-Path -LiteralPath $Profile -PathType Container)) { return }
    try {
        $Entry.format = "eva-lifecycle/1"
        $Entry.at = [DateTimeOffset]::UtcNow.ToString("o")
        $Entry.pid = $PID
        $line = $Entry | ConvertTo-Json -Compress
        [IO.File]::AppendAllText((Join-Path $Profile "lifecycle.jsonl"),
            $line + "`n", [Text.UTF8Encoding]::new($false))
    } catch {
        Write-Warning "Could not append to lifecycle.jsonl: $($_.Exception.Message)"
    }
}
if (Test-Path -LiteralPath $Profile -PathType Container) {
    Add-LifecycleEntry @{ event = "start_requested"; instance = $null
        route = "start_daily_ps1"
        source = "$env:USERNAME@$env:COMPUTERNAME (Start-Daily.ps1)" }
}
Push-Location -LiteralPath $PSScriptRoot
try {
    & $Python @arguments
    $exitCode = $LASTEXITCODE
} finally {
    Pop-Location
}
Add-LifecycleEntry @{ event = "launcher_exit"; instance = $null
    route = "start_daily_ps1"; detail = @{ exit_code = $exitCode } }
exit $exitCode
