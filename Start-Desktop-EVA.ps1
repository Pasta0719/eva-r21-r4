# Desktop EVA is the same daily EVA as Start-Daily.ps1, plus the mascot
# and AivisSpeech. It must not silently narrow the public input channels,
# drop the evaluation supply / self-rewrite wiring, or fall back to a
# different AivisSpeech speaker than the old mascot used.
#
# Defaults match the provisioned daily deployment when it is present:
#   -PublicResearch alone opens Crossref, Wikipedia, arXiv and Web.
#   EvaluationRoot defaults to D:\EVA\EVA-Eval when its inbox and issuer
#   public key exist; SelfRewriteRoot defaults to <EvaluationRoot>\self-rewrite
#   when that folder exists. Pass -NoEvaluation / -NoSelfRewrite to opt out,
#   or pass the roots explicitly. EVA_PROFILE, EVA_EVALUATION_ROOT,
#   EVA_SELF_REWRITE_ROOT and EVA_AIVIS_VOICE_CONFIG provide the same values
#   through the environment.
# The old mascot voice.json (Downloads\EVA-Mascot-v3.2, then v3.1) is
# resolved here and handed to the speech code explicitly. If it cannot be
# found, startup stops instead of speaking in a different voice; pass
# -VoiceConfig <path> to point at it, or -AllowDefaultVoice to accept the
# first AivisSpeech speaker.
[CmdletBinding()]
param([string]$Python = "", [switch]$NoWeb, [switch]$VoiceDiagnostics, [string]$VoiceModel = "",
      [string]$Profile = "", [string]$ProtectedTrainingInbox = "", [string]$EvaluationSigner = "",
      [string]$ProtectedVerdictInbox = "", [string]$ProtectedVerdictSigner = "",
      [string]$EvaluationRoot = "", [string]$SelfRewriteRoot = "",
      [string]$EvaluationInbox = "", [string]$MetaApproval = "", [string]$MetaSigner = "",
      [string[]]$PublicProvider = @(), [string]$WebFrontend = "",
      [string]$VoiceConfig = "", [switch]$AllowDefaultVoice,
      [switch]$NoEvaluation, [switch]$NoSelfRewrite,
      [int]$ModelWaitSeconds = 60)

$ErrorActionPreference = "Stop"
$app = Join-Path $PSScriptRoot "work\EVA"
function Resolve-FromRepo([string]$Path) {
    # One relative-path rule for every EVA entry point: relative paths
    # resolve against the repository root (this script's folder), not
    # the caller's cwd, so the same command cannot silently point at a
    # different profile.  Absolute paths are untouched.
    if ([IO.Path]::IsPathRooted($Path)) { return [IO.Path]::GetFullPath($Path) }
    return [IO.Path]::GetFullPath((Join-Path $PSScriptRoot $Path))
}
if ($Python) { $Python = Resolve-FromRepo $Python }
if (-not $Python) {
    # Never borrow another checkout's venv silently: it may carry older
    # code/dependencies than this tree. Missing venv is a loud stop.
    $ownPython = Join-Path $app ".venv\Scripts\python.exe"
    if (Test-Path -LiteralPath $ownPython -PathType Leaf) { $Python = $ownPython }
}
if (-not $Python) { throw 'Daily Python environment missing; run work\EVA\Setup-Daily.ps1 once.' }
if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) { throw 'Specified Python not found.' }
& $Python -c "import sys; sys.exit(sys.version_info[:2] != (3, 12))"
if ($LASTEXITCODE -ne 0) { throw "Python 3.12 is required (got a different version from $Python). Re-run work\EVA\Setup-Daily.ps1." }
if ($VoiceModel) {
    $VoiceModel = Resolve-FromRepo $VoiceModel
    if (-not (Test-Path -LiteralPath (Join-Path $VoiceModel 'model.bin') -PathType Leaf)) {
        throw 'The specified VoiceModel folder does not contain model.bin.'
    }
}
if ($NoWeb -and ($PublicProvider.Count -gt 0 -or $WebFrontend)) {
    throw 'NoWeb cannot be combined with PublicProvider or WebFrontend.'
}
if ($NoEvaluation -and ($EvaluationRoot -or $EvaluationInbox)) {
    throw 'NoEvaluation cannot be combined with EvaluationRoot or EvaluationInbox.'
}
if ($NoSelfRewrite -and $SelfRewriteRoot) {
    throw 'NoSelfRewrite cannot be combined with SelfRewriteRoot.'
}

if (-not $Profile -and $env:EVA_PROFILE) { $Profile = $env:EVA_PROFILE }
# An explicit opt-out beats a leftover environment variable: -NoEvaluation
# / -NoSelfRewrite must not be re-enabled by EVA_*_ROOT in the shell.
if (-not $NoEvaluation -and -not $EvaluationRoot -and $env:EVA_EVALUATION_ROOT) { $EvaluationRoot = $env:EVA_EVALUATION_ROOT }
if (-not $NoSelfRewrite -and -not $SelfRewriteRoot -and $env:EVA_SELF_REWRITE_ROOT) { $SelfRewriteRoot = $env:EVA_SELF_REWRITE_ROOT }
if ($NoEvaluation) { $EvaluationRoot = ""; $EvaluationInbox = "" }
if ($NoSelfRewrite) { $SelfRewriteRoot = "" }

function Test-ProvisionedEvaluationRoot([string]$Root) {
    return $Root -and
        (Test-Path -LiteralPath (Join-Path $Root 'inbox') -PathType Container) -and
        (Test-Path -LiteralPath (Join-Path $Root 'public\issuer.pub.hex') -PathType Leaf)
}
if (-not $NoEvaluation -and -not $EvaluationRoot -and -not $EvaluationInbox -and
        -not $ProtectedTrainingInbox -and (Test-ProvisionedEvaluationRoot 'D:\EVA\EVA-Eval')) {
    $EvaluationRoot = 'D:\EVA\EVA-Eval'
}
if (-not $NoSelfRewrite -and -not $SelfRewriteRoot) {
    $candidates = @()
    if ($EvaluationRoot) { $candidates += Join-Path $EvaluationRoot 'self-rewrite' }
    $candidates += 'D:\EVA\EVA-Eval\self-rewrite'
    foreach ($candidate in $candidates) {
        if (Test-Path -LiteralPath $candidate -PathType Container) {
            $SelfRewriteRoot = $candidate
            break
        }
    }
}

function Get-DownloadsFolders {
    $folders = @()
    try {
        $shellFolders = Get-ItemProperty -LiteralPath `
            'HKCU:\Software\Microsoft\Windows\CurrentVersion\Explorer\User Shell Folders' `
            -ErrorAction Stop
        $known = $shellFolders.'{374DE290-123F-4565-9164-39C4925E467B}'
        if ($known) { $folders += [Environment]::ExpandEnvironmentVariables($known) }
    } catch {
        # Fall through to the profile-relative locations below.
    }
    if ($HOME) { $folders += Join-Path $HOME 'Downloads' }
    if ($env:USERPROFILE) { $folders += Join-Path $env:USERPROFILE 'Downloads' }
    return @($folders | Select-Object -Unique)
}

if (-not $VoiceConfig -and $env:EVA_AIVIS_VOICE_CONFIG) {
    $VoiceConfig = $env:EVA_AIVIS_VOICE_CONFIG
}
if (-not $VoiceConfig -and -not $AllowDefaultVoice) {
    foreach ($downloads in Get-DownloadsFolders) {
        foreach ($version in @('EVA-Mascot-v3.2', 'EVA-Mascot-v3.1')) {
            $candidate = Join-Path $downloads "$version\voice.json"
            if (Test-Path -LiteralPath $candidate -PathType Leaf) {
                $VoiceConfig = $candidate
                break
            }
        }
        if ($VoiceConfig) { break }
    }
}
if ($VoiceConfig) {
    $VoiceConfig = Resolve-FromRepo $VoiceConfig
    if (-not (Test-Path -LiteralPath $VoiceConfig -PathType Leaf)) {
        throw "AivisSpeech voice config not found: $VoiceConfig"
    }
    try {
        $voice = Get-Content -LiteralPath $VoiceConfig -Raw | ConvertFrom-Json
    } catch {
        throw "AivisSpeech voice config is not readable JSON: $VoiceConfig"
    }
    $speaker = $voice.speaker
    $speakerIsInteger = ($speaker -is [int]) -or ($speaker -is [long]) -or
        (($speaker -is [double]) -and $speaker -eq [Math]::Floor($speaker))
    if (-not $speakerIsInteger) {
        throw "AivisSpeech voice config has no integer speaker: $VoiceConfig"
    }
} elseif (-not $AllowDefaultVoice) {
    throw ('Old mascot voice.json not found under Downloads\EVA-Mascot-v3.2 or ' +
           'Downloads\EVA-Mascot-v3.1. Pass -VoiceConfig <path> so EVA keeps ' +
           'the old speaker, or -AllowDefaultVoice to accept the first speaker.')
}

$priorEvalRoot = $env:EVA_EVALUATION_ROOT
$priorSelfRewriteRoot = $env:EVA_SELF_REWRITE_ROOT
$priorSpeech = $env:EVA_DESKTOP_SPEECH
$priorDiagnostics = $env:EVA_VOICE_DIAGNOSTICS
$priorModel = $env:EVA_WHISPER_MODEL
$priorVoiceConfig = $env:EVA_AIVIS_VOICE_CONFIG
$dailyOptions = @{ Python = $Python; ModelWaitSeconds = $ModelWaitSeconds }
if ($Profile) { $dailyOptions.Profile = (Resolve-FromRepo $Profile) }
if ($ProtectedTrainingInbox) { $dailyOptions.ProtectedTrainingInbox = (Resolve-FromRepo $ProtectedTrainingInbox) }
if ($EvaluationSigner) { $dailyOptions.EvaluationSigner = $EvaluationSigner }
if ($ProtectedVerdictInbox) { $dailyOptions.ProtectedVerdictInbox = (Resolve-FromRepo $ProtectedVerdictInbox) }
if ($ProtectedVerdictSigner) { $dailyOptions.ProtectedVerdictSigner = $ProtectedVerdictSigner }
if ($EvaluationRoot) { $dailyOptions.EvaluationRoot = (Resolve-FromRepo $EvaluationRoot) }
if ($SelfRewriteRoot) { $dailyOptions.SelfRewriteRoot = (Resolve-FromRepo $SelfRewriteRoot) }
if ($EvaluationInbox) { $dailyOptions.EvaluationInbox = (Resolve-FromRepo $EvaluationInbox) }
if ($MetaApproval) { $dailyOptions.MetaApproval = (Resolve-FromRepo $MetaApproval) }
if ($MetaSigner) { $dailyOptions.MetaSigner = $MetaSigner }
if ($PublicProvider.Count -gt 0) { $dailyOptions.PublicProvider = $PublicProvider }
if ($WebFrontend) { $dailyOptions.WebFrontend = $WebFrontend }

$providerLabel = if ($NoWeb) { 'off' }
    elseif ($PublicProvider.Count -gt 0) { $PublicProvider -join ',' }
    else { 'Crossref,Wikipedia,arXiv,Web' }
Write-Output ("=== Desktop EVA target: repo={0} profile={1} python={2} evaluationRoot={3} " +
    "selfRewriteRoot={4} evaluationInbox={5} protectedTrainingInbox={6} " +
    "publicProviders={7} voiceConfig={8} modelWaitSeconds={9} ===" -f `
    $PSScriptRoot, `
    $(if ($Profile) { (Resolve-FromRepo $Profile) } else { '(daily default)' }), `
    $Python, `
    $(if ($EvaluationRoot) { (Resolve-FromRepo $EvaluationRoot) } else { '(none)' }), `
    $(if ($SelfRewriteRoot) { (Resolve-FromRepo $SelfRewriteRoot) } else { '(none)' }), `
    $(if ($EvaluationInbox) { (Resolve-FromRepo $EvaluationInbox) } else { '(none)' }), `
    $(if ($ProtectedTrainingInbox) { (Resolve-FromRepo $ProtectedTrainingInbox) } else { '(none)' }), `
    $providerLabel, `
    $(if ($VoiceConfig) { $VoiceConfig } else { '(default speaker)' }), `
    $ModelWaitSeconds)

Push-Location -LiteralPath $app
try {
    # Clear opt-out roots from the child environment too, so nothing
    # downstream can re-enable what -NoEvaluation/-NoSelfRewrite turned off.
    if ($NoEvaluation) { $env:EVA_EVALUATION_ROOT = $null }
    if ($NoSelfRewrite) { $env:EVA_SELF_REWRITE_ROOT = $null }
    $env:EVA_DESKTOP_SPEECH = "aivis"
    $env:EVA_VOICE_DIAGNOSTICS = if ($VoiceDiagnostics) { "1" } else { "0" }
    if ($VoiceModel) { $env:EVA_WHISPER_MODEL = $VoiceModel }
    if ($VoiceConfig) { $env:EVA_AIVIS_VOICE_CONFIG = $VoiceConfig }
    if ($NoWeb) {
        & (Join-Path $app 'Start-Daily.ps1') @dailyOptions
    } else {
        # -PublicResearch alone opens every public input channel, exactly
        # like the normal daily start. Do not narrow the provider list here.
        & (Join-Path $app 'Start-Daily.ps1') @dailyOptions -PublicResearch
    }
    exit $LASTEXITCODE
} finally {
    $env:EVA_EVALUATION_ROOT = $priorEvalRoot
    $env:EVA_SELF_REWRITE_ROOT = $priorSelfRewriteRoot
    $env:EVA_DESKTOP_SPEECH = $priorSpeech
    $env:EVA_VOICE_DIAGNOSTICS = $priorDiagnostics
    $env:EVA_WHISPER_MODEL = $priorModel
    $env:EVA_AIVIS_VOICE_CONFIG = $priorVoiceConfig
    Pop-Location
}
