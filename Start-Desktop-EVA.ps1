[CmdletBinding()]
param([string]$Python = "", [switch]$NoWeb, [switch]$VoiceDiagnostics, [string]$VoiceModel = "",
      [string]$Profile = "", [string]$ProtectedTrainingInbox = "", [string]$EvaluationSigner = "",
      [string]$ProtectedVerdictInbox = "", [string]$ProtectedVerdictSigner = "")

$ErrorActionPreference = "Stop"
$app = Join-Path $PSScriptRoot "work\EVA"
if (-not $Python) {
    $ownPython = Join-Path $app ".venv\Scripts\python.exe"
    if (Test-Path -LiteralPath $ownPython -PathType Leaf) {
        $Python = $ownPython
    } else {
        foreach ($folder in (Get-ChildItem -LiteralPath $HOME -Directory -Filter 'EVA-Daily-Unified-*' |
                Sort-Object LastWriteTime -Descending)) {
            $candidate = Join-Path $folder.FullName 'work\EVA\.venv\Scripts\python.exe'
            if (Test-Path -LiteralPath $candidate -PathType Leaf) {
                $Python = $candidate
                break
            }
        }
    }
}
if (-not $Python) { throw 'Daily Python environment missing; run work\EVA\Setup-Daily.ps1 once.' }
if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) { throw 'Specified Python not found.' }
if ($VoiceModel) {
    $VoiceModel = (Resolve-Path -LiteralPath $VoiceModel).Path
    if (-not (Test-Path -LiteralPath (Join-Path $VoiceModel 'model.bin') -PathType Leaf)) {
        throw 'The specified VoiceModel folder does not contain model.bin.'
    }
}

$priorSpeech = $env:EVA_DESKTOP_SPEECH
$priorDiagnostics = $env:EVA_VOICE_DIAGNOSTICS
$priorModel = $env:EVA_WHISPER_MODEL
$dailyOptions = @{ Python = $Python }
if ($Profile) { $dailyOptions.Profile = [IO.Path]::GetFullPath($Profile) }
if ($ProtectedTrainingInbox) { $dailyOptions.ProtectedTrainingInbox = [IO.Path]::GetFullPath($ProtectedTrainingInbox) }
if ($EvaluationSigner) { $dailyOptions.EvaluationSigner = $EvaluationSigner }
if ($ProtectedVerdictInbox) { $dailyOptions.ProtectedVerdictInbox = [IO.Path]::GetFullPath($ProtectedVerdictInbox) }
if ($ProtectedVerdictSigner) { $dailyOptions.ProtectedVerdictSigner = $ProtectedVerdictSigner }
Push-Location -LiteralPath $app
try {
    $env:EVA_DESKTOP_SPEECH = "aivis"
    $env:EVA_VOICE_DIAGNOSTICS = if ($VoiceDiagnostics) { "1" } else { "0" }
    if ($VoiceModel) { $env:EVA_WHISPER_MODEL = $VoiceModel }
    if ($NoWeb) {
        & (Join-Path $app 'Start-Daily.ps1') @dailyOptions
    } else {
        & (Join-Path $app 'Start-Daily.ps1') @dailyOptions -PublicResearch -PublicProvider Crossref,Web -WebFrontend 'https://wiby.me/'
    }
    exit $LASTEXITCODE
} finally {
    $env:EVA_DESKTOP_SPEECH = $priorSpeech
    $env:EVA_VOICE_DIAGNOSTICS = $priorDiagnostics
    $env:EVA_WHISPER_MODEL = $priorModel
    Pop-Location
}
