# Muse Glimmer 1.5 (plain IQ3_S GGUF) setup for EVA.
#
# Downloads the plain (not uncensored) IQ3_S GGUF, then writes
# daily-models.json in the separate-endpoint shape: Qwen stays on the
# existing LAMQ server (127.0.0.1:8000), Glimmer gets its own
# llama-server (127.0.0.1:18082).  Nothing is downloaded or changed
# until this script is run; without daily-models.json EVA keeps using
# Qwen exactly as before.
#
#   .\Setup-Glimmer.ps1                 # download + write config (mode B)
#   .\Setup-Glimmer.ps1 -Mode C         # research/extract -> Glimmer
#   .\Setup-Glimmer.ps1 -SkipDownload   # config only
#
# The default mode B (Glimmer alone, Qwen as automatic fallback) is
# the most efficient state on VRAM 16 GB: both models weigh about
# 11.7-11.8 GB and cannot stay resident together, so split routing
# (mode C) would force partial offload, while Glimmer alone measured
# faster generation, about 4x faster long-prompt reading, and a
# 32768 context against Qwen's 8192 on the same GPU.
[CmdletBinding()]
param(
    [string]$ModelDir = "C:\EVA-Models",
    [ValidateSet("A", "B", "C", "D", "legacy")]
    [string]$Mode = "B",
    [int]$GlimmerContext = 32768,
    [switch]$SkipDownload,
    [switch]$SkipServerDownload
)
. (Join-Path $PSScriptRoot "LlamaServer.ps1")
$ErrorActionPreference = "Stop"
$repoRoot = $PSScriptRoot
$fileName = "Muse-Glimmer-1.5-30B-IQ3_S.gguf"
# Verified 2026-12-24 on the Hugging Face file listing:
# AtomicChat/Muse-Glimmer-1.5-30B-GGUF contains this exact file
# (11.66 GB).  This is the plain build; the separate
# *-Uncensored-GGUF repositories are deliberately not used.
$url = "https://huggingface.co/AtomicChat/Muse-Glimmer-1.5-30B-GGUF/resolve/main/$fileName"
$dest = Join-Path $ModelDir $fileName
if (-not (Test-Path -LiteralPath $ModelDir)) {
    New-Item -ItemType Directory -Path $ModelDir | Out-Null
}
if (-not $SkipDownload) {
    if ((Test-Path -LiteralPath $dest) -and (Get-Item -LiteralPath $dest).Length -gt 10GB) {
        Write-Output "Already downloaded: $dest"
    } else {
        Write-Output "Downloading $url"
        Write-Output "-> $dest (about 11.7 GB)"
        # curl.exe resumes an interrupted download with -C -.
        & curl.exe -L -C - --fail --output $dest $url
        if ($LASTEXITCODE -ne 0) { throw "Download failed (curl exit $LASTEXITCODE). Re-run to resume." }
    }
}
if (Test-Path -LiteralPath $dest) {
    $sizeGb = [Math]::Round((Get-Item -LiteralPath $dest).Length / 1GB, 2)
    Write-Output "Model file: $dest ($sizeGb GB)"
    if ($sizeGb -lt 10) { Write-Warning "File looks too small for IQ3_S (expected about 11.7 GB); the download may be incomplete." }
} else {
    Write-Warning "Model file not present yet: $dest"
}
if ($Mode -in @("B", "C", "D") -and -not $SkipServerDownload) {
    # Glimmer needs llama-server as well as the model.  Install the
    # official Windows CUDA build now so the first Start-EVA.ps1 does
    # not stop at a missing executable.  An existing one is kept.
    $llamaServer = Install-LlamaServer -ModelDir $ModelDir -RepoRoot $repoRoot
    Write-Output "llama-server: $llamaServer"
}
$config = [ordered]@{
    mode      = $Mode
    qwen      = "qwen4-35b-a3b"
    glimmer   = "muse-glimmer-1.5-iq3s"
    context   = 8192
    contexts  = @(8192, $GlimmerContext)
    tokens    = @(6144, 6144)
    endpoints = [ordered]@{
        qwen    = "http://127.0.0.1:8000/v1"
        glimmer = "http://127.0.0.1:18082/v1"
    }
}
$configPath = Join-Path $repoRoot "daily-models.json"
$config | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath $configPath -Encoding UTF8
Write-Output "Wrote $configPath (mode $Mode)"
Write-Output ""
Write-Output "Next (one command starts supply, Glimmer and EVA):"
Write-Output "  1. Stop the LAMQ Qwen server (VRAM 16 GB holds one model at a time)."
Write-Output "  2. .\Start-EVA.ps1"
Write-Output "  Mode $Mode is configured; in mode B every task goes to Glimmer and"
Write-Output "  Qwen is only the automatic fallback when Glimmer is not answering."
Write-Output "  Back to Qwen: .\Setup-Glimmer.ps1 -Mode legacy -SkipDownload, stop"
Write-Output "  llama-server, start LAMQ, restart EVA."
