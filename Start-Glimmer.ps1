# Start the Glimmer llama-server EVA talks to (127.0.0.1:18082).
#
# Settings follow the same-GPU (RTX 5060 Ti 16 GB) measurement:
# IQ3_S + Flash Attention on + KV cache q8_0.  Context defaults to
# 32768; 65536 was measured on that card but leaves less headroom
# next to the desktop, so raise it only after 32768 works.
#
#   .\Start-Glimmer.ps1
#   .\Start-Glimmer.ps1 -LlamaServer C:\llama.cpp\llama-server.exe -Context 65536
#   .\Start-Glimmer.ps1 -Background   # detached, log in the model folder
#
# Stop the LAMQ Qwen server first: VRAM 16 GB holds one model at a
# time (each model is about 11.7-11.8 GB).  Without -Background,
# leave this window open while EVA runs; Ctrl+C stops it.
[CmdletBinding()]
param(
    [string]$ModelDir = "C:\EVA-Models",
    [string]$LlamaServer = "",
    [int]$Context = 32768,
    [int]$Port = 18082,
    [switch]$Background,
    [switch]$NoInstall
)
. (Join-Path $PSScriptRoot "LlamaServer.ps1")
$ErrorActionPreference = "Stop"
$model = Join-Path $ModelDir "Muse-Glimmer-1.5-30B-IQ3_S.gguf"
if (-not (Test-Path -LiteralPath $model)) {
    throw "Model file missing: $model. Run .\Setup-Glimmer.ps1 first."
}
if (-not $LlamaServer) {
    $LlamaServer = Find-LlamaServer -ModelDir $ModelDir -RepoRoot $PSScriptRoot
}
if (-not $LlamaServer -and -not $NoInstall) {
    # First run on a machine without llama.cpp: fetch the official
    # Windows CUDA build instead of stopping with instructions.
    $LlamaServer = Install-LlamaServer -ModelDir $ModelDir -RepoRoot $PSScriptRoot
}
if (-not $LlamaServer -or -not (Test-Path -LiteralPath $LlamaServer)) {
    throw ("llama-server.exe not found. Re-run without -NoInstall to " +
        "download it automatically, or get the Windows x64 (CUDA 12) " +
        "and CUDA 12.4 DLLs zips from " +
        "https://github.com/ggml-org/llama.cpp/releases, extract them, " +
        "and pass -LlamaServer <path> " +
        "(Muse Glimmer 1.5 support needs b10353 or newer).")
}
try {
    $existing = Invoke-RestMethod -Uri "http://127.0.0.1:$Port/v1/models" -TimeoutSec 3
    Write-Output "Already serving on port ${Port}: $(@($existing.data | ForEach-Object { $_.id }) -join ', ')"
    return
} catch { }
Write-Output "Starting Glimmer: $model"
Write-Output "Context $Context, port $Port. Check with: (Invoke-RestMethod http://127.0.0.1:$Port/v1/models).data.id"
$serverArgs = @("-m", $model, "--alias", "muse-glimmer-1.5-iq3s",
    "--host", "127.0.0.1", "--port", "$Port", "-c", "$Context", "-np", "1",
    "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0", "-ngl", "99", "--jinja")
if ($Background) {
    $log = Join-Path $ModelDir "glimmer-server.log"
    $errLog = Join-Path $ModelDir "glimmer-server.err.log"
    $proc = Start-Process -FilePath $LlamaServer -ArgumentList $serverArgs `
        -WindowStyle Hidden -RedirectStandardOutput $log `
        -RedirectStandardError $errLog -PassThru
    Write-Output "Glimmer server started in background (pid $($proc.Id), log $log)."
    return
}
& $LlamaServer @serverArgs
