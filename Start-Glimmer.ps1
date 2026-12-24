# Start the Glimmer llama-server EVA talks to (127.0.0.1:18082).
#
# Settings follow the same-GPU (RTX 5060 Ti 16 GB) measurement:
# IQ3_S + Flash Attention on + KV cache q8_0.  Context defaults to
# 32768; 65536 was measured on that card but leaves less headroom
# next to the desktop, so raise it only after 32768 works.
#
#   .\Start-Glimmer.ps1
#   .\Start-Glimmer.ps1 -LlamaServer C:\llama.cpp\llama-server.exe -Context 65536
#
# Stop the LAMQ Qwen server first: VRAM 16 GB holds one model at a
# time.  Leave this window open while EVA runs; Ctrl+C stops it.
[CmdletBinding()]
param(
    [string]$ModelDir = "C:\EVA-Models",
    [string]$LlamaServer = "",
    [int]$Context = 32768,
    [int]$Port = 18082
)
$ErrorActionPreference = "Stop"
$model = Join-Path $ModelDir "Muse-Glimmer-1.5-30B-IQ3_S.gguf"
if (-not (Test-Path -LiteralPath $model)) {
    throw "Model file missing: $model. Run .\Setup-Glimmer.ps1 first."
}
if (-not $LlamaServer) {
    $found = Get-Command llama-server.exe -ErrorAction SilentlyContinue
    if ($found) { $LlamaServer = $found.Source }
}
if (-not $LlamaServer -or -not (Test-Path -LiteralPath $LlamaServer)) {
    throw ("llama-server.exe not found. Get a recent CUDA build from " +
        "https://github.com/ggml-org/llama.cpp/releases (needs Muse Glimmer 1.5 " +
        "support, Dec 2026 or later), unzip it, and pass -LlamaServer <path>.")
}
try {
    $existing = Invoke-RestMethod -Uri "http://127.0.0.1:$Port/v1/models" -TimeoutSec 3
    Write-Output "Already serving on port ${Port}: $(@($existing.data | ForEach-Object { $_.id }) -join ', ')"
    return
} catch { }
Write-Output "Starting Glimmer: $model"
Write-Output "Context $Context, port $Port. Check with: (Invoke-RestMethod http://127.0.0.1:$Port/v1/models).data.id"
& $LlamaServer -m $model --alias muse-glimmer-1.5-iq3s `
    --host 127.0.0.1 --port $Port -c $Context -np 1 `
    -fa on -ctk q8_0 -ctv q8_0 -ngl 99 --jinja
