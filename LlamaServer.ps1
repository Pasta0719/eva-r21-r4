# Shared llama-server discovery and installation for EVA's Glimmer path.
#
# Dot-source this file, then call Find-LlamaServer or
# Install-LlamaServer.  An existing llama-server is always preferred.
# When none exists, Install-LlamaServer downloads the official
# llama.cpp Windows x64 CUDA 12.4 build plus its matching CUDA DLL
# package from ggml-org/llama.cpp releases and extracts both into
# <ModelDir>\llama.cpp.  Muse Glimmer support shipped in llama.cpp
# b10353, so older builds are refused instead of being installed and
# then failing to load the model.
#
# Verified 2026-12-24 on the official releases page: the newest
# release was b13679 with assets
#   llama-b13679-bin-win-cuda-12.4-x64.zip
#   cudart-llama-bin-win-cuda-12.4-x64.zip
# The installer asks the GitHub API for the newest release first and
# falls back to that verified build when the API cannot be read.

$script:LlamaServerMinBuild = 10353
$script:LlamaServerFallbackTag = "b13679"

function Find-LlamaServer {
    param(
        [string]$ModelDir = "C:\EVA-Models",
        [string]$RepoRoot = $PSScriptRoot
    )
    $found = Get-Command llama-server.exe -ErrorAction SilentlyContinue
    if ($found) { return $found.Source }
    foreach ($candidate in @(
            (Join-Path $ModelDir "llama.cpp\llama-server.exe"),
            "C:\llama.cpp\llama-server.exe",
            (Join-Path $RepoRoot "llama.cpp\llama-server.exe"),
            (Join-Path $ModelDir "llama-server.exe"))) {
        if (Test-Path -LiteralPath $candidate -PathType Leaf) {
            return $candidate
        }
    }
    return ""
}

function Get-LlamaCppRelease {
    # Returns @{ Tag; Build; ServerUrl; RuntimeUrl; ServerName; RuntimeName }
    # for the newest official release, or the verified fallback build
    # when the API is unreachable.  Throws with a plain reason when a
    # release is found but has no usable Windows CUDA 12 assets.
    $tag = ""
    $assets = @()
    try {
        $headers = @{ "User-Agent" = "EVA-Setup-Glimmer" }
        $releases = Invoke-RestMethod -Headers $headers -TimeoutSec 30 `
            -Uri "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=1"
        $release = @($releases) | Select-Object -First 1
        if ($release) {
            $tag = [string]$release.tag_name
            $assets = @($release.assets)
        }
    } catch {
        Write-Warning ("Could not check the newest llama.cpp release " +
            "($($_.Exception.Message)). Using the verified " +
            "$script:LlamaServerFallbackTag instead.")
    }
    if (-not $tag) { $tag = $script:LlamaServerFallbackTag }
    if ($tag -notmatch '^b(\d+)$') {
        throw "Could not parse the llama.cpp release tag: $tag"
    }
    $build = [int]$Matches[1]
    if ($build -lt $script:LlamaServerMinBuild) {
        throw ("llama.cpp $tag is too old for Muse Glimmer 1.5 " +
            "(needs b$script:LlamaServerMinBuild or newer).")
    }
    $serverName = "llama-$tag-bin-win-cuda-12.4-x64.zip"
    $runtimeName = "cudart-llama-bin-win-cuda-12.4-x64.zip"
    $serverUrl = "https://github.com/ggml-org/llama.cpp/releases/download/$tag/$serverName"
    $runtimeUrl = "https://github.com/ggml-org/llama.cpp/releases/download/$tag/$runtimeName"
    if ($assets.Count -gt 0) {
        # The API answered: only use asset URLs it actually listed, so
        # a renamed asset fails here with a clear reason instead of a
        # 404 halfway through the download.
        $serverAsset = $assets | Where-Object { $_.name -eq $serverName } |
            Select-Object -First 1
        $runtimeAsset = $assets | Where-Object { $_.name -eq $runtimeName } |
            Select-Object -First 1
        if (-not $serverAsset -or -not $runtimeAsset) {
            throw ("llama.cpp $tag has no Windows CUDA 12.4 assets " +
                "($serverName / $runtimeName).")
        }
        $serverUrl = [string]$serverAsset.browser_download_url
        $runtimeUrl = [string]$runtimeAsset.browser_download_url
    }
    return @{
        Tag         = $tag
        Build       = $build
        ServerName  = $serverName
        RuntimeName = $runtimeName
        ServerUrl   = $serverUrl
        RuntimeUrl  = $runtimeUrl
    }
}

function Install-LlamaServer {
    param(
        [string]$ModelDir = "C:\EVA-Models",
        [string]$RepoRoot = $PSScriptRoot
    )
    $existing = Find-LlamaServer -ModelDir $ModelDir -RepoRoot $RepoRoot
    if ($existing) {
        Write-Host "llama-server already exists: $existing"
        return $existing
    }
    $installDir = Join-Path $ModelDir "llama.cpp"
    $manual = ("To install manually, get the Windows x64 (CUDA 12) " +
        "and CUDA 12.4 DLLs zips from " +
        "https://github.com/ggml-org/llama.cpp/releases, extract both " +
        "into $installDir, then re-run.")
    try {
        $release = Get-LlamaCppRelease
    } catch {
        throw "Could not obtain llama-server: $($_.Exception.Message) $manual"
    }
    Write-Host ("llama-server not found; downloading official " +
        "llama.cpp $($release.Tag) (Windows CUDA 12.4 build plus CUDA " +
        "DLLs, about 800 MB total).")
    if (-not (Test-Path -LiteralPath $installDir)) {
        New-Item -ItemType Directory -Path $installDir -Force | Out-Null
    }
    foreach ($item in @(
            @{ Name = $release.ServerName; Url = $release.ServerUrl },
            @{ Name = $release.RuntimeName; Url = $release.RuntimeUrl })) {
        $zip = Join-Path $installDir $item.Name
        Write-Host "Downloading $($item.Url)"
        Write-Host "-> $zip"
        # curl.exe resumes an interrupted download with -C -.
        & curl.exe -L -C - --fail --output $zip $item.Url
        if ($LASTEXITCODE -ne 0) {
            throw ("llama.cpp download failed (curl exit $LASTEXITCODE). " +
                "Re-running resumes the download. $manual")
        }
        try {
            Expand-Archive -LiteralPath $zip -DestinationPath $installDir -Force
        } catch {
            throw ("Could not extract llama.cpp: $($_.Exception.Message) $manual")
        }
    }
    $installed = Join-Path $installDir "llama-server.exe"
    if (-not (Test-Path -LiteralPath $installed -PathType Leaf)) {
        # Some builds nest the binaries in a subfolder; accept that
        # instead of failing after a successful download.
        $nested = Get-ChildItem -LiteralPath $installDir -Recurse `
            -Filter "llama-server.exe" -File -ErrorAction SilentlyContinue |
            Select-Object -First 1
        if ($nested) { $installed = $nested.FullName }
    }
    if (-not (Test-Path -LiteralPath $installed -PathType Leaf)) {
        throw ("llama-server.exe not found after extraction: $installDir $manual")
    }
    Set-Content -LiteralPath (Join-Path $installDir "eva-llama-version.txt") `
        -Value $release.Tag -Encoding UTF8
    Write-Host "Installed llama-server: $installed ($($release.Tag))"
    return $installed
}
