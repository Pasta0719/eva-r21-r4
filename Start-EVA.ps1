# Start EVA in its most efficient default state, in one command.
#
# Default model state (mode B, Glimmer alone): Qwen and Glimmer each
# weigh about 11.7-11.8 GB, so VRAM 16 GB cannot hold both; keeping
# both servers up would force partial offload and lose speed.
# Glimmer alone measured faster on this GPU (generation 44.4 vs
# 38.9 tok/s, long-prompt reading 1815 vs 422 tok/s) with a 32768
# context against Qwen's 8192, so every task goes to Glimmer and
# Qwen is only the automatic fallback when Glimmer is not answering.
#
#   .\Start-EVA.ps1
#
# What this does, in order:
#   0. Updates this checkout to the latest main (fast-forward only)
#      and restarts itself once, so starting EVA is also updating
#      EVA; nobody has to git pull by hand and then wonder which
#      build is running.  Local changes, a non-main branch, a
#      diverged history, or a failed fetch never destroy anything:
#      the reason is printed and EVA starts on the current build.
#      -NoUpdate (or EVA_NO_UPDATE=1) skips this step.  The outcome
#      is recorded in <Profile>\startup-update.json.
#   1. If the Glimmer model file exists and daily-models.json does
#      not, writes the mode B config.  An existing config (including
#      an explicit A/C/legacy choice) is respected, never overwritten.
#      Without the model file nothing is configured and EVA starts on
#      Qwen exactly as before.
#   2. Registers/starts the evaluation supply + auto reviewer when
#      the evaluation root is provisioned (-NoSupply to skip).
#   3. Starts the Glimmer server in the background when it is not
#      answering and LAMQ (Qwen) is not holding the VRAM.  When LAMQ
#      is up instead, EVA still starts and falls back to Qwen; stop
#      LAMQ and re-run this to get Glimmer.
#   4. Starts desktop EVA (mascot + AivisSpeech) with the usual
#      profile / evaluation / self-rewrite wiring.
[CmdletBinding()]
param(
    [string]$Profile = "D:\EVA\EVA-Test\profile-20261223b",
    [string]$EvaluationRoot = "D:\EVA\EVA-Eval",
    [string]$ModelDir = "C:\EVA-Models",
    [string]$LlamaServer = "",
    [switch]$NoSupply,
    [switch]$NoUpdate
)
$ErrorActionPreference = "Stop"
$repoRoot = $PSScriptRoot
# A trailing backslash in a path argument breaks Windows PowerShell
# 5.1 native-command quoting when the launcher restarts itself (the
# backslash escapes the closing quote), so strip it up front.  A
# drive root such as C:\ is left alone.
foreach ($pathVar in @("Profile", "EvaluationRoot", "ModelDir")) {
    $pathValue = Get-Variable -Name $pathVar -ValueOnly
    if ($pathValue.Length -gt 3) {
        Set-Variable -Name $pathVar -Value $pathValue.TrimEnd("\")
    }
}

function Test-ModelServed([string]$Url, [string]$Id) {
    try {
        $models = Invoke-RestMethod -Uri $Url -TimeoutSec 3
        return @($models.data | ForEach-Object { $_.id }) -contains $Id
    } catch {
        return $false
    }
}

function Write-UpdateRecord([hashtable]$Record) {
    # The outcome is readable from the profile directory afterwards,
    # so "which build started, and did the update happen" never has
    # to be guessed from console scrollback.
    try {
        if (Test-Path -LiteralPath $Profile -PathType Container) {
            $Record["at"] = (Get-Date).ToUniversalTime().ToString("o")
            $json = $Record | ConvertTo-Json -Depth 4
            [IO.File]::WriteAllText(
                (Join-Path $Profile "startup-update.json"), $json,
                (New-Object Text.UTF8Encoding($false)))
        } else {
            # Never silent: on a first launch with no profile folder
            # yet, the record has nowhere to go and the profile check
            # below is about to stop the launch, so say so here.
            Write-Warning ("Profile folder $Profile does not exist, so the " +
                "update outcome ($($Record.result)) was not recorded.")
        }
    } catch {
        Write-Warning "Could not record the update outcome: $($_.Exception.Message)"
    }
}

# --- Step 0: update to the latest main, then restart once. --------
if ($env:EVA_SELF_UPDATED -ne "1") {
    $update = @{ result = "skipped"; reason = ""; from = ""; to = "" }
    $priorPreference = $ErrorActionPreference
    $priorTerminalPrompt = $env:GIT_TERMINAL_PROMPT
    $priorGcmInteractive = $env:GCM_INTERACTIVE
    $ErrorActionPreference = "Continue"
    # The update must never hang the first launch on a credential
    # prompt: a fetch that needs interaction simply fails, the
    # reason is printed, and EVA starts on the current build.
    $env:GIT_TERMINAL_PROMPT = "0"
    $env:GCM_INTERACTIVE = "never"
    try {
        if ($NoUpdate -or $env:EVA_NO_UPDATE -in @("1", "true", "yes")) {
            $update.reason = "update disabled (-NoUpdate / EVA_NO_UPDATE)"
            Write-Output "Skipping the self-update (-NoUpdate). Starting the current build."
        } elseif (-not (Get-Command git -ErrorAction SilentlyContinue)) {
            $update.reason = "git not found on PATH"
            Write-Warning "git was not found, so EVA cannot update itself. Starting the current build."
        } elseif (-not $repoRoot -or
                -not (Test-Path -LiteralPath (Join-Path $repoRoot ".git"))) {
            $update.reason = "not a git checkout"
            Write-Warning "This folder is not a git checkout, so EVA cannot update itself. Starting the current build."
        } else {
            $branch = ((& git -C $repoRoot rev-parse --abbrev-ref HEAD 2>$null) -join "`n").Trim()
            $head = ((& git -C $repoRoot rev-parse --verify -q "HEAD^{commit}" 2>$null) -join "`n").Trim()
            $update.from = $head
            $update.to = $head
            # Untracked files do not block the update: a fast-forward
            # never overwrites them (git refuses if one is in the
            # way), and counting them once disabled self-update
            # forever after any stray file landed in the checkout.
            # Tracked local changes still block it.
            $dirty = ((& git -C $repoRoot status --porcelain --untracked-files=no 2>$null) -join "`n").Trim()
            $statusExit = $LASTEXITCODE
            if (-not $branch -or $head.Length -lt 7) {
                $update.reason = "could not read the current branch/HEAD (git error)"
                Write-Warning "Could not read this checkout's branch/HEAD, so it was left untouched. Starting the current build."
            } elseif ($branch -ne "main") {
                $update.reason = "on branch '$branch', not main"
                Write-Warning "This checkout is on branch '$branch', not main, so it was left untouched. Starting the current build."
            } elseif ($statusExit -ne 0) {
                $update.reason = "git status failed"
                Write-Warning "Could not check for local changes, so the self-update was skipped. Starting the current build."
            } elseif ($dirty) {
                $update.reason = "local changes present"
                Write-Warning "Local changes are present, so the self-update was skipped to avoid destroying them. Starting the current build."
            } else {
                & git -C $repoRoot fetch --quiet origin main 2>$null
                if ($LASTEXITCODE -ne 0) {
                    $update.reason = "git fetch failed (offline?)"
                    Write-Warning "Could not fetch the latest EVA (offline?). Starting the current build."
                } else {
                    # FETCH_HEAD is what this fetch actually brought
                    # in; origin/main only moves when the clone's
                    # refspec says so.  Fast-forwarding to FETCH_HEAD
                    # also avoids a second network round trip (the
                    # old pull) that could fail after a good fetch.
                    $remote = ((& git -C $repoRoot rev-parse --verify -q "FETCH_HEAD^{commit}" 2>$null) -join "`n").Trim()
                    if ($remote.Length -lt 7) {
                        $update.reason = "fetched main could not be read"
                        Write-Warning "The fetched EVA version could not be read. Starting the current build."
                    } elseif ($remote -eq $head) {
                        $update.result = "up_to_date"
                        Write-Output "EVA is already up to date ($($head.Substring(0, 7)))."
                    } else {
                        & git -C $repoRoot merge-base --is-ancestor HEAD FETCH_HEAD 2>$null
                        if ($LASTEXITCODE -ne 0) {
                            $update.reason = "local history has diverged from origin/main"
                            Write-Warning "This checkout has diverged from origin/main, so it was left untouched. Starting the current build."
                        } else {
                            & git -C $repoRoot merge --ff-only --quiet FETCH_HEAD 2>$null
                            if ($LASTEXITCODE -ne 0) {
                                $update.reason = "git merge --ff-only failed"
                                Write-Warning "The self-update failed (an untracked file may be in the way). Starting the current build."
                            } else {
                                $update.result = "updated"
                                $update.to = $remote
                                Write-Output ("EVA updated $($head.Substring(0, 7)) -> " +
                                    "$($remote.Substring(0, 7)). Restarting the launcher once.")
                            }
                        }
                    }
                }
            }
        }
    } catch {
        $update.result = "skipped"
        $update.reason = "update check failed: $($_.Exception.Message)"
        Write-Warning "The self-update check failed ($($_.Exception.Message)). Starting the current build."
    } finally {
        $ErrorActionPreference = $priorPreference
        $env:GIT_TERMINAL_PROMPT = $priorTerminalPrompt
        $env:GCM_INTERACTIVE = $priorGcmInteractive
    }
    Write-UpdateRecord $update
    if ($update.result -eq "updated") {
        # The running launcher is still the old file; restart it once
        # so the new startup logic is what actually starts EVA.  The
        # environment flag keeps the restarted copy from updating (or
        # overwriting the record) again.  Restore the flag afterwards
        # so a later launch from the same PowerShell window is not
        # silently pinned to no-update.
        $priorSelfUpdated = $env:EVA_SELF_UPDATED
        $env:EVA_SELF_UPDATED = "1"
        $restartArgs = @("-NoProfile", "-ExecutionPolicy", "Bypass",
            "-File", $PSCommandPath,
            "-Profile", $Profile, "-EvaluationRoot", $EvaluationRoot,
            "-ModelDir", $ModelDir, "-NoUpdate")
        if ($LlamaServer) { $restartArgs += @("-LlamaServer", $LlamaServer) }
        if ($NoSupply) { $restartArgs += "-NoSupply" }
        try {
            & powershell.exe @restartArgs
            $restartExit = $LASTEXITCODE
        } finally {
            $env:EVA_SELF_UPDATED = $priorSelfUpdated
        }
        exit $restartExit
    }
}

if (-not (Test-Path -LiteralPath (Join-Path $Profile "daily-profile.json") -PathType Leaf)) {
    throw ("Daily profile not found: $Profile. Pass -Profile <path> for the " +
        "existing EVA individual; refusing to create a new one by accident.")
}

$modelFile = Join-Path $ModelDir "Muse-Glimmer-1.5-30B-IQ3_S.gguf"
$configPath = Join-Path $repoRoot "daily-models.json"
$glimmerReady = (Test-Path -LiteralPath $modelFile -PathType Leaf) -and
    (Get-Item -LiteralPath $modelFile).Length -gt 10GB
if ($glimmerReady -and -not (Test-Path -LiteralPath $configPath -PathType Leaf)) {
    & (Join-Path $repoRoot "Setup-Glimmer.ps1") -ModelDir $ModelDir -SkipDownload
} elseif (-not $glimmerReady) {
    Write-Warning ("Glimmer model not found at $modelFile; starting on Qwen " +
        "as before. Run .\Setup-Glimmer.ps1 once to enable the Glimmer default.")
}

if (-not $NoSupply -and
        (Test-Path -LiteralPath (Join-Path $EvaluationRoot "inbox") -PathType Container)) {
    & powershell.exe -NoProfile -ExecutionPolicy Bypass `
        -File (Join-Path $repoRoot "work\operator\Register-Supply.ps1") `
        -Profile $Profile -Root $EvaluationRoot -Start
    if ($LASTEXITCODE -ne 0) {
        Write-Warning "Register-Supply.ps1 exited with $LASTEXITCODE; starting EVA anyway."
    }
}

$mode = ""
if (Test-Path -LiteralPath $configPath -PathType Leaf) {
    try {
        $mode = (Get-Content -LiteralPath $configPath -Raw -Encoding UTF8 |
            ConvertFrom-Json).mode
    } catch {
        Write-Warning "daily-models.json is unreadable; EVA startup will report the exact problem."
    }
}
if ($glimmerReady -and $mode -in @("B", "C")) {
    $glimmerUp = Test-ModelServed "http://127.0.0.1:18082/v1/models" "muse-glimmer-1.5-iq3s"
    if (-not $glimmerUp) {
        $qwenUp = Test-ModelServed "http://127.0.0.1:8000/v1/models" "qwen4-35b-a3b"
        if ($qwenUp -and $mode -eq "B") {
            Write-Warning ("LAMQ (Qwen) is holding the VRAM, so Glimmer cannot " +
                "load. EVA starts on the Qwen fallback; stop LAMQ and re-run " +
                ".\Start-EVA.ps1 to use Glimmer.")
        } else {
            try {
                $startArgs = @{ ModelDir = $ModelDir; Background = $true }
                if ($LlamaServer) { $startArgs.LlamaServer = $LlamaServer }
                & (Join-Path $repoRoot "Start-Glimmer.ps1") @startArgs
                $deadline = (Get-Date).AddSeconds(180)
                Write-Output "Waiting for Glimmer (llama-server, 127.0.0.1:18082) to start..."
                while (-not (Test-ModelServed "http://127.0.0.1:18082/v1/models" "muse-glimmer-1.5-iq3s")) {
                    if ((Get-Date) -gt $deadline) {
                        Write-Warning ("Glimmer (llama-server) did not answer within 180 seconds. " +
                            "Starting EVA anyway (Qwen fallback / auto-reconnect). " +
                            "Check $ModelDir\glimmer-server.err.log.")
                        break
                    }
                    Start-Sleep -Seconds 3
                }
            } catch {
                Write-Warning ("Could not start Glimmer (llama-server): " +
                    "$($_.Exception.Message) Starting EVA anyway " +
                    "(Qwen fallback / auto-reconnect).")
            }
        }
    }
}

$desktopArgs = @{ Profile = $Profile }
if (Test-Path -LiteralPath $EvaluationRoot -PathType Container) {
    $desktopArgs.EvaluationRoot = $EvaluationRoot
    $selfRewrite = Join-Path $EvaluationRoot "self-rewrite"
    if (Test-Path -LiteralPath $selfRewrite -PathType Container) {
        $desktopArgs.SelfRewriteRoot = $selfRewrite
    }
}
# Reset first so a stale code from an earlier step (for example a
# failed Register-Supply that was warned about and skipped) is not
# reported as EVA's own exit code if the desktop script returns.
$LASTEXITCODE = 0
& (Join-Path $repoRoot "Start-Desktop-EVA.ps1") @desktopArgs
exit $LASTEXITCODE
