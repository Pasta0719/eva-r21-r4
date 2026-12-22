[CmdletBinding()]
param([ValidateSet('Crossref','Wikipedia','arXiv')][string[]]$PublicProvider = @('Crossref'))

$ErrorActionPreference = 'Stop'
$app = Join-Path $PSScriptRoot 'work\EVA'
$python = Join-Path $app '.venv\Scripts\python.exe'
$models = Invoke-RestMethod -Uri 'http://127.0.0.1:8000/v1/models' -TimeoutSec 5
if (@($models.data | ForEach-Object { $_.id }) -notcontains 'qwen4-35b-a3b') {
    throw 'LAMQ did not report qwen4-35b-a3b on localhost:8000. Nothing was started.'
}
if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
    & powershell.exe -NoProfile -ExecutionPolicy RemoteSigned -File (Join-Path $app 'Setup-Daily.ps1')
    if ($LASTEXITCODE -ne 0) { throw 'Daily setup failed.' }
}
$profile = Join-Path $PSScriptRoot ('CitationRun-' + [guid]::NewGuid().ToString('N'))
$log = Join-Path $profile 'r4-citation-diagnostics.jsonl'
$saved = $env:EVA_R4_CITATION_DIAGNOSTICS
$cli = @('-B','-X','utf8','-m','eva','--daily','--data-dir',$profile,
    '--experiment-dir',(Join-Path $profile 'experiments'),'--public-research')
foreach ($provider in $PublicProvider) { $cli += @('--public-provider',$provider) }

Push-Location -LiteralPath $app
try {
    $env:EVA_R4_CITATION_DIAGNOSTICS = '1'
    Write-Host "EVA_R4_CITATION_PROFILE=$profile"
    Write-Host "EVA_R4_CITATION_LOG=$log"
    & $python @cli
    if ($LASTEXITCODE -ne 0) { throw "EVA exited with code $LASTEXITCODE" }
} finally {
    $env:EVA_R4_CITATION_DIAGNOSTICS = $saved
    Pop-Location
}
