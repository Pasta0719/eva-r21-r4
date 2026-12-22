$ErrorActionPreference = 'Stop'
$addresses = @('127.0.0.1', '0.0.0.0', '::', '::1')
$listeners = @(Get-NetTCPConnection -LocalPort 8000 -State Listen |
    Where-Object { $_.LocalAddress -in $addresses } |
    Select-Object -ExpandProperty OwningProcess -Unique)
if ($listeners.Count -ne 1) { throw 'The local port does not have one identifiable listener.' }
$process = Get-CimInstance -ClassName Win32_Process -Filter ('ProcessId = ' + [int]$listeners[0])
if (-not $process.ExecutablePath -or -not $process.CommandLine) { throw 'Cannot read the listener identity.' }
$hasher = [System.Security.Cryptography.SHA256]::Create()
try {
    $launch = [BitConverter]::ToString($hasher.ComputeHash([Text.Encoding]::UTF8.GetBytes($process.CommandLine)))
    [ordered]@{
        image_sha256 = (Get-FileHash -LiteralPath $process.ExecutablePath -Algorithm SHA256).Hash.ToLowerInvariant()
        launch_sha256 = $launch.Replace('-', '').ToLowerInvariant()
        process_id = [int]$process.ProcessId
        executable = [System.IO.Path]::GetFileName($process.ExecutablePath)
        creation_utc = $process.CreationDate.ToUniversalTime().ToString('o')
    } | ConvertTo-Json -Compress
} finally {
    $hasher.Dispose()
}
