# Run from a quiet Windows x86-64 host. Keep evidence outside ephemeral builds.
param([Parameter(Mandatory=$true)][string]$Report)
$ErrorActionPreference = 'Stop'
$Report = [IO.Path]::GetFullPath($Report)
if (Test-Path -LiteralPath $Report) { throw 'Use a new report path' }
$work = Join-Path ([IO.Path]::GetTempPath()) ([IO.Path]::GetRandomFileName())
New-Item -ItemType Directory -Path $work | Out-Null
try {
    $exe = Join-Path $work 'simd_probe.exe'
    $source = Join-Path $PSScriptRoot '../examples/simd_probe.rs'
    $compiler = rustc -vV
    if ($LASTEXITCODE -ne 0 -or !($compiler -match '^host: x86_64-pc-windows')) { throw 'Native x64 Rust required' }
    rustc --edition 2024 -O $source -o $exe
    if ($LASTEXITCODE -ne 0) { throw 'Compilation failed' }
    & $exe --check-only
    if ($LASTEXITCODE -ne 0) { throw 'AVX2 parity failed' }
    $cpu = Get-CimInstance Win32_Processor
    $os = Get-CimInstance Win32_OperatingSystem
    $mem = Get-CimInstance Win32_PerfFormattedData_PerfOS_Memory
    $jobs = Get-Process | Sort-Object PrivateMemorySize64 -Descending | Select-Object -First 5 ProcessName,PrivateMemorySize64
    $samples = & $exe
    if ($LASTEXITCODE -ne 0 -or ($samples -match 'median_paired_ratio=').Count -ne 12 -or $samples[-1] -ne 'Bitwise checks passed') { throw 'Incomplete AVX2 run' }
    $record = [ordered]@{
        cpu = $cpu.Name
        load_percent = $cpu.LoadPercentage
        free_kib = $os.FreePhysicalMemory
        commit = $mem.CommittedBytes
        limit = $mem.CommitLimit
        processes = $jobs
        rustc = $compiler
        measurements = $samples
    }
    $record | ConvertTo-Json -Depth 4 | Out-File -FilePath $Report -Encoding utf8 -NoClobber
    $samples
} finally {
    Remove-Item -LiteralPath $work -Recurse -Force
}
