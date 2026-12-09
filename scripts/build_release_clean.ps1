<#
.SYNOPSIS
    Builds OPSEC-clean release binaries with stripped PDB debug directories and remapped host paths,
    then verifies that zero local usernames, `C:\Users\` paths, or `.pdb` strings exist in the output.
#>
$ErrorActionPreference = "Stop"

$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$userHome = $env:USERPROFILE
$cargoHome = if ($env:CARGO_HOME) { $env:CARGO_HOME } else { Join-Path $userHome ".cargo" }

Set-Location $repoRoot

$remapFlags = @(
    "--remap-path-prefix=$repoRoot=/velox",
    "--remap-path-prefix=$cargoHome=/cargo",
    "--remap-path-prefix=$userHome=/home",
    "-C", "link-arg=/DEBUG:NONE"
) -join " "

$env:RUSTFLAGS = $remapFlags
Write-Host "[velox-build] Building frontend (ui)..."
npm.cmd --prefix ui run build
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "[velox-build] Building OPSEC-stripped release binaries (CLI + Tauri production custom-protocol)..."
cargo build --release --bin velox-overlay
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
cargo build --release -p velox-desktop --features custom-protocol
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

$dml = Join-Path $repoRoot "target\release\DirectML.dll"
if ((Test-Path $dml) -and ((Get-Item $dml).Length -eq 0)) {
    Remove-Item $dml -Force
}

$userName = [regex]::Escape($env:USERNAME)
$pattern = "(?i)(C:\\Users\\|$userName|\.pdb)"
$failed = $false

foreach ($bin in @("target\release\velox-overlay.exe", "target\release\velox-desktop.exe")) {
    $full = Join-Path $repoRoot $bin
    $bytes = [System.IO.File]::ReadAllBytes($full)
    $ascii = [System.Text.Encoding]::ASCII.GetString($bytes)
    $utf16 = [System.Text.Encoding]::Unicode.GetString($bytes)
    $hitsA = [regex]::Matches($ascii, $pattern)
    $hitsU = [regex]::Matches($utf16, $pattern)
    $total = $hitsA.Count + $hitsU.Count
    Write-Host "[velox-opsec] $bin -> LEAK_HITS=$total"
    if ($total -gt 0) {
        $failed = $true
        ($hitsA | Select-Object -First 10 | ForEach-Object { $_.Value }) | ForEach-Object { Write-Host "  ASCII_LEAK: $_" }
        ($hitsU | Select-Object -First 10 | ForEach-Object { $_.Value }) | ForEach-Object { Write-Host "  UTF16_LEAK: $_" }
    }
}

if ($failed) {
    Write-Error "Binary OPSEC check failed: embedded local paths or PDB strings detected."
    exit 1
}
Write-Host "[velox-build] Clean OPSEC-verified release binaries ready." -ForegroundColor Green
