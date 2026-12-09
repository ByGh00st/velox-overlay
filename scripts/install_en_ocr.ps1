#Requires -RunAsAdministrator
<#
.SYNOPSIS
    Installs the Windows en-US OCR language capability for optimal English text recognition.
.DESCRIPTION
    velox-overlay automatically uses en-US WinRT OCR when installed and falls back to the
    system profile OCR language otherwise. Installing en-US improves Latin character
    disambiguation (I/i vs Turkish I/İ/ı) and English word-boundary accuracy.
#>

$ErrorActionPreference = "Stop"
$capName = "Language.OCR~~~en-US~0.0.1.0"

Write-Host "[velox-overlay] Checking capability: $capName"
$cap = Get-WindowsCapability -Online -Name $capName

if ($cap.State -eq "Installed") {
    Write-Host "[velox-overlay] en-US OCR pack is already installed." -ForegroundColor Green
    exit 0
}

Write-Host "[velox-overlay] Installing $capName (requires Windows Update access)..."
Add-WindowsCapability -Online -Name $capName | Out-Null

$verify = Get-WindowsCapability -Online -Name $capName
if ($verify.State -eq "Installed") {
    Write-Host "[velox-overlay] Successfully installed en-US OCR pack." -ForegroundColor Green
} else {
    Write-Error "Capability installation did not reach Installed state: $($verify.State)"
}
