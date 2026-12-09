#Requires -RunAsAdministrator
<#
.SYNOPSIS
    Installs a Windows OCR language pack for Velox Overlay (e.g. en-US, ja-JP, ru-RU, de-DE, zh-CN, ko-KR).
.EXAMPLE
    .\scripts\install_ocr_pack.ps1 -Lang ja-JP
    .\scripts\install_ocr_pack.ps1 -Lang en-US
#>

param(
    [Parameter(Mandatory = $true)]
    [ValidateSet(
        "en-US", "tr-TR", "de-DE", "fr-FR", "es-ES", "it-IT", "pt-BR",
        "ru-RU", "uk-UA", "ja-JP", "zh-CN", "zh-TW", "ko-KR", "ar-SA",
        "nl-NL", "pl-PL", "sv-SE", "el-GR", "hi-IN"
    )]
    [string]$Lang
)

$ErrorActionPreference = "Stop"
$capName = "Language.OCR~~~$Lang~0.0.1.0"

Write-Host "[velox-overlay] Checking capability: $capName"
$cap = Get-WindowsCapability -Online -Name $capName

if ($cap.State -eq "Installed") {
    Write-Host "[velox-overlay] OCR pack $Lang is already installed." -ForegroundColor Green
    exit 0
}

Write-Host "[velox-overlay] Installing $capName..."
Add-WindowsCapability -Online -Name $capName | Out-Null

$verify = Get-WindowsCapability -Online -Name $capName
if ($verify.State -eq "Installed") {
    Write-Host "[velox-overlay] Installed $Lang OCR pack successfully." -ForegroundColor Green
} else {
    Write-Error "Failed to install ${capName}: state=$($verify.State)"
}
