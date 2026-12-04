<#
.SYNOPSIS
    End-to-end release pipeline for SilentSpeak Windows distribution.
.DESCRIPTION
    Runs privacy audit, flake8 lint, full pytest suite, PyInstaller release build
    (+ frozen --selftest), Inno Setup offline installer compile, and generates
    dist\installer\SHA256SUMS.txt. Stops immediately on any failure.
#>
$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectRoot

$Python = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
$Flake8 = Join-Path $ProjectRoot ".venv\Scripts\flake8.exe"
$Pytest = Join-Path $ProjectRoot ".venv\Scripts\pytest.exe"

if (-not (Test-Path $Python)) { throw "Missing .venv Python at $Python" }
if (-not (Test-Path $Flake8)) { throw "Missing flake8 at $Flake8" }
if (-not (Test-Path $Pytest)) { throw "Missing pytest at $Pytest" }

Write-Host "=== [1/6] Offline Privacy Audit ==="
& $Python (Join-Path $ProjectRoot "scripts\verify_privacy.py")
if ($LASTEXITCODE -ne 0) { throw "verify_privacy.py failed with exit code $LASTEXITCODE" }

Write-Host "=== [2/6] Flake8 Lint Check ==="
& $Flake8 silentspeak main.py scripts tests
if ($LASTEXITCODE -ne 0) { throw "flake8 failed with exit code $LASTEXITCODE" }

Write-Host "=== [3/6] Full Test Suite (pytest) ==="
& $Pytest -q
if ($LASTEXITCODE -ne 0) { throw "pytest failed with exit code $LASTEXITCODE" }

Write-Host "=== [4/6] PyInstaller Release Build + Frozen --selftest ==="
& powershell -ExecutionPolicy Bypass -File (Join-Path $ProjectRoot "scripts\build_windows.ps1")
if ($LASTEXITCODE -ne 0) { throw "build_windows.ps1 failed with exit code $LASTEXITCODE" }

Write-Host "=== [5/6] Inno Setup Offline Installer ==="
& powershell -ExecutionPolicy Bypass -File (Join-Path $ProjectRoot "scripts\build_installer.ps1")
if ($LASTEXITCODE -ne 0) { throw "build_installer.ps1 failed with exit code $LASTEXITCODE" }

Write-Host "=== [6/6] Generating SHA256SUMS.txt ==="
$Version = (& $Python -c "from silentspeak.__version__ import __version__; print(__version__)").Trim()
if ($LASTEXITCODE -ne 0 -or [string]::IsNullOrWhiteSpace($Version)) {
    throw "Could not determine version from silentspeak/__version__.py"
}

$InstallerDir = Join-Path $ProjectRoot "dist\installer"
$SetupExe = Join-Path $InstallerDir "SilentSpeak-$Version-Setup.exe"
$AppExe = Join-Path $ProjectRoot "dist\SilentSpeak\SilentSpeak.exe"

if (-not (Test-Path $SetupExe)) { throw "Missing setup executable: $SetupExe" }
if (-not (Test-Path $AppExe)) { throw "Missing bundle executable: $AppExe" }

$ChecksumPath = Join-Path $InstallerDir "SHA256SUMS.txt"
$setupHash = (Get-FileHash -Path $SetupExe -Algorithm SHA256).Hash.ToLowerInvariant()
$appHash = (Get-FileHash -Path $AppExe -Algorithm SHA256).Hash.ToLowerInvariant()

$lines = @(
    "$setupHash  SilentSpeak-$Version-Setup.exe",
    "$appHash  ../SilentSpeak/SilentSpeak.exe"
)
Set-Content -Path $ChecksumPath -Value $lines -Encoding ascii

Write-Host "[PASS] Release v$Version built and verified."
Write-Host "  Installer : $SetupExe"
Write-Host "  Checksums : $ChecksumPath"
Get-Content $ChecksumPath
