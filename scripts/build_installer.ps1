<#
.SYNOPSIS
    Compile SilentSpeak Windows Setup installer via Inno Setup 6 (ISCC.exe).
.DESCRIPTION
    Verifies dist\SilentSpeak\SilentSpeak.exe and packaging\redist\vc_redist.x64.exe,
    reads __version__ from silentspeak\__version__.py, and compiles
    dist\installer\SilentSpeak-<version>-Setup.exe completely offline.
#>
param(
    [switch]$RebuildBundle
)

$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectRoot

$Python = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
$BundleExe = Join-Path $ProjectRoot "dist\SilentSpeak\SilentSpeak.exe"
$VcRedist = Join-Path $ProjectRoot "packaging\redist\vc_redist.x64.exe"
$IssPath = Join-Path $ProjectRoot "packaging\SilentSpeak.iss"

if ($RebuildBundle -or -not (Test-Path $BundleExe)) {
    Write-Host "=== Building PyInstaller bundle first ==="
    & powershell -ExecutionPolicy Bypass -File (Join-Path $ProjectRoot "scripts\build_windows.ps1")
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

if (-not (Test-Path $BundleExe)) {
    throw "PyInstaller bundle missing at $BundleExe. Run scripts\build_windows.ps1 first."
}
if (-not (Test-Path $VcRedist)) {
    throw "Offline vc_redist.x64.exe missing at $VcRedist."
}

$vcSize = (Get-Item $VcRedist).Length
if ($vcSize -lt 10MB) {
    throw "vc_redist.x64.exe looks incomplete ($vcSize bytes)."
}
$vcSig = Get-AuthenticodeSignature $VcRedist
if ($vcSig.Status -ne "Valid") {
    throw "vc_redist.x64.exe signature check failed: $($vcSig.Status)"
}

$Version = & $Python -c "from silentspeak.__version__ import __version__; print(__version__)"
if ($LASTEXITCODE -ne 0 -or [string]::IsNullOrWhiteSpace($Version)) {
    throw "Failed to read SilentSpeak version from silentspeak/__version__.py"
}
$Version = $Version.Trim()

$IsccCandidates = @(
    (Join-Path $env:LOCALAPPDATA "Programs\Inno Setup 6\ISCC.exe"),
    "C:\Program Files (x86)\Inno Setup 6\ISCC.exe",
    "C:\Program Files\Inno Setup 6\ISCC.exe"
)
$Iscc = $IsccCandidates | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $Iscc) {
    $cmd = Get-Command iscc.exe -ErrorAction SilentlyContinue
    if ($cmd) { $Iscc = $cmd.Source }
}
if (-not $Iscc) {
    throw "Inno Setup 6 compiler (ISCC.exe) not found."
}

Write-Host "=== Compiling SilentSpeak v$Version installer with $Iscc ==="
& $Iscc "/DMyAppVersion=$Version" $IssPath
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

$SetupExe = Join-Path $ProjectRoot "dist\installer\SilentSpeak-$Version-Setup.exe"
if (-not (Test-Path $SetupExe)) {
    throw "Expected installer missing: $SetupExe"
}

$setupMB = (Get-Item $SetupExe).Length / 1MB
Write-Host ("[PASS] Installer built: {0} ({1:N2} MB)" -f $SetupExe, $setupMB)
