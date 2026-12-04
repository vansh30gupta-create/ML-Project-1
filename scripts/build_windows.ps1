<#
.SYNOPSIS
    Build the standalone SilentSpeak Windows one-folder bundle via PyInstaller.
.DESCRIPTION
    Builds the windowed release bundle in dist\SilentSpeak\ and optionally builds
    the console-enabled debug bundle in dist\SilentSpeak_Debug\. Verifies privacy,
    absence of torch/legacy artifacts, and offline --selftest.
#>
param(
    [switch]$IncludeDebug,
    [switch]$DebugOnly,
    [switch]$SkipSelftest
)

$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectRoot

$Python = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
$PyInstaller = Join-Path $ProjectRoot ".venv\Scripts\pyinstaller.exe"

if (-not (Test-Path $Python)) {
    throw "Virtual environment Python not found at $Python"
}
if (-not (Test-Path $PyInstaller)) {
    throw "PyInstaller not found at $PyInstaller. Install it inside .venv first."
}

Write-Host "=== 1. Generating / verifying app.ico ==="
& $Python (Join-Path $ProjectRoot "scripts\generate_icon.py")
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "=== 2. Running offline privacy audit ==="
& $Python (Join-Path $ProjectRoot "scripts\verify_privacy.py")
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

function Invoke-PyInstallerBuild {
    param([bool]$IsDebug)
    $label = if ($IsDebug) { "Debug (console)" } else { "Release (windowed)" }
    $distName = if ($IsDebug) { "SilentSpeak_Debug" } else { "SilentSpeak" }
    $workSub = Join-Path $ProjectRoot ("build\" + $distName)
    $distDir = Join-Path $ProjectRoot "dist"
    $outFolder = Join-Path $distDir $distName
    $exePath = Join-Path $outFolder ($distName + ".exe")

    Write-Host "=== Building $label -> $outFolder ==="
    if (Test-Path $outFolder) {
        Remove-Item -Recurse -Force $outFolder
    }

    $env:SILENTSPEAK_DEBUG = if ($IsDebug) { "1" } else { "0" }
    try {
        & $PyInstaller --noconfirm --clean --workpath $workSub --distpath $distDir (Join-Path $ProjectRoot "SilentSpeak.spec")
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }
    finally {
        Remove-Item Env:SILENTSPEAK_DEBUG -ErrorAction SilentlyContinue
    }

    if (-not (Test-Path $exePath)) {
        throw "Expected executable missing: $exePath"
    }

    # Verify forbidden files (torch, legacy onnx, .pt, raw training data) are absent
    $forbidden = Get-ChildItem -Recurse -File $outFolder | Where-Object {
        $_.Name -match '\.(pt|onnx\.data)$' -or
        $_.Name -in @("silentspeak.onnx", "bilstm.onnx", "cnn_bigru.onnx", "tcn_1d.onnx") -or
        $_.FullName -match '\\(torch|torchvision|sklearn|scipy|data\\raw|data\\processed)\\'
    }
    if ($forbidden) {
        $list = ($forbidden | Select-Object -ExpandProperty FullName) -join "`n"
        throw "Forbidden training/legacy files found in bundle:`n$list"
    }

    if (-not $SkipSelftest) {
        Write-Host "=== Verifying frozen $distName.exe --selftest ==="
        $tmpAppData = Join-Path $env:TEMP ("silentspeak_selftest_" + [guid]::NewGuid().ToString("N"))
        New-Item -ItemType Directory -Force -Path $tmpAppData | Out-Null
        $beforeFiles = (Get-ChildItem -Recurse -File $outFolder).Count
        $env:SILENTSPEAK_USER_DATA_DIR = $tmpAppData
        try {
            if ($IsDebug) {
                & $exePath --selftest
                $exitCode = $LASTEXITCODE
            }
            else {
                $proc = Start-Process -FilePath $exePath -ArgumentList "--selftest" -Wait -PassThru
                $exitCode = $proc.ExitCode
            }
            if ($exitCode -ne 0) { exit $exitCode }
            $logPath = Join-Path $tmpAppData "logs\app.log"
            $logExists = Test-Path $logPath
            $passInLog = $logExists -and ((Get-Content $logPath -Raw) -match "\[PASS\] SilentSpeak")
            Write-Host "AppData selftest log created: $logExists | [PASS] logged: $passInLog"
            if (-not $passInLog) {
                throw "Expected [PASS] entry in $logPath after frozen --selftest."
            }
        }
        finally {
            Remove-Item Env:SILENTSPEAK_USER_DATA_DIR -ErrorAction SilentlyContinue
            Remove-Item -Recurse -Force $tmpAppData -ErrorAction SilentlyContinue
        }
        $afterFiles = (Get-ChildItem -Recurse -File $outFolder).Count
        if ($afterFiles -ne $beforeFiles) {
            throw "Frozen folder was modified during --selftest ($beforeFiles -> $afterFiles files)."
        }
    }

    $allFiles = Get-ChildItem -Recurse -File $outFolder
    $totalBytes = ($allFiles | Measure-Object -Property Length -Sum).Sum
    Write-Host ("{0} bundle size: {1:N2} MB ({2} files)" -f $distName, ($totalBytes / 1MB), $allFiles.Count)
    Write-Host "--- Top 15 Largest Files in $distName ---"
    $allFiles | Sort-Object Length -Descending | Select-Object -First 15 | ForEach-Object {
        $rel = $_.FullName.Substring($outFolder.Length + 1)
        Write-Host ("  {0,8:N2} MB  {1}" -f ($_.Length / 1MB), $rel)
    }
}

if (-not $DebugOnly) {
    Invoke-PyInstallerBuild -IsDebug:$false
}
if ($IncludeDebug -or $DebugOnly) {
    Invoke-PyInstallerBuild -IsDebug:$true
}

Write-Host "[PASS] Windows PyInstaller build completed cleanly."
