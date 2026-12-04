# SilentSpeak Release Guide

This guide documents the exact repeatable routine to build and verify a standalone Windows release of SilentSpeak.

## 1. Prerequisites (Build Machine Only)
1. Windows 10/11 (64-bit) with Python 3.14 virtual environment at `.venv\`.
2. Project dependencies plus PyInstaller installed inside `.venv\`:
   ```powershell
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt pyinstaller
   ```
3. **Inno Setup 6** (`ISCC.exe`) installed locally (for example via `winget install JRSoftware.InnoSetup`).
4. Official Microsoft **Visual C++ 2015–2022 Redistributable (x64)** offline installer placed at:
   `packaging\redist\vc_redist.x64.exe`
   (Authenticode-signed by Microsoft Corporation; verified before packaging so end users never download anything during install.)

## 2. Pre-Release Version Update
When bumping the version (Semantic Versioning `MAJOR.MINOR.PATCH`):
1. Update `silentspeak/__version__.py` (`__version__ = "X.Y.Z"`).
2. Update `app.version` in `config.yaml` and all version fields in `packaging/version_info.txt`.
3. Update the fallback version in `packaging/SilentSpeak.iss`, `packaging/INSTALLER_NOTICE.txt`, and the current installer/self-test examples in `README.md`.
4. Update `CHANGELOG.md` with the new version section and release date.
5. If updating ONNX models, update `artifacts/model_info.json` and verify `silentspeak_v2.meta.json` `trained_at` timestamp.

## 3. Automated Release Build
Run from the repository root:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\make_release.ps1
```

`make_release.ps1` stops on the first failure and executes in order:
1. `scripts/verify_privacy.py` (0 network imports, 0 video/image writes, logging off by default)
2. `flake8 silentspeak main.py scripts tests`
3. `pytest -q` (full unit & integration suite)
4. `scripts/build_windows.ps1` (regenerates `app.ico` from `presentation/SilentSpeak Sign Language Logo.png`, builds `dist\SilentSpeak\`, ensures zero `torch`/`.pt`/legacy `.onnx` files leaked, runs `SilentSpeak.exe --selftest`)
5. `scripts/build_installer.ps1` (verifies `vc_redist.x64.exe` signature, compiles `dist\installer\SilentSpeak-<version>-Setup.exe`)
6. Writes SHA-256 checksums to `dist\installer\SHA256SUMS.txt`

## 4. Release Outputs
- Standalone portable bundle: `dist\SilentSpeak\SilentSpeak.exe`
- Windows installer: `dist\installer\SilentSpeak-<version>-Setup.exe`
- Checksums: `dist\installer\SHA256SUMS.txt`

*(Optional console debug build for troubleshooting: `powershell -ExecutionPolicy Bypass -File .\scripts\build_windows.ps1 -DebugOnly` -> `dist\SilentSpeak_Debug\SilentSpeak_Debug.exe`.)*
