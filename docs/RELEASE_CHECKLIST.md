# SilentSpeak Release Verification Checklist

Complete these manual checks before sharing a release installer (`dist\installer\SilentSpeak-<version>-Setup.exe`).

## A. Automated Gate (Dev Machine)
- [ ] Run `powershell -ExecutionPolicy Bypass -File .\scripts\make_release.ps1` from the repository root. The script runs the source privacy audit, lint, tests, clean PyInstaller build and frozen self-test, then compiles the installer.
- [ ] Confirm the installer compiles at `dist\installer\SilentSpeak-<version>-Setup.exe`.
- [ ] `dist\installer\SHA256SUMS.txt` matches `Get-FileHash .\dist\installer\SilentSpeak-<version>-Setup.exe -Algorithm SHA256`.
- [ ] Verify no `torch`, `.pt` checkpoints, legacy `silentspeak.onnx`, or `data\raw` files exist in `dist\SilentSpeak\`.
- [ ] Review the built bundle for network-related modules. Confirm any bundled network module is also required by the source/dependencies; investigate unexpected modules before release.
- [ ] Confirm the frozen self-test synthesizes audio arrays for both bundled Hindi voices without a network connection.
- [ ] Record the installer file size and the installed app's cold-start time (from launch to a usable main window; use three runs and record each result).

Downloading the setup file does **not** install the app or add it to Windows **Settings -> Apps -> Installed apps**. Run the setup file and complete installation before checking that list.

### Latest local run (SilentSpeak v1.2.0)
- [x] `scripts\make_release.ps1` completed successfully: privacy audit, Flake8, 46 pytest tests, PyInstaller build and frozen `--selftest`, Inno Setup compile, and checksum generation.
- [x] Frozen `--selftest` synthesized valid audio for both bundled Hindi voices; the three ONNX graph hashes match the pinned model manifest.
- [x] Executable metadata reports FileVersion `1.2.0.0` and ProductVersion `1.2.0`.
- [x] Installer checksum matches `SHA256SUMS.txt`: `2b4746ed374788b5a0b1340ed7217f7625fd41f6a2f098951664f1ff58be2fff`.
- [x] Installer size: 285,890,851 bytes (272.65 MiB). Built app folder: 586.26 MiB.
- [x] Archive scan found `socket` (Python standard library), `certifi`, and `charset_normalizer`; no `huggingface_hub`, `requests`, `urllib3`, `httpx`, `httpcore`, or `aiohttp` modules were bundled. The source privacy audit passed with zero network imports.
- [ ] v1.2.0 startup timing and graceful close are not yet confirmed; the earlier v1.1.0 bundle averaged 1.11 s to the main-window title. Measure the installed v1.2.0 app on a clean test machine.
- [ ] Clean-PC install, camera, voice, persistence, upgrade/reinstall, and source-versus-bundle checks below still require manual testing.

## B. Clean-PC Test (No Python / No VS Code / Fresh Profile)
1. Copy `SilentSpeak-<version>-Setup.exe` and `SHA256SUMS.txt` via USB or local share to a clean Windows 10/11 PC (without Python installed).
2. Double-click `SilentSpeak-<version>-Setup.exe`.
   - If Windows SmartScreen appears (expected for an unsigned installer): click **More info** -> **Run anyway**.
3. If VC++ 2015–2022 Runtime (x64) is missing:
   - [ ] Confirm installer runs bundled `vc_redist.x64.exe` offline without internet access.
   - [ ] Test declining UAC (if prompted): confirm Setup shows a clear error message and exits cleanly without leaving a broken install.
4. Complete installation (per-user or all-users):
   - [ ] Confirm SilentSpeak appears in Windows **Settings -> Apps -> Installed apps**.
   - [ ] Launch it from the Start Menu / Desktop shortcut and confirm the first-launch onboarding completes.
   - [ ] Check Windows camera privacy settings/permission behavior, then click **Start Camera** and confirm the camera works.
   - [ ] Click **Start Camera** and **Stop Camera** ten times; confirm the app remains responsive and the camera can be restarted each time.
   - [ ] Close the app while the camera is running; confirm it exits cleanly and leaves no SilentSpeak process running.
   - [ ] In Settings, test **Hindi Female (Offline)** and **Hindi Male (Offline)**; confirm both speak without internet or a Windows Hindi voice installed.
   - [ ] Select **Auto (Match Active Language)**, set the language to Hindi, and confirm the bundled female voice is used.
   - [ ] App opens cleanly with custom window/taskbar icon; Settings -> About displays `App <version> · Model v2`.
   - [ ] Verify single-instance lock: launching a second copy shows "SilentSpeak Already Running".
   - [ ] Click **Start Camera** -> perform a sign (e.g., `Hello`, `Thank you`) -> verify live caption and audible offline TTS speech.
   - [ ] Change settings, restart the app, and confirm the settings persist.
   - [ ] Confirm first Admin unlock requires changing the default PIN; verify the new PIN, save a Collector sample, and confirm it is retained as expected.
   - [ ] Open Sign Directory and verify entries and any associated images/video/media load and play as expected.
   - [ ] Confirm writable files exist ONLY under `%APPDATA%\SilentSpeak\` (not inside the install folder).
   - [ ] Confirm **Retrain** is disabled with the developer-source-only tooltip/label.

## C. Upgrade Test (Over Previous Installed Version)
1. Install an older version first. Before upgrading, modify settings (e.g., Light theme, TTS speed), set a non-default Admin PIN, and record a custom sign or vocabulary item.
2. Launch an instance of SilentSpeak (or leave it closed) and run the newer `SilentSpeak-<version>-Setup.exe`:
   - [ ] With SilentSpeak running, verify `AppMutex` + `CloseApplications` handles closing cleanly before replacing files.
   - [ ] Launch after upgrade: confirm user theme/settings (`settings_version`), SQLite DB, changed Admin PIN, and custom signs/vocabulary in `%APPDATA%\SilentSpeak\` are preserved.
   - [ ] Confirm no duplicate entries appear in Windows **Installed apps**.

## D. Uninstall Test
1. Close SilentSpeak (or leave running to confirm `AppMutex` / `CloseApplications` prompt).
2. Uninstall from Windows **Installed apps** or Start Menu shortcut.
3. On the prompt *"Do you also want to delete your saved SilentSpeak settings..."*:
   - [ ] Press **Enter** without changing focus -> verify default is **No** (`%APPDATA%\SilentSpeak` is preserved).
   - [ ] Verify the application install folder and Start Menu / Desktop shortcuts are cleanly removed.
4. Re-test uninstall clicking **Yes** explicitly -> verify `%APPDATA%\SilentSpeak` is cleanly removed.
5. Reinstall the same version:
   - [ ] Confirm installation succeeds and the app launches.
   - [ ] If settings were kept during uninstall, confirm they are still available after reinstall.

## E. Source-versus-Bundle Prediction Check
- [ ] Run the same recorded sign samples through the source app and the packaged app using the same model and settings.
- [ ] Confirm each sample produces the same label and confidence (record values; use an agreed numeric tolerance if confidence is not exactly identical).

## F. Windows Sandbox Test (100% Offline Verification)
Save a temporary `silentspeak_sandbox.wsb` file (replace `PATH_TO_INSTALLER_DIR` with your `dist\installer` folder path):

```xml
<Configuration>
  <VGpu>Default</VGpu>
  <Networking>Disable</Networking>
  <MappedFolders>
    <MappedFolder>
      <HostFolder>PATH_TO_INSTALLER_DIR</HostFolder>
      <SandboxFolder>C:\Users\WDAGUtilityAccount\Desktop\Installer</SandboxFolder>
      <ReadOnly>true</ReadOnly>
    </MappedFolder>
  </MappedFolders>
</Configuration>
```

1. Open `silentspeak_sandbox.wsb` in Windows Sandbox (**Networking disabled**).
2. Run `SilentSpeak-<version>-Setup.exe` completely offline inside Sandbox:
   - [ ] Verify `vc_redist.x64.exe` installs offline if needed (zero network required).
   - [ ] Open PowerShell in install folder and run `.\SilentSpeak.exe --selftest` (check `%APPDATA%\SilentSpeak\logs\app.log` for `[PASS] SilentSpeak`).
   - [ ] Launch `SilentSpeak.exe` UI and confirm all tabs (Live, Sign Directory with animated previews, Settings, Admin lock) render cleanly without missing DLL errors.
