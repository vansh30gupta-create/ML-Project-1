# SilentSpeak

SilentSpeak is a Windows app that turns some Indian Sign Language (ISL) signs into captions and speech. It works offline after it is installed.

## Choose how to use SilentSpeak

### Option 1: Install the downloaded app

This is the easiest option. **You do not need Python.**

1. Download `SilentSpeak-1.2.0-Setup.exe` from the project's Releases page.
2. Double-click the setup file and follow the steps.
   - Downloading the file alone does not install the app.
   - If Windows shows a SmartScreen warning, choose **More info**, then **Run anyway** if you trust this release.
3. Open SilentSpeak from the Start Menu.
4. Allow camera access if Windows asks. If the camera does not work, allow desktop apps to use the camera in Windows Privacy settings.
5. Click **Start Camera** to begin.

For normal installation, use the **Setup.exe** file. The separate `SilentSpeak.exe` is part of the application bundle and should not be copied by itself.

### Option 2: Run the project from source code

Use this option if you want to work on the code. You need Windows 10/11 and Python 3.14.

Open PowerShell in the project folder and run:

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python main.py
```

To check the models without opening the camera or app window:

```powershell
python main.py --selftest
```

To run the tests and privacy check:

```powershell
pytest -q
python scripts\verify_privacy.py
```

Installing Python packages may need an internet connection. Once installed, the app and its bundled models run locally.

## Important things to know

- **Camera:** Use a webcam and allow camera access in Windows.
- **Hindi speech:** Settings includes **Hindi Female (Offline)** and **Hindi Male (Offline)**. They are included with the app and do not need a Windows Hindi voice or an internet download. With Auto voice selected, Hindi uses the female voice.
- **Supported signs:** The built-in model recognizes a limited set of signs, plus A–Z fingerspelling and several common gestures. It does not understand every sign.
- **Privacy:** Camera frames are processed in memory. SilentSpeak does not send them over the internet or save them as video.
- **Saved information:** Settings, custom signs, and optional logs are stored in `%APPDATA%\SilentSpeak`. Back up anything you want to keep before removing this folder.
- **Retraining:** The installed app can collect samples, but model retraining is available only when running from the source project.

## Building a Windows release

Developers can build and verify the installer with:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\make_release.ps1
```

See [docs/RELEASE.md](docs/RELEASE.md) for version updates and release steps. The release checklist is in [docs/RELEASE_CHECKLIST.md](docs/RELEASE_CHECKLIST.md).

## License

SilentSpeak is licensed under the GNU GPL v3. See [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.txt](THIRD_PARTY_NOTICES.txt) for license details for bundled components.
