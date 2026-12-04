; Inno Setup 6 script for SilentSpeak v1.2.0 (100% Offline Windows Installer)

#ifndef MyAppVersion
  #define MyAppVersion "1.2.0"
#endif

#define MyAppName "SilentSpeak"
#define MyAppPublisher "SilentSpeak Project"
#define MyAppExeName "SilentSpeak.exe"
#define MyAppId "{{8B6E4A5C-3F9B-4E2A-9B7C-1A6D5E8F9012}"

[Setup]
AppId={#MyAppId}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppVerName={#MyAppName} {#MyAppVersion}
AppPublisher={#MyAppPublisher}
DefaultDirName={autopf}\{#MyAppName}
DefaultGroupName={#MyAppName}
AllowNoIcons=yes
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0.17763
AppMutex=Local\SilentSpeakSingleInstanceMutex
CloseApplications=yes
CloseApplicationsFilter=SilentSpeak.exe
RestartApplications=no
LicenseFile=..\LICENSE
InfoBeforeFile=..\packaging\INSTALLER_NOTICE.txt
InfoAfterFile=..\THIRD_PARTY_NOTICES.txt
OutputDir=..\dist\installer
OutputBaseFilename=SilentSpeak-{#MyAppVersion}-Setup
SetupIconFile=..\silentspeak\assets\app.ico
UninstallDisplayIcon={app}\{#MyAppExeName}
UninstallDisplayName={#MyAppName}
Compression=lzma2/normal
SolidCompression=yes
WizardStyle=modern
VersionInfoVersion={#MyAppVersion}.0
VersionInfoProductName={#MyAppName}
VersionInfoProductVersion={#MyAppVersion}
VersionInfoDescription=SilentSpeak Offline Indian Sign Language Translator Setup

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"

[Files]
; PyInstaller one-folder application bundle
Source: "..\dist\SilentSpeak\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs
; License & third-party notices installed alongside the executable
Source: "..\LICENSE"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\THIRD_PARTY_NOTICES.txt"; DestDir: "{app}"; Flags: ignoreversion
; Offline Microsoft VC++ 2015-2022 x64 redistributable (extracted/executed only if needed in PrepareToInstall)
Source: "..\packaging\redist\vc_redist.x64.exe"; Flags: dontcopy

[Icons]
Name: "{group}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; IconFilename: "{app}\_internal\silentspeak\assets\app.ico"
Name: "{group}\{cm:UninstallProgram,{#MyAppName}}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; IconFilename: "{app}\_internal\silentspeak\assets\app.ico"; Tasks: desktopicon

[Run]
Filename: "{app}\{#MyAppExeName}"; Description: "{cm:LaunchProgram,{#StringChange(MyAppName, '&', '&&')}}"; Flags: nowait postinstall skipifsilent

[Code]
function IsVCRedistNeeded(): Boolean;
var
  Installed: Cardinal;
  Bld: Cardinal;
begin
  Result := True;
  if RegQueryDWordValue(HKLM64, 'SOFTWARE\Microsoft\VisualStudio\14.0\VC\Runtimes\x64', 'Installed', Installed) then
  begin
    if Installed = 1 then
    begin
      if RegQueryDWordValue(HKLM64, 'SOFTWARE\Microsoft\VisualStudio\14.0\VC\Runtimes\x64', 'Bld', Bld) then
      begin
        { VS 2022 17.6+ (build >= 32532) satisfies Python 3.14 / PyQt6 / ONNX Runtime }
        if Bld >= 32532 then
          Result := False;
      end;
    end;
  end;
end;

function PrepareToInstall(var NeedsRestart: Boolean): String;
var
  RedistExe: string;
  ResultCode: Integer;
  ExecOk: Boolean;
begin
  Result := '';
  if not IsVCRedistNeeded() then
    Exit;

  ExtractTemporaryFile('vc_redist.x64.exe');
  RedistExe := ExpandConstant('{tmp}\vc_redist.x64.exe');
  ExecOk := ShellExec(
    '',
    RedistExe,
    '/install /passive /norestart',
    '',
    SW_SHOW,
    ewWaitUntilTerminated,
    ResultCode
  );

  if not ExecOk then
  begin
    Result :=
      'Could not start the Microsoft Visual C++ 2015-2022 Runtime (x64) installer ' +
      '(administrator permission may have been declined). ' +
      'SilentSpeak requires this runtime and cannot run without it. Setup will now exit.';
    Exit;
  end;

  if ResultCode = 3010 then
  begin
    NeedsRestart := True;
    Exit;
  end;

  if ResultCode <> 0 then
  begin
    Result :=
      'Microsoft Visual C++ 2015-2022 Runtime (x64) installation failed or was cancelled ' +
      '(exit code ' + IntToStr(ResultCode) + '). ' +
      'SilentSpeak cannot run without this runtime. Setup will now exit.';
  end;
end;

procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
var
  UserDataDir: string;
begin
  if CurUninstallStep = usUninstall then
  begin
    UserDataDir := ExpandConstant('{userappdata}\SilentSpeak');
    if (not UninstallSilent) and DirExists(UserDataDir) then
    begin
      { MB_DEFBUTTON2 makes No the default button (including on Enter) }
      if MsgBox(
        'Do you also want to delete your saved SilentSpeak settings, local database, and custom recorded signs in:' + #13#10 + UserDataDir + '?',
        mbConfirmation,
        MB_YESNO or MB_DEFBUTTON2
      ) = IDYES then
      begin
        DelTree(UserDataDir, True, True, True);
      end;
    end;
  end;
end;
