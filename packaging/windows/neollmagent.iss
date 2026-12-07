; Inno Setup script for NeoLLMAgent (`neo`).
; Compiled headlessly by package.yml:
;   iscc /DMyAppVersion="1.2.3" /DMyAppArch="amd64" packaging/windows/neollmagent.iss
;
; Unattended install: setup.exe -q (or /q, /quiet), same as /VERYSILENT
; /SUPPRESSMSGBOXES /NORESTART. Other switches (e.g. /DIR=, /TASKS=) pass
; through.
;
; Unsigned -- SmartScreen will warn on first run. See the README.

#ifndef MyAppVersion
  #define MyAppVersion "0.0.0"
#endif
#ifndef MyAppArch
  #define MyAppArch "amd64"
#endif

#define MyAppName "NeoLLMAgent"
#define MyAppExeName "neo.exe"
#define MyAppPublisher "kgfly"
#define MyAppURL "https://github.com/kgfly/neollmagent"

[Setup]
AppId={{B2E4D7A1-5C6F-4A38-9D0E-71F3C0B5A294}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppPublisher={#MyAppPublisher}
AppPublisherURL={#MyAppURL}
AppSupportURL={#MyAppURL}/issues
DefaultDirName={autopf}\{#MyAppName}
DisableProgramGroupPage=yes
LicenseFile=..\..\LICENSE
OutputDir=Output
; The "-setup" suffix marks this as the installer, distinct from the plain
; neo.exe shipped inside the .zip archive.
OutputBaseFilename=neollmagent_{#MyAppVersion}_windows_{#MyAppArch}-setup
Compression=lzma2
SolidCompression=yes
WizardStyle=modern
ChangesEnvironment=yes
; Per-user install by default so no UAC prompt is needed.
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
#if MyAppArch == "arm64"
ArchitecturesAllowed=arm64
ArchitecturesInstallIn64BitMode=arm64
#else
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
#endif

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
; `neo` is a command-line tool, so putting it on PATH is the installer's job.
Name: "addtopath"; Description: "Add {#MyAppName} to the &PATH"; GroupDescription: "System integration:"

[Files]
Source: "..\..\stage\{#MyAppExeName}"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\..\LICENSE"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\..\README.md"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\..\docs\*"; DestDir: "{app}\docs"; Flags: ignoreversion recursesubdirs

[Registry]
; Always modify the per-user PATH, even for an admin install, to avoid
; HKLM\Environment errors on machines with restrictive policies.
Root: HKCU; Subkey: "Environment"; ValueType: expandsz; ValueName: "Path"; ValueData: "{olddata};{app}"; Check: NeedsAddPath(ExpandConstant('{app}')); Tasks: addtopath

[Run]
Filename: "{app}\{#MyAppExeName}"; Parameters: "--version"; Description: "Show the installed version"; Flags: nowait postinstall skipifsilent unchecked

[Code]
procedure ExitProcess(ExitCode: Integer);
  external 'ExitProcess@kernel32.dll stdcall';

function IsQuietSwitch(const S: string): Boolean;
begin
  Result := (CompareText(S, '/q') = 0) or (CompareText(S, '-q') = 0) or
    (CompareText(S, '/quiet') = 0) or (CompareText(S, '-quiet') = 0) or
    (CompareText(S, '--quiet') = 0);
end;

// Inno Setup can't switch to silent mode after start, so -q / /q relaunches
// this installer with /VERYSILENT and forwards the remaining arguments.
function InitializeSetup: Boolean;
var
  I, ResultCode: Integer;
  Quiet: Boolean;
  Params, CmdLine: string;
begin
  Result := True;
  if WizardSilent then
    exit;
  Quiet := False;
  Params := '';
  for I := 1 to ParamCount do
    if IsQuietSwitch(ParamStr(I)) then
      Quiet := True
    else
      Params := Params + ' ' + AddQuotes(ParamStr(I));
  if not Quiet then
    exit;
  CmdLine := '/c ""' + ExpandConstant('{srcexe}') + '"' +
    ' /VERYSILENT /SUPPRESSMSGBOXES /NORESTART' + Params + '"';
  if not Exec(ExpandConstant('{cmd}'), CmdLine, '',
      SW_HIDE, ewWaitUntilTerminated, ResultCode) then
    ResultCode := 1;
  ExitProcess(ResultCode);
end;

// Only append to PATH if this exact directory is not already present,
// so repeat installs do not grow the variable without bound.
function NeedsAddPath(Param: string): Boolean;
var
  OrigPath: string;
begin
  if not RegQueryStringValue(HKEY_CURRENT_USER, 'Environment', 'Path', OrigPath) then
  begin
    Result := True;
    exit;
  end;
  Result := Pos(';' + Uppercase(Param) + ';', ';' + Uppercase(OrigPath) + ';') = 0;
end;
