[Setup]
AppName=AI Image Processor
AppId=superFRANK666.AIImageProcessor
AppVersion={#Version}
DefaultDirName={localappdata}\Programs\AIImageProcessor
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
OutputDir=..\..\dist
OutputBaseFilename=AI-Image-Processor-{#Version}-Windows-x64
Compression=lzma2/fast
SolidCompression=yes
#ifdef Signed
SignTool=aip
SignedUninstaller=yes
#endif
WizardStyle=modern
DisableProgramGroupPage=yes
UninstallDisplayIcon={app}\runtime\pythonw.exe

[Files]
Source: "..\..\build\desktop\payload\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\AI Image Processor"; Filename: "{app}\runtime\pythonw.exe"; Parameters: "-I -B ""{app}\launch.py"""; WorkingDir: "{app}"

[Run]
Filename: "{app}\runtime\pythonw.exe"; Parameters: "-I -B ""{app}\launch.py"""; WorkingDir: "{app}"; Description: "Launch AI Image Processor"; Flags: postinstall nowait skipifsilent
