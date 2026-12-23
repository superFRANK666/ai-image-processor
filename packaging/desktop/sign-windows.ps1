# Only for an ephemeral Windows runner. Sign Inno's uninstaller and setup at build time.
$ErrorActionPreference = 'Stop'
if (!$env:WINDOWS_PFX_BASE64 -or !$env:WINDOWS_PFX_PASSWORD) {
    throw 'Windows signing requires WINDOWS_PFX_BASE64 and WINDOWS_PFX_PASSWORD.'
}
$signTool = Get-ChildItem "${env:ProgramFiles(x86)}\Windows Kits\10\bin\*\x64\signtool.exe" |
    Sort-Object FullName -Descending | Select-Object -First 1
if (!$signTool) { throw 'Windows SDK SignTool is missing' }
$pfx = Join-Path $env:RUNNER_TEMP ([guid]::NewGuid().ToString() + '.pfx')
try {
    [IO.File]::WriteAllBytes($pfx, [Convert]::FromBase64String($env:WINDOWS_PFX_BASE64))
    $password = ConvertTo-SecureString -AsPlainText -Force -String $env:WINDOWS_PFX_PASSWORD
    $env:WINDOWS_PFX_BASE64 = $null
    $env:WINDOWS_PFX_PASSWORD = $null
    $cert = Import-PfxCertificate -FilePath $pfx -CertStoreLocation Cert:\CurrentUser\My -Password $password
    if (@($cert).Count -ne 1 -or !$cert.HasPrivateKey) { throw 'Expected one signing identity' }
    $hash = $cert.Thumbprint
    $cmd = '/Saip=$q{0}$q sign /sha1 {1} /fd SHA256 /tr http://timestamp.digicert.com /td SHA256 $f' -f $signTool.FullName, $hash
    & "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe" /Qp /DSigned "/DVersion=$env:VERSION" $cmd packaging\desktop\setup.iss
    if ($LASTEXITCODE) { throw 'Signed installer compilation failed' }
    $setup = (Get-ChildItem dist\*.exe).FullName
    & $signTool.FullName verify /pa /all /tw /v $setup
    if ($LASTEXITCODE) { throw 'Authenticode verification failed' }
    $signature = Get-AuthenticodeSignature -FilePath $setup
    if ($signature.Status -ne 'Valid' -or $signature.SignerCertificate.Thumbprint -ne $hash -or !$signature.TimeStamperCertificate) {
        throw 'Invalid publisher or missing timestamp'
    }
} finally {
    Remove-Item -LiteralPath $pfx -Force -ErrorAction SilentlyContinue
    if ($hash) { Remove-Item "Cert:\CurrentUser\My\$hash" -DeleteKey -Force }
}
