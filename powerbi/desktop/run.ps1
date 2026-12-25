# Installs Power BI Desktop from Microsoft, opens the project without any account and starts verify.py.
# Made for a disposable Windows machine such as a GitHub-hosted runner.
param([string]$Out = "$env:RUNNER_TEMP\powerbi", [int]$DebugPort = 9333)
$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
New-Item -ItemType Directory -Force $Out | Out-Null

function Save-Screen($name) {
    Add-Type -AssemblyName System.Windows.Forms, System.Drawing
    $b = [System.Windows.Forms.Screen]::PrimaryScreen.Bounds
    $image = New-Object System.Drawing.Bitmap $b.Width, $b.Height
    $g = [System.Drawing.Graphics]::FromImage($image)
    $g.CopyFromScreen($b.Location, [System.Drawing.Point]::Empty, $b.Size)
    $image.Save("$Out\$name.png")
    $g.Dispose(); $image.Dispose()
}

# Desktop needs at least 1440x900.
try { Set-DisplayResolution -Width 1920 -Height 1080 -Force } catch { Write-Output "resolution unchanged: $_" }

$setup = "$env:RUNNER_TEMP\PBIDesktopSetup_x64.exe"
curl.exe -sSL --fail --retry 3 -o $setup https://download.microsoft.com/download/8/8/0/880BCA75-79DD-466A-927D-1ABF1F5454B0/PBIDesktopSetup_x64.exe
$signature = Get-AuthenticodeSignature $setup
if ($signature.Status -ne "Valid" -or $signature.SignerCertificate.Subject -notmatch "O=Microsoft Corporation") {
    throw "The installer is not signed by Microsoft: $($signature.Status)"
}
$p = Start-Process $setup -Wait -PassThru -ArgumentList "-quiet", "-norestart", "ACCEPT_EULA=1", "DISABLE_UPDATE_NOTIFICATION=1", "LANGUAGE=en-US"
if ($p.ExitCode -notin 0, 3010) { throw "installation failed: $($p.ExitCode)" }
$exe = "$env:ProgramFiles\Microsoft Power BI Desktop\bin\PBIDesktop.exe"
$version = (Get-Item $exe).VersionInfo.ProductVersion
Write-Output "Power BI Desktop $version"
Set-Content "$Out\desktop_version.txt" $version
Remove-Item $setup

$project = (Resolve-Path "$PSScriptRoot\..\FraudModelValidation.pbip").Path
# Local debugging port of the report canvas. A policy, because the environment variable is ignored in an administrator session.
$policy = "HKLM:\SOFTWARE\Policies\Microsoft\Edge\WebView2\AdditionalBrowserArguments"
New-Item -Force $policy | Out-Null
Set-ItemProperty $policy -Name "PBIDesktop.exe" -Value "--remote-debugging-port=$DebugPort"
$env:WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS = "--remote-debugging-port=$DebugPort"
$desktop = Start-Process $exe -ArgumentList "`"$project`"" -PassThru

$port = $null
foreach ($i in 1..100) {
    Start-Sleep 3
    if ($desktop.HasExited) { Save-Screen "screen_exit"; throw "Desktop closed with code $($desktop.ExitCode)" }
    $file = Get-ChildItem "$env:LOCALAPPDATA\Microsoft\Power BI Desktop\AnalysisServicesWorkspaces\*\Data\msmdsrv.port.txt" -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($file) { $port = [IO.File]::ReadAllText($file.FullName, [Text.Encoding]::Unicode).Trim(); if ($port) { break } }
}
Save-Screen "screen_opened"
if (-not $port) { throw "Desktop never started its engine" }
Write-Output "engine port $port"
Start-Sleep 45
Save-Screen "screen_ready"
Get-CimInstance Win32_Process -Filter "Name='msedgewebview2.exe'" | Where-Object CommandLine -notmatch "--type=" | Select-Object -ExpandProperty CommandLine

python "$PSScriptRoot\verify.py" $port $DebugPort "$env:ProgramFiles\Microsoft Power BI Desktop" $Out
$code = $LASTEXITCODE
Save-Screen "screen_end"
Stop-Process -Id $desktop.Id -Force -ErrorAction SilentlyContinue
exit $code
