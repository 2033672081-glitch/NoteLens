$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$Csc = "C:\Windows\Microsoft.NET\Framework64\v4.0.30319\csc.exe"
$Src = Join-Path $PSScriptRoot "NoteLensLauncher.cs"
$Ico = Join-Path $Root "app\static\notelens.ico"
$Out = Join-Path $Root "NoteLens.exe"

if (-not (Test-Path $Csc)) { throw "csc.exe not found at $Csc" }
if (-not (Test-Path $Ico)) { throw "Icon not found at $Ico" }

& $Csc /nologo /target:winexe /optimize+ /platform:x64 /win32icon:"$Ico" /reference:System.Windows.Forms.dll /out:"$Out" "$Src"
if ($LASTEXITCODE -ne 0) { throw "csc.exe failed with exit code $LASTEXITCODE" }

Write-Host "Built $Out with embedded icon $Ico ($( (Get-Item $Out).Length ) bytes)"

# Notify Windows Shell to refresh Explorer icon cache immediately
Add-Type @"
using System;
using System.Runtime.InteropServices;
public static class ShellRefresh {
    [DllImport("shell32.dll")]
    public static extern void SHChangeNotify(int wEventId, int uFlags, IntPtr dwItem1, IntPtr dwItem2);
}
"@
[ShellRefresh]::SHChangeNotify(0x08000000, 0x0000, [IntPtr]::Zero, [IntPtr]::Zero)
