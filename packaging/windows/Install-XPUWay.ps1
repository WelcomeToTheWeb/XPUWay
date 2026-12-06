<#
.SYNOPSIS
    Installs XPUWay on Windows: inside WSL2 (Ubuntu 26.04), using Windows' own Intel Arc driver.

.DESCRIPTION
    XPUWay's engine runs in Linux. On Windows it runs in WSL2, where Windows' GPU driver reaches Linux through
    /dev/dxg and Intel's compute runtime sees the Arc cards. This script:
      1. checks Windows, the Intel Arc GPU(s) and their driver;
      2. turns on WSL2 if needed (asks; Windows may need a restart, then run this script again);
      3. installs Ubuntu 26.04 in WSL if it is missing (you choose a Linux user name and password once);
      4. offers to give WSL more of the PC's memory (models need RAM: %UserProfile%\.wslconfig, a backup is kept);
      5. runs the XPUWay installer (xpuway-VERSION-linux-x86_64.run, next to this script) inside Ubuntu, with the
         system packages it needs (sudo asks for your Linux password) and the router on;
      6. adds Start menu shortcuts: "XPUWay" (the terminal UI) and "XPUWay in the browser" (http://localhost:32123).

.PARAMETER Installer
    The .run file. Default: the newest xpuway-*-linux-x86_64.run next to this script.

.PARAMETER Distro
    The WSL distribution to use. Default: Ubuntu-26.04.

.PARAMETER Yes
    Answer yes to every question (unattended).

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File .\Install-XPUWay.ps1
#>
[Diagnostics.CodeAnalysis.SuppressMessageAttribute('PSAvoidUsingWriteHost', '', Justification = 'an interactive installer: coloured status lines for a person')]
[CmdletBinding()]
param(
    [string]$Installer = "",
    [string]$Distro = "Ubuntu-26.04",
    [switch]$Yes
)

$ErrorActionPreference = "Stop"

function Say($msg)  { Write-Host "==> $msg" -ForegroundColor Cyan }
function Ok($msg)   { Write-Host "  ok   $msg" -ForegroundColor Green }
function Note($msg) { Write-Host "  note $msg" -ForegroundColor Yellow }
function Fail($msg) { Write-Host "error: $msg" -ForegroundColor Red; exit 1 }
function Ask($q) {
    if ($Yes) { return $true }
    $a = Read-Host "$q [y/N]"
    return ($a -match '^[yY]')
}
function Test-Admin {
    $id = [Security.Principal.WindowsIdentity]::GetCurrent()
    return (New-Object Security.Principal.WindowsPrincipal($id)).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
}
# wsl.exe writes UTF-16; read its output as text that PowerShell can match
function Invoke-WslText([string[]]$WslArgs) {
    $old = [Console]::OutputEncoding
    try {
        [Console]::OutputEncoding = [System.Text.Encoding]::Unicode
        $out = & wsl.exe @WslArgs 2>&1 | Out-String
    } finally {
        [Console]::OutputEncoding = $old
    }
    return ($out -replace "`0", "")
}
# a Linux command's output through wsl.exe is UTF-8 (only wsl.exe's own messages are UTF-16)
function Invoke-Linux([string]$Distro, [string[]]$Cmd) {
    $old = [Console]::OutputEncoding
    try {
        [Console]::OutputEncoding = [System.Text.Encoding]::UTF8
        $out = & wsl.exe -d $Distro -- @Cmd 2>&1 | Out-String
    } finally {
        [Console]::OutputEncoding = $old
    }
    return $out.Trim()
}

Write-Host "XPUWay for Windows (in WSL2)"

# ---------------------------------------------------------------------------------------------------------------------
# 1. Windows and the GPU
# ---------------------------------------------------------------------------------------------------------------------
Say "Checking Windows and the GPU"
$os = Get-CimInstance Win32_OperatingSystem
$build = [int]$os.BuildNumber
if ($build -lt 19045) { Fail "Windows 10 22H2 (build 19045) or Windows 11 is needed; this is build $build" }
Ok "$($os.Caption) (build $build)"
if ($env:PROCESSOR_ARCHITECTURE -ne "AMD64") { Fail "an x86-64 PC is needed (this is $($env:PROCESSOR_ARCHITECTURE))" }

$gpus = @(Get-CimInstance Win32_VideoController | Where-Object { $_.Name -match 'Intel' -and $_.Name -match 'Arc' })
if ($gpus.Count -eq 0) {
    Note "no Intel Arc GPU found by Windows. XPUWay's engine needs one (an Arc A- or B-series, or Arc Pro)."
    if (-not (Ask "Continue anyway?")) { exit 1 }
} else {
    foreach ($g in $gpus) {
        $vram = ""
        if ($g.AdapterRAM -gt 0) { $vram = ", " + [math]::Round($g.AdapterRAM / 1GB, 1) + " GiB reported" }
        Ok "$($g.Name), driver $($g.DriverVersion) ($($g.DriverDate.ToString('yyyy-MM-dd'))$vram)"
    }
    Note "use the newest Intel Arc driver (intel.com: Intel Arc & Iris Xe Graphics - Windows): WSL's GPU support comes with it"
}

$ramGB = [math]::Round($os.TotalVisibleMemorySize / 1MB)
Ok "RAM $ramGB GB"

# ---------------------------------------------------------------------------------------------------------------------
# 2. WSL2
# ---------------------------------------------------------------------------------------------------------------------
Say "WSL2"
$wslOk = $false
try {
    Invoke-WslText @("--status") | Out-Null
    if ($LASTEXITCODE -eq 0) { $wslOk = $true }
} catch { $wslOk = $false }
if (-not $wslOk) {
    Note "WSL is not installed."
    if (-not (Test-Admin)) { Fail "turning on WSL needs an administrator PowerShell: right-click PowerShell > Run as administrator, then run this script again" }
    if (-not (Ask "Turn on WSL2 now? (Windows may ask to restart; run this script again afterwards)")) { exit 1 }
    & wsl.exe --install --no-distribution
    Note "WSL is being installed. Restart Windows if asked, then run this script again."
    exit 0
}
& wsl.exe --update 2>&1 | Out-Null
& wsl.exe --set-default-version 2 2>&1 | Out-Null
Ok "WSL2 is on"

# ---------------------------------------------------------------------------------------------------------------------
# 3. Ubuntu
# ---------------------------------------------------------------------------------------------------------------------
Say "Linux distribution: $Distro"
$have = (Invoke-WslText @("--list", "--quiet")) -split "`r?`n" | ForEach-Object { $_.Trim() } | Where-Object { $_ }
if ($have -notcontains $Distro) {
    if (-not (Ask "Install $Distro in WSL? (you choose a Linux user name and password in the window that opens)")) { exit 1 }
    & wsl.exe --install -d $Distro
    if ($LASTEXITCODE -ne 0) { Fail "installing $Distro failed (wsl --list --online shows the names on offer; use -Distro NAME)" }
    Note "When Ubuntu has finished setting up (user name and password), close its window and run this script again."
    exit 0
}
$ver = Invoke-Linux $Distro @("sh", "-c", ". /etc/os-release; echo `$PRETTY_NAME")
Ok "$Distro ($ver)"
$wslv = Invoke-WslText @("--list", "--verbose")
if ($wslv -match "$([regex]::Escape($Distro))\s+\S+\s+1\b") {
    if (Ask "$Distro runs as WSL 1; XPUWay needs WSL 2. Convert it now?") { & wsl.exe --set-version $Distro 2 } else { exit 1 }
}

# ---------------------------------------------------------------------------------------------------------------------
# 4. Memory for WSL (it gets half the PC's RAM unless told otherwise)
# ---------------------------------------------------------------------------------------------------------------------
Say "Memory for WSL"
$cfgPath = Join-Path $env:USERPROFILE ".wslconfig"
$cfg = ""
if (Test-Path $cfgPath) { $cfg = Get-Content $cfgPath -Raw }
$want = [math]::Max(8, [math]::Floor($ramGB * 0.8))
if ($cfg -match '(?m)^\s*memory\s*=\s*(\S+)') {
    Ok "WSL memory is set in .wslconfig: $($Matches[1])"
} elseif (Ask "Let WSL use up to $want GB of your $ramGB GB (default: half)? Models keep their experts in RAM.") {
    if (Test-Path $cfgPath) { Copy-Item $cfgPath "$cfgPath.bak-xpuway" -Force }
    if ($cfg -match '(?m)^\[wsl2\]') {
        $cfg = $cfg -replace '(?m)^\[wsl2\]\s*$', "[wsl2]`r`nmemory=${want}GB"
    } else {
        $cfg = $cfg.TrimEnd() + "`r`n[wsl2]`r`nmemory=${want}GB`r`n"
    }
    Set-Content -Path $cfgPath -Value $cfg.TrimStart() -Encoding ASCII
    Ok "memory=${want}GB written to $cfgPath (a copy of the old one: .wslconfig.bak-xpuway)"
    & wsl.exe --shutdown
    Ok "WSL restarted with the new memory size"
} else {
    Note "WSL keeps half the RAM: the larger models may not fit"
}

# ---------------------------------------------------------------------------------------------------------------------
# 5. XPUWay inside Ubuntu
# ---------------------------------------------------------------------------------------------------------------------
Say "Installing XPUWay in $Distro"
if (-not $Installer) {
    $cand = Get-ChildItem -Path $PSScriptRoot -Filter "xpuway-*-linux-x86_64.run" | Sort-Object LastWriteTime -Descending | Select-Object -First 1
    if (-not $cand) { Fail "no xpuway-*-linux-x86_64.run next to this script (or give -Installer PATH)" }
    $Installer = $cand.FullName
}
if (-not (Test-Path $Installer)) { Fail "$Installer not found" }
$Installer = (Resolve-Path $Installer).Path
Ok "installer: $Installer"
$linuxPath = Invoke-Linux $Distro @("wslpath", "-a", $Installer)
# copied into Linux first: unpacking from a Windows drive (/mnt/c) is slow
$flags = "--deps --router"
if ($Yes) { $flags = "$flags --yes" }
$cmd = "set -e; cp '$linuxPath' ~/xpuway-installer.run; sudo -v; sh ~/xpuway-installer.run $flags; rm -f ~/xpuway-installer.run"
& wsl.exe -d $Distro -- bash -lc $cmd
if ($LASTEXITCODE -ne 0) { Fail "the installer inside $Distro stopped (its messages are above)" }

# ---------------------------------------------------------------------------------------------------------------------
# 6. Shortcuts
# ---------------------------------------------------------------------------------------------------------------------
Say "Start menu shortcuts"
$menu = Join-Path ([Environment]::GetFolderPath("Programs")) "XPUWay"
New-Item -ItemType Directory -Path $menu -Force | Out-Null
$sh = New-Object -ComObject WScript.Shell
$lnk = $sh.CreateShortcut((Join-Path $menu "XPUWay.lnk"))
$wt = Get-Command wt.exe -ErrorAction SilentlyContinue
if ($wt) {
    $lnk.TargetPath = $wt.Source
    $lnk.Arguments = "wsl.exe -d $Distro -- bash -lc xpuway"
} else {
    $lnk.TargetPath = (Get-Command wsl.exe).Source
    $lnk.Arguments = "-d $Distro -- bash -lc xpuway"
}
$lnk.Description = "XPUWay: start, stop and benchmark models"
$lnk.Save()
$url = Join-Path $menu "XPUWay in the browser.url"
Set-Content -Path $url -Value "[InternetShortcut]`r`nURL=http://localhost:32123/`r`n" -Encoding ASCII
Ok "$menu"

Write-Host ""
Write-Host "XPUWay is installed in $Distro."
Write-Host "  Start menu > XPUWay        the terminal UI: press n to set up a model (it downloads and starts it)"
Write-Host "  XPUWay in the browser      the chat and the Monitor, once a model runs (http://localhost:32123)"
Write-Host "  http://localhost:32123/bench   benchmark a model on your cards"
Write-Host "Models are kept inside WSL (~/.local/share/xestrata in $Distro)."
