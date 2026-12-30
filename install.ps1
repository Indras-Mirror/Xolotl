# Xolotl installer for Windows 10/11 x86_64 (PowerShell 5.1+):
#
#   irm https://raw.githubusercontent.com/Indras-Mirror/Xolotl/main/install.ps1 | iex
#
# What it does: checks git, Python >= 3.10 (venv + pip) and an NVIDIA driver, clones or updates the Xolotl source into
# %LOCALAPPDATA%\Xolotl\src, makes a virtualenv there and installs requirements.txt, writes the xolotl.cmd shim into
# %LOCALAPPDATA%\Xolotl\bin, adds that folder to the user PATH, then runs `xolotl setup`.
# Safe to re-run: an existing install is updated in place.
#
# Environment overrides: XOLOTL_REPO_URL, XOLOTL_REF (default main), XOLOTL_SRC, XOLOTL_BIN_DIR, XOLOTL_NO_SETUP=1.

$ErrorActionPreference = "Stop"

function Say([string]$m) { Write-Host "xolotl install: $m" }
function Die([string]$m) { Write-Host "xolotl install: error: $m" -ForegroundColor Red; exit 1 }
function Have([string]$name) { return ($null -ne (Get-Command $name -ErrorAction SilentlyContinue)) }

# --- prerequisites -----------------------------------------------------------------------------------------------------

if (-not [Environment]::Is64BitOperatingSystem) { Die "Windows x86_64 is required (32-bit Windows is not supported)" }
$arch = $env:PROCESSOR_ARCHITECTURE
if ($arch -eq "ARM64") { Die "x86_64 is required (found ARM64): Xolotl's engines are built for NVIDIA x86_64 cards" }
if ($arch -ne "AMD64") { Die "x86_64 is required (found $arch)" }

if (-not (Have "nvidia-smi")) {
  Die "NVIDIA driver not found (nvidia-smi is missing). Install the NVIDIA driver for your card from https://www.nvidia.com/Download/index.aspx and reboot, then re-run this script."
}
& nvidia-smi -L | Out-Null
if ($LASTEXITCODE -ne 0) {
  Die "nvidia-smi is installed but the NVIDIA driver is not working (try rebooting, or run: nvidia-smi)"
}

if (-not (Have "git")) {
  Die "git is required. Install it with: winget install --id Git.Git -e   (or https://git-scm.com/download/win)"
}

$pythonExe = $null
$pythonArgs = @()
if (Have "python") { $pythonExe = "python" }
elseif (Have "py") { $pythonExe = "py"; $pythonArgs = @("-3") }
if (-not $pythonExe) {
  Die "Python 3.10+ is required. Install it with: winget install --id Python.Python.3.12 -e   (tick 'Add python.exe to PATH')"
}
& $pythonExe @pythonArgs -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)"
if ($LASTEXITCODE -ne 0) {
  Die "Python 3.10+ is required. Install it with: winget install --id Python.Python.3.12 -e"
}
& $pythonExe @pythonArgs -m venv --help | Out-Null
if ($LASTEXITCODE -ne 0) {
  Die "Python's venv module is missing; reinstall Python from python.org (or winget install --id Python.Python.3.12 -e)"
}

# --- source checkout ---------------------------------------------------------------------------------------------------

$LocalAppData = if ($env:LOCALAPPDATA) { $env:LOCALAPPDATA } else { Join-Path $HOME "AppData\Local" }
$Src = if ($env:XOLOTL_SRC) { $env:XOLOTL_SRC } else { Join-Path $LocalAppData "Xolotl\src" }
$RepoUrl = if ($env:XOLOTL_REPO_URL) { $env:XOLOTL_REPO_URL } else { "https://github.com/Indras-Mirror/Xolotl.git" }
$Ref = if ($env:XOLOTL_REF) { $env:XOLOTL_REF } else { "main" }
$BinDir = if ($env:XOLOTL_BIN_DIR) { $env:XOLOTL_BIN_DIR } else { Join-Path $LocalAppData "Xolotl\bin" }
$Venv = Join-Path $Src ".venv"
$VenvPy = Join-Path $Venv "Scripts\python.exe"

if (Test-Path (Join-Path $Src ".git")) {
  Say "updating $Src ($Ref) ..."
  git -C $Src remote set-url origin $RepoUrl 2>$null | Out-Null
  git -C $Src fetch --depth 1 origin $Ref
  if ($LASTEXITCODE -ne 0) { Die "git fetch failed in $Src" }
  git -C $Src checkout -q -B $Ref FETCH_HEAD
  if ($LASTEXITCODE -ne 0) { Die "git checkout failed in $Src" }
} else {
  if (Test-Path $Src) {
    Die "$Src exists and is not a git checkout; move it away or set XOLOTL_SRC to another directory"
  }
  Say "cloning $RepoUrl ($Ref) into $Src ..."
  New-Item -ItemType Directory -Force -Path (Split-Path -Parent $Src) | Out-Null
  git clone --depth 1 --branch $Ref $RepoUrl $Src
  if ($LASTEXITCODE -ne 0) { Die "git clone failed" }
}

# --- venv + Python packages --------------------------------------------------------------------------------------------

if (-not (Test-Path $VenvPy)) {
  Say "creating Python virtualenv in $Venv ..."
  & $pythonExe @pythonArgs -m venv $Venv
  if ($LASTEXITCODE -ne 0) { Die "could not create the virtualenv in $Venv" }
}

$Reqs = Join-Path $Src "requirements.txt"
if (Test-Path $Reqs) {
  Say "installing Python packages (one-time; the server needs them) ..."
  & $VenvPy -m pip install --disable-pip-version-check -q -r $Reqs
  if ($LASTEXITCODE -ne 0) {
    Say "warning: pip install failed (offline?); xolotl setup/list still work, but serving needs these packages."
    Say "  retry later with: `"$VenvPy`" -m pip install -r `"$Reqs`""
  }
}

# --- the xolotl command shim -------------------------------------------------------------------------------------------

New-Item -ItemType Directory -Force -Path $BinDir | Out-Null
$ShimPath = Join-Path (Convert-Path -LiteralPath $BinDir) "xolotl.cmd"   # in full: .NET does not follow Set-Location
# cmd reads a batch file in the console's code page, which may not hold a non-ASCII folder name. For the standard layout
# let cmd resolve the checkout beside the bin folder at run time. Another checkout with such a name is read as UTF-8, and
# the console gets its code page back.
$SetSource = if (-not $env:XOLOTL_SRC -and -not $env:XOLOTL_BIN_DIR) {
  'for %%I in ("%~dp0..\src") do set "XOLOTL_SRC=%%~fI"'
} elseif ($Src -match '[^\x00-\x7F]') {
  @"
for /f "tokens=2 delims=:." %%I in ('chcp') do set "XOLOTL_CP=%%I"
chcp 65001 >nul
set "XOLOTL_SRC=$Src"
chcp %XOLOTL_CP% >nul
"@
} else {
  "set `"XOLOTL_SRC=$Src`""
}
$Shim = @"
@echo off
rem xolotl: written by install.ps1
$SetSource
if defined PYTHONPATH (
  set "PYTHONPATH=%XOLOTL_SRC%;%PYTHONPATH%"
) else (
  set "PYTHONPATH=%XOLOTL_SRC%"
)
if exist "%XOLOTL_SRC%\.venv\Scripts\python.exe" (
  "%XOLOTL_SRC%\.venv\Scripts\python.exe" -m xolotl_models %*
) else (
  python -m xolotl_models %*
)
exit /b %ERRORLEVEL%
"@
# UTF-8 without a byte order mark, which cmd would take for a part of the first line
[IO.File]::WriteAllText($ShimPath, $Shim + "`r`n", (New-Object System.Text.UTF8Encoding $false))
Say "wrote $ShimPath"

$userPath = [Environment]::GetEnvironmentVariable("Path", "User")
if (-not $userPath) { $userPath = "" }
$hasBin = ($userPath -split ";") -contains $BinDir
if (-not $hasBin) {
  $newPath = if ($userPath.TrimEnd(";")) { $userPath.TrimEnd(";") + ";" + $BinDir } else { $BinDir }
  [Environment]::SetEnvironmentVariable("Path", $newPath, "User")
  Say "added $BinDir to your user PATH (new terminals will see it)"
}
if (($env:Path -split ";") -notcontains $BinDir) { $env:Path = $env:Path + ";" + $BinDir }

# --- Windows engine note -----------------------------------------------------------------------------------------------

Say "Windows guides: docs/WINDOWS.md (ds41) and docs/XOLOTL_INSTALL.md (deepseek-ada on an RTX 4090)."
Say "  strata, dense, inkling, glimmer, lfm3 and ernie build untested on Windows; hy4 is unsupported (Linux/Windows)."
Say "  Building needs CMake, Ninja, the CUDA Toolkit and Visual Studio 2022 C++ Build Tools:"
Say "    winget install --id Kitware.CMake -e"
Say "    winget install --id Ninja-build.Ninja -e"
Say "    winget install --id Microsoft.VisualStudio.2022.BuildTools -e --override `"--wait --passive --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended`""
Say "    CUDA Toolkit 12.x (13.0+ for Xolotl-Ada or RTX 50): https://developer.nvidia.com/cuda-downloads"

# --- setup walkthrough -------------------------------------------------------------------------------------------------

if ($env:XOLOTL_NO_SETUP -eq "1") {
  Say "installed. Setup skipped (XOLOTL_NO_SETUP=1); run it with: $ShimPath setup"
  exit 0
}

Say "starting xolotl setup ..."
& $ShimPath setup
if ($LASTEXITCODE -ne 0) {
  Say "xolotl setup exited non-zero; re-run it with: $ShimPath setup"
}
