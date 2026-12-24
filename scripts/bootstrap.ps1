#Requires -Version 5.1
<#
.SYNOPSIS
    InfinityEngineMapGenerator one-click bootstrap.

.DESCRIPTION
    Called by Start.bat / setup.bat / launch.bat. Performs, idempotently:

      1. Locates a usable Python (existing .venv > system Python > uv-managed
         Python provisioned automatically when no Python exists).
      2. Creates .venv inside the project folder when missing.
      3. Installs or repairs pinned dependencies (never touches the global
         Python installation; no administrator rights needed).
      4. Verifies the PyTorch CUDA runtime (informational only - the
         application itself explains GPU problems to the user).
      5. Launches the desktop application with pythonw (no console).

    On any failure a message box explains what happened and where the log is.
#>
[CmdletBinding()]
param(
    [switch]$Force,        # reinstall dependencies even when they look healthy
    [switch]$NoLaunch,     # perform setup only, do not start the app
    [string]$PythonVersion = "3.12"
)

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"

$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

$LogDir = Join-Path $Root "logs"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
$LogFile = Join-Path $LogDir "setup.log"
$DepsMarker = Join-Path $Root ".venv" | Join-Path -ChildPath ".immg_deps.json"

function Write-Log {
    param([string]$Message)
    $line = "[{0}] {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $Message
    try { Add-Content -Path $LogFile -Value $line -Encoding UTF8 } catch { }
    Write-Host $line
}

function Fail {
    param([string]$Message)
    Write-Log "ERROR: $Message"
    try {
        Add-Type -AssemblyName System.Windows.Forms | Out-Null
        [System.Windows.Forms.MessageBox]::Show(
            "InfinityEngineMapGenerator could not finish preparing itself.`n`n$Message`n`nThe full details are in:`n$LogFile",
            "InfinityEngineMapGenerator - Setup",
            [System.Windows.Forms.MessageBoxButtons]::OK,
            [System.Windows.Forms.MessageBoxIcon]::Error) | Out-Null
    } catch { }
    try { Start-Process explorer.exe "$LogDir" } catch { }
    exit 1
}

function Get-FileHashString {
    param([string]$Path)
    return (Get-FileHash -Path $Path -Algorithm SHA256).Hash
}

Write-Log "=== bootstrap start ==="
Write-Log "OS: $([System.Environment]::OSVersion.VersionString) / 64-bit: $([System.Environment]::Is64BitOperatingSystem)"
Write-Log "Project root: $Root"

# ---------------------------------------------------------------------
# 1. Locate a Python interpreter (or provision one with uv)
# ---------------------------------------------------------------------
$VenvPython = Join-Path $Root ".venv\Scripts\python.exe"
$BasePython = $null

function Test-PythonCandidate {
    param([string]$Exe, [string[]]$PrefixArgs)
    try {
        $out = & $Exe @PrefixArgs --version 2>&1
        if ($LASTEXITCODE -eq 0 -and $out -match "Python (\d+)\.(\d+)") {
            return [int]$Matches[1] * 100 + [int]$Matches[2]
        }
    } catch { }
    return $null
}

if (Test-Path $VenvPython) {
    Write-Log "Using existing virtual environment."
    $BasePython = $null   # venv already exists; nothing to provision
} else {
    # 2a. System Python via the py launcher (preferred: real installs only).
    foreach ($ver in @("-3.12", "-3.13", "-3.11", "-3.10", "-3")) {
        $found = Test-PythonCandidate "py" @($ver)
        if ($found -ge 310) {
            $BasePython = "py $ver"
            Write-Log "Found system Python via launcher (py $ver, code $found)."
            break
        }
    }
    # 2b. Python on PATH.
    if (-not $BasePython) {
        $pyCmd = Get-Command python -ErrorAction SilentlyContinue
        if ($pyCmd -and $pyCmd.Source -notmatch "WindowsApps") {
            $found = Test-PythonCandidate $pyCmd.Source @()
            if ($found -ge 310) {
                $BasePython = $pyCmd.Source
                Write-Log "Found system Python on PATH ($($pyCmd.Source))."
            }
        }
    }
    # 2c. No Python at all: provision one with uv (single static binary).
    if (-not $BasePython) {
        Write-Log "No Python installation found. Provisioning Python $PythonVersion with uv..."
        $UvDir = Join-Path $Root "runtime"
        New-Item -ItemType Directory -Force -Path $UvDir | Out-Null
        $UvExe = Join-Path $UvDir "uv.exe"
        if (-not (Test-Path $UvExe)) {
            $UvUrl = "https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-pc-windows-msvc.exe"
            Write-Log "Downloading uv from $UvUrl"
            try {
                Invoke-WebRequest -Uri $UvUrl -OutFile $UvExe -UseBasicParsing
            } catch {
                Fail "Could not download the uv tool ($($_.Exception.Message)). Check your internet connection."
            }
        }
        Write-Log "Installing Python $PythonVersion (this happens once)..."
        & $UvExe python install $PythonVersion 2>&1 | ForEach-Object { Write-Log "uv: $_" }
        if ($LASTEXITCODE -ne 0) { Fail "uv could not install Python $PythonVersion." }
        $PythonPath = & $UvExe python find $PythonVersion 2>$null
        if (-not $PythonPath) { Fail "uv installed Python but the interpreter path could not be found." }
        Write-Log "uv-provisioned Python at: $PythonPath"
        # Create the venv directly with uv (fast) using the provisioned interpreter.
        & $UvExe venv (Join-Path $Root ".venv") --python $PythonPath 2>&1 |
            ForEach-Object { Write-Log "uv: $_" }
        if ($LASTEXITCODE -ne 0) { Fail "uv could not create the virtual environment." }
        $BasePython = $null
    }
}

# ---------------------------------------------------------------------
# 2. Create the virtual environment if it still does not exist
# ---------------------------------------------------------------------
if (-not (Test-Path $VenvPython)) {
    Write-Log "Creating virtual environment at .venv ..."
    if ($BasePython -like "py *") {
        $parts = $BasePython -split " ", 2
        & $parts[0] $parts[1] -m venv (Join-Path $Root ".venv")
    } elseif ($BasePython) {
        & $BasePython -m venv (Join-Path $Root ".venv")
    } else {
        Fail "No usable Python interpreter was found and none could be provisioned."
    }
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path $VenvPython)) {
        Fail "The virtual environment could not be created."
    }
    Write-Log "Virtual environment created."
    & $VenvPython -m pip install --upgrade pip --quiet --disable-pip-version-check 2>&1 |
        Out-Null
}

# ---------------------------------------------------------------------
# 3. Install / repair dependencies (skipped when marker matches)
# ---------------------------------------------------------------------
$ReqFile = Join-Path $Root "requirements.txt"
$ReqHash = Get-FileHashString $ReqFile
$PyVersion = & $VenvPython --version 2>$null

$MarkerOk = $false
if (-not $Force -and (Test-Path $DepsMarker)) {
    try {
        $Marker = Get-Content $DepsMarker -Raw | ConvertFrom-Json
        if ($Marker.requirements_hash -eq $ReqHash -and $Marker.python -eq $PyVersion) {
            # Confirm the heavy imports actually work (catches corrupted installs).
            $null = & $VenvPython -c "import torch, diffusers, PySide6, huggingface_hub" 2>&1
            if ($LASTEXITCODE -eq 0) { $MarkerOk = $true }
        }
    } catch { }
}

if ($MarkerOk) {
    Write-Log "Dependencies already installed and healthy (marker match). Skipping install."
} else {
    Write-Log "Installing dependencies (this may take several minutes the first time)..."
    & $VenvPython -m pip install -r $ReqFile --disable-pip-version-check --no-input 2>&1 |
        ForEach-Object { Write-Log "pip: $_" }
    if ($LASTEXITCODE -ne 0) {
        Fail "Dependency installation failed. The most common causes are a lost internet connection or an antivirus blocking the download. See $LogFile for details."
    }
    @{
        requirements_hash = $ReqHash
        python            = $PyVersion
        installed_at      = (Get-Date -Format "yyyy-MM-dd HH:mm:ss")
    } | ConvertTo-Json | Set-Content -Path $DepsMarker -Encoding UTF8
    Write-Log "Dependencies installed."
}

# ---------------------------------------------------------------------
# 4. Verify the inference runtime (informational only - never fatal)
# ---------------------------------------------------------------------
# Two hard-won rules for this probe:
#  * The Python snippet must not contain double-quote characters: Windows
#    PowerShell 5.1 mangles embedded quotes when passing -c arguments to
#    native commands, which turns them into a SyntaxError.
#  * The probe is informational; with $ErrorActionPreference=Stop a stray
#    stderr line would abort the whole setup, so relax it around the call.
$prevEap = $ErrorActionPreference
$ErrorActionPreference = "Continue"
$runtimeOut = & $VenvPython -c @'
import torch
cuda = torch.cuda.is_available()
print('TORCH=' + torch.__version__ + ' CUDA=' + str(cuda))
if cuda:
    p = torch.cuda.get_device_properties(0)
    vram = p.total_memory / 2 ** 30
    print('GPU=' + p.name + ' VRAM=' + format(vram, '.1f') + 'GB')
'@ 2>&1
$runtimeExit = $LASTEXITCODE
$ErrorActionPreference = $prevEap
if ($runtimeExit -ne 0) {
    Write-Log "runtime probe failed (exit $runtimeExit); continuing without GPU info."
}
if ($runtimeOut) {
    foreach ($line in $runtimeOut) { Write-Log "runtime: $line" }
}

# ---------------------------------------------------------------------
# 5. Launch the application (pythonw: no console window)
# ---------------------------------------------------------------------
if (-not $NoLaunch) {
    $Pythonw = Join-Path $Root ".venv\Scripts\pythonw.exe"
    if (-not (Test-Path $Pythonw)) { $Pythonw = $VenvPython }
    Write-Log "Starting the application..."
    Start-Process -FilePath $Pythonw `
        -ArgumentList "-m", "app.main" `
        -WorkingDirectory $Root
    Write-Log "Application launched."
}

Write-Log "=== bootstrap end ==="
exit 0