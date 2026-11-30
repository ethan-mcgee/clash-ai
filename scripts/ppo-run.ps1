<#
.SYNOPSIS
Runs a PPO training run to its end (its --hours, or early stopping), resuming from last.pt after
a crash, up to -Restarts times.

.DESCRIPTION
Every option after -Name (and -After, -Restarts, -Python) goes to clashai.train.ppo unchanged. The
first attempt starts fresh unless the run already has a last.pt; later ones add --resume. Output
goes to <data>\runs\ppo\<name>\console.log, with the launcher's own lines marked "launcher:".

Start it hidden, so it outlives the terminal, from the repository root:

    Start-Process powershell -WindowStyle Hidden -ArgumentList '-NoProfile','-ExecutionPolicy',
        'Bypass','-File','scripts\ppo-run.ps1','-Name','ppo5','--init','<best.pt>','--compile', ...

-After <run> first waits for that run's launcher to finish, and starts only if its last attempt
ended cleanly (exit code 0) and left a best.pt.

To stop it, create an empty file named STOP in the run's folder: no further attempt starts. To stop
the attempt in progress too, end its python.exe as well.

The data root is CLASHAI_DATA (default D:\ml-data\clash-ai). TORCHINDUCTOR_CACHE_DIR and
TRITON_CACHE_DIR default to folders under <data>\cache, so --compile's kernels are kept.
#>
# By name only: an option that takes several values (--pilots a b c) would otherwise have its later
# values bound by position to -After and -Restarts.
[CmdletBinding(PositionalBinding = $false)]
param(
    [Parameter(Mandatory)] [string]$Name,
    [string]$After,
    [int]$Restarts = 6,
    [string]$Python = "python",
    [Parameter(ValueFromRemainingArguments)] [string[]]$Train
)
$ErrorActionPreference = "Continue"
$data = if ($env:CLASHAI_DATA) { $env:CLASHAI_DATA } else { "D:\ml-data\clash-ai" }
$runs = Join-Path $data "runs\ppo"
$run = Join-Path $runs $Name
New-Item -ItemType Directory -Force $run | Out-Null
$log = Join-Path $run "console.log"
function Write-Line([string]$text) { Add-Content -Encoding ascii $log "$(Get-Date -Format s) launcher: $text" }

if ($After) {
    $prev = Join-Path $runs "$After\console.log"
    Write-Line "waiting for $After to finish"
    while (-not ((Test-Path $prev) -and ((Get-Content $prev -Tail 3) -match "launcher: finished"))) {
        Start-Sleep 60
    }
    $ends = Select-String -Path $prev -Pattern "launcher: attempt \d+ ended with exit code (-?\d+)"
    $code = if ($ends) { $ends[-1].Matches[0].Groups[1].Value } else { "none" }
    if ($code -ne "0") {
        Write-Line "$After's last attempt ended with exit code $code; not starting"
        Write-Line "finished"
        exit 1
    }
    if (-not (Test-Path (Join-Path $runs "$After\best.pt"))) {
        Write-Line "$After left no best.pt; not starting"
        Write-Line "finished"
        exit 1
    }
    Start-Sleep 120  # let the previous run's GPU and JVM memory go
}

if (-not $env:TORCHINDUCTOR_CACHE_DIR) { $env:TORCHINDUCTOR_CACHE_DIR = Join-Path $data "cache\inductor" }
if (-not $env:TRITON_CACHE_DIR) { $env:TRITON_CACHE_DIR = Join-Path $data "cache\triton" }
$env:PYTHONUNBUFFERED = "1"
Set-Location (Split-Path $PSScriptRoot -Parent)
# cmd does the redirection: PowerShell 5.1's would write UTF-16 and wrap stderr lines.
$quoted = ($Train | ForEach-Object { if ($_ -match '\s') { "`"$_`"" } else { $_ } }) -join " "
for ($attempt = 1; $attempt -le $Restarts + 1; $attempt++) {
    if (Test-Path (Join-Path $run "STOP")) { Write-Line "STOP file found, not starting"; break }
    $resume = if (Test-Path (Join-Path $run "last.pt")) { "--resume" } else { "" }
    Write-Line "attempt $attempt $resume"
    & cmd.exe /d /c "`"$Python`" -m clashai.train.ppo --name $Name $quoted $resume >> `"$log`" 2>&1"
    $code = $LASTEXITCODE
    Write-Line "attempt $attempt ended with exit code $code"
    if ($code -eq 0) { break }
    Start-Sleep 60  # let the GPU's and the JVM's memory go before the next attempt
}
Write-Line "finished"
