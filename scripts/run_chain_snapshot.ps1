<#
.SYNOPSIS
Run the daily NSE option-chain feature snapshot, or register it in Windows Task Scheduler.

.EXAMPLE
.\scripts\run_chain_snapshot.ps1
.\scripts\run_chain_snapshot.ps1 -RegisterTask -At "15:45"
#>
param(
    [switch]$RegisterTask,
    [string]$At = "15:45",
    [string]$TaskName = "tvlab-daily-chain-snapshot"
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$Python = Join-Path $RepoRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $Python)) {
    throw "Missing virtual environment python at $Python"
}

if ($RegisterTask) {
    $ScriptPath = Join-Path $PSScriptRoot "run_chain_snapshot.ps1"
    $Cmd = "powershell.exe -NoProfile -ExecutionPolicy Bypass -File `"$ScriptPath`""
    schtasks /Create /F /SC WEEKLY /D MON,TUE,WED,THU,FRI /TN $TaskName /TR $Cmd /ST $At | Out-Null
    Write-Host "Registered Windows scheduled task '$TaskName' weekdays at $At IST -> $ScriptPath"
    exit 0
}

Set-Location $RepoRoot
& $Python -m tvlab.cli chain snapshot
exit $LASTEXITCODE
