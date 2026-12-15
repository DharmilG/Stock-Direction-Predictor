<#
.SYNOPSIS
    Register, inspect or remove the M8 daily autopilot for the live v2 engine.

.DESCRIPTION
    Installs a Windows Scheduled Task, AlphaEngineLiveV2Daily, that runs
    refresh_live_v2.ps1 -Fetch -NoBrowser at 17:00 IST Mon-Fri. The refresh
    script stages the latest NSE session, updates BOTH live engines (Variant B
    primary + Variant A legacy shadow), reconciles matured 5-day (T+6) and
    20-day (T+21) rows, and retries when the Bhavcopy has not posted yet
    (AWAITING_BHAVCOPY) instead of scoring a stale book. Output is appended
    to logs\live_autopilot.log.

.PARAMETER Install
    Register the task (replaces any existing task of the same name).

.PARAMETER Remove
    Unregister the task.

.PARAMETER Status
    Show whether the task exists and its next run time (the default).

.EXAMPLE
    .\setup_live_v2_task.ps1 -Install
.EXAMPLE
    .\setup_live_v2_task.ps1 -Status
.EXAMPLE
    .\setup_live_v2_task.ps1 -Remove
#>
[CmdletBinding()]
param(
    [switch]$Install,
    [switch]$Remove,
    [switch]$Status
)

$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
$taskName = 'AlphaEngineLiveV2Daily'
$refresh = Join-Path $root 'refresh_live_v2.ps1'
$logDir = Join-Path $root 'logs'
$logFile = Join-Path $logDir 'live_autopilot.log'

function Show-Status {
    $task = Get-ScheduledTask -TaskName $taskName -ErrorAction SilentlyContinue
    if (-not $task) {
        Write-Host "Task '$taskName' is not registered. Install it with: .\setup_live_v2_task.ps1 -Install" -ForegroundColor DarkYellow
        return
    }
    $info = Get-ScheduledTaskInfo -TaskName $taskName
    Write-Host "Task '$taskName' is registered."
    Write-Host ("    State:      {0}" -f $task.State)
    Write-Host ("    Next run:   {0}" -f $info.NextRunTime)
    Write-Host ("    Last run:   {0} (result {1})" -f $info.LastRunTime, $info.LastTaskResult)
    Write-Host ("    Log:        {0}" -f $logFile)
}

if ($Remove) {
    $task = Get-ScheduledTask -TaskName $taskName -ErrorAction SilentlyContinue
    if ($task) {
        Unregister-ScheduledTask -TaskName $taskName -Confirm:$false
        Write-Host "Removed scheduled task '$taskName'." -ForegroundColor Green
    } else {
        Write-Host "Task '$taskName' was not registered; nothing to remove."
    }
    return
}

if (-not $Install) {
    Show-Status
    return
}

if (-not (Test-Path $refresh)) {
    throw "Refresh script not found at $refresh"
}
New-Item -ItemType Directory -Force -Path $logDir | Out-Null

$command = "& '$refresh' -Fetch -NoBrowser *>> '$logFile'"
$action = New-ScheduledTaskAction -Execute 'powershell.exe' `
    -Argument "-NoProfile -ExecutionPolicy Bypass -Command `"$command`"" `
    -WorkingDirectory $root
$trigger = New-ScheduledTaskTrigger -Weekly -DaysOfWeek Monday, Tuesday, Wednesday, Thursday, Friday `
    -At 17:00
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable `
    -MultipleInstances IgnoreNew -ExecutionTimeLimit (New-TimeSpan -Hours 2) `
    -RestartCount 0
$principal = New-ScheduledTaskPrincipal -UserId $env:USERNAME -LogonType Interactive -RunLevel Limited

Register-ScheduledTask -TaskName $taskName -Action $action -Trigger $trigger `
    -Settings $settings -Principal $principal -Force | Out-Null
Write-Host "Installed scheduled task '$taskName': Mon-Fri 17:00 -> refresh_live_v2.ps1 -Fetch -NoBrowser" -ForegroundColor Green
Show-Status
