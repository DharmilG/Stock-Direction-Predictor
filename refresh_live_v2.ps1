<#
.SYNOPSIS
    One command to run the M7 live shadow engine and open the app.

.DESCRIPTION
    Stages the latest NSE sessions into data/v2/live, trains or reuses the frozen
    champion artifact, scores the latest session, appends the shadow ledger,
    reconciles matured rows, writes health, then starts the API and the Vite
    dashboard. It is paper trading: nothing here places an order and nothing here
    retrains or re-tunes the champion.

.PARAMETER Fetch
    Attempt a live incremental fetch of the recent OHLCV tail before running.
    Without it the runner stages from the frozen NSE plane in data/raw_v2, which
    is what the repo carries and is the only option offline.

.PARAMETER SkipLedger
    Score and write health only; do not append to or reconcile the shadow ledger.

.PARAMETER NoVariantB
    Variant A only. Since M8 the Variant B primary engine runs by default.

.PARAMETER NoKevContext
    Skip the read-only Kev-4B catalyst pills for the highlighted names.

.PARAMETER BhavcopyRetries
    How many times to wait 10 minutes and retry the runner when it reports
    AWAITING_BHAVCOPY (the day's Bhavcopy has not posted yet). Default 2.
    The M8 autopilot task relies on this instead of scoring a stale book.

.PARAMETER NoBrowser
    Start the API and the dashboard but do not open a browser tab.

.EXAMPLE
    .\refresh_live_v2.ps1
.EXAMPLE
    .\refresh_live_v2.ps1 -Fetch
#>
[CmdletBinding()]
param(
    [switch]$Fetch,
    [switch]$SkipLedger,
    [switch]$NoVariantB,
    [switch]$NoKevContext,
    [int]$BhavcopyRetries = 2,
    [switch]$NoBrowser
)

$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
Set-Location $root

function Write-Step($message) {
    Write-Host ""
    Write-Host "==> $message" -ForegroundColor Cyan
}

$python = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path $python)) {
    throw "No virtual environment at $python. Create it first: py -3.12 -m venv .venv"
}

Write-Host ""
Write-Host "  Alpha Engine v2 - LIVE SHADOW (paper / research mode)" -ForegroundColor White
Write-Host "  No orders are placed. No capital is at risk. No model is retuned." -ForegroundColor DarkGray
Write-Host ""

# ---------------------------------------------------------------- stage + run
Write-Step "M8 daily run (Variant B primary + Variant A legacy shadow)"
$runArgs = @('-m', 'stockml.live.daily_runner')
if ($Fetch) { $runArgs += '--force-stage' }
if ($SkipLedger) { $runArgs += '--skip-ledger' }
if ($NoVariantB) { $runArgs += '--no-challenger-b' }
if ($NoKevContext) { $runArgs += '--no-with-kev-context' }

# AWAITING_BHAVCOPY is a clean stop, not an error: the runner refuses to score
# a stale book when the day's Bhavcopy has not posted. The autopilot waits
# 10 minutes and retries a bounded number of times rather than noisily
# failing the evening run.
$attempt = 0
while ($true) {
    & $python @runArgs
    if ($LASTEXITCODE -ne 0) {
        throw "The daily shadow runner failed with exit code $LASTEXITCODE."
    }
    $attempt++
    $lastRunPath = Join-Path $root "results\live_last_run.json"
    $status = $null
    if (Test-Path $lastRunPath) {
        try { $status = (Get-Content $lastRunPath -Raw | ConvertFrom-Json).status } catch { $status = $null }
    }
    if ($status -ne 'AWAITING_BHAVCOPY' -or $attempt -gt $BhavcopyRetries) {
        if ($status -eq 'AWAITING_BHAVCOPY') {
            Write-Host "    Bhavcopy still not posted after $attempt attempt(s); stopping without scoring (nothing was appended)." -ForegroundColor DarkYellow
        }
        break
    }
    Write-Host "    AWAITING_BHAVCOPY: waiting 10 minutes before retry $($attempt + 1) of $($BhavcopyRetries + 1)..." -ForegroundColor DarkYellow
    Start-Sleep -Seconds 600
}

# --------------------------------------------------------------- verification
Write-Step "Touch log guard (23 sealed lines + 1 transparent M8 diagnostic line)"
$touches = Join-Path $root "results\holdout_touches.jsonl"
$lines = (Get-Content $touches).Count
Write-Host "    results/holdout_touches.jsonl has $lines line(s)."
if ($lines -ne 24) {
    throw "Expected the holdout touch log at 24 lines (23 sealed + the M8 Variant B diagnostic), found $lines."
}

Write-Step "Live artifacts"
foreach ($name in @('live_latest_predictions.json', 'live_latest_predictions.parquet',
                    'live_shadow_ledger.parquet', 'live_shadow_metrics.json',
                    'live_latest_v22b.json', 'live_shadow_ledger_v22b.parquet',
                    'live_shadow_metrics_v22b.json', 'live_health.json')) {
    $path = Join-Path $root "results\$name"
    if (Test-Path $path) {
        $item = Get-Item $path
        $age = [datetime]::UtcNow - $item.LastWriteTimeUtc
        Write-Host ("    {0,-34} {1,10:N0} bytes  {2:N0}s ago" -f $name, $item.Length, $age.TotalSeconds)
    } else {
        Write-Host ("    {0,-34} {1}" -f $name, "not written yet") -ForegroundColor DarkYellow
    }
}

# ------------------------------------------------------------------- API + UI
Write-Step "Starting the API (read-only /dashboard/v2/live/*)"
$api = Start-Process -FilePath $python `
    -ArgumentList '-m', 'uvicorn', 'stockml.api.server:app', '--host', '127.0.0.1', '--port', '8000' `
    -WorkingDirectory $root -PassThru -WindowStyle Minimized

Write-Step "Starting the dashboard (Vite)"
$npm = Get-Command npm -ErrorAction SilentlyContinue
$dashboard = $null
if ($npm) {
    $dashboard = Start-Process -FilePath $npm `
        -ArgumentList 'run', 'dev' `
        -WorkingDirectory (Join-Path $root 'stock-direction-dashboard') -PassThru -WindowStyle Minimized
} else {
    Write-Host "    npm was not found on PATH; the API is still running." -ForegroundColor DarkYellow
}

$urls = @(
    "http://127.0.0.1:8000/dashboard/v2/live/latest",
    "http://127.0.0.1:8000/dashboard/v2/live/portfolio",
    "http://127.0.0.1:8000/dashboard/v2/live/shadow-performance",
    "http://127.0.0.1:8000/dashboard/v2/live/health",
    "http://127.0.0.1:8000/dashboard/v2/live/benchmarks",
    "http://127.0.0.1:5173/#liveV2"
)

Write-Step "Endpoints"
foreach ($url in $urls) { Write-Host "    $url" }

if (-not $NoBrowser) {
    Start-Sleep -Seconds 3
    Start-Process $urls[5]
}

Write-Host ""
Write-Host "  Shadow run complete. Press Ctrl+C in each server window to stop." -ForegroundColor DarkGray
Write-Host "  API pid $($api.Id)" -ForegroundColor DarkGray
if ($dashboard) { Write-Host "  Dashboard pid $($dashboard.Id)" -ForegroundColor DarkGray }
Write-Host ""