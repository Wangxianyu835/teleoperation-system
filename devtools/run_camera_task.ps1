param(
    [Parameter(Mandatory = $true)]
    [ValidateRange(1, 30)]
    [int]$TaskNumber,
    [ValidateSet("h1_2", "gr1_t2", "g1")]
    [string]$Robot = "gr1_t2",
    [switch]$Force
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$manifestPath = Join-Path $PSScriptRoot "camera30_manifest.json"
$manifest = Get-Content -LiteralPath $manifestPath -Raw | ConvertFrom-Json
$entry = $manifest.tasks | Where-Object { $_.id -eq $TaskNumber } | Select-Object -First 1
if ($null -eq $entry) {
    throw "Task $TaskNumber is missing from camera30_manifest.json"
}

$outRoot = Join-Path $root (
    "outputs\paper_eval\camera30_20261128" `
    + $(if ($Robot -eq "h1_2") { "" } else { "_$Robot" }))
$stateDir = Join-Path $outRoot "_state"
$snapshotDir = Join-Path $outRoot "snapshots"
$reportPath = Join-Path $outRoot ("vision_{0:D2}_{1}.json" -f $entry.id, $entry.task)
$telemetryPath = Join-Path $outRoot ("telemetry_{0:D2}_{1}.jsonl" -f $entry.id, $entry.task)
New-Item -ItemType Directory -Force -Path $outRoot, $stateDir, $snapshotDir | Out-Null

if (-not $Force) {
    foreach ($previous in $manifest.tasks | Where-Object { $_.id -lt $entry.id }) {
        $marker = Join-Path $stateDir ("task_{0:D2}_{1}.done" -f $previous.id, $previous.task)
        if (-not (Test-Path -LiteralPath $marker)) {
            throw ("Task {0} ({1}) must be completed first. Missing: {2}" -f `
                $previous.id, $previous.task, $marker)
        }
    }
}

$lockPath = Join-Path $stateDir "camera30.lock"
try {
    $lock = [System.IO.File]::Open(
        $lockPath,
        [System.IO.FileMode]::CreateNew,
        [System.IO.FileAccess]::ReadWrite,
        [System.IO.FileShare]::None)
} catch {
    throw "Another camera30 task is already running: $lockPath"
}

try {
    $lockText = [System.Text.Encoding]::UTF8.GetBytes("pid=$PID task=$TaskNumber")
    $lock.Write($lockText, 0, $lockText.Length)
    $lock.Flush()

    Write-Host ("=== TASK {0:D2}/30: {1} | robot={2} | side={3} | strategy={4} ===" -f `
        $entry.id, $entry.task, $Robot, $entry.side, $entry.strategy) -ForegroundColor Cyan
    Write-Host ("report: {0}" -f $reportPath)
    Write-Host ("telemetry: {0}" -f $telemetryPath)

    . (Join-Path $PSScriptRoot "env_e_drive_cache.ps1")
    $env:Path = "E:\cache\envs\teleop-pin;E:\cache\envs\teleop-pin\Library\bin;$env:Path"
    $env:PYTHONPATH = "$root\src;$root\lib;E:\cache\teleop-pin-path;E:\python3.11.7\Lib\site-packages"
    $env:PYTHONUTF8 = "1"
    $python = "E:\cache\envs\teleop-pin\python.exe"
    $taskEval = Join-Path $PSScriptRoot "task_eval.py"
    $taskArgs = @(
        $taskEval,
        "--task", $entry.task,
        "--robot", $Robot,
        "--policy", "camera",
        "--side", $entry.side,
        "--trials", "1",
        "--camera-backend", "dshow",
        "--camera-hand-force", "600",
        "--hand-smoothing", "0.50",
        "--camera-arm-calibrate-mode", "track",
        "--camera-startup-orientation-deg", "15",
        "--camera-grasp-assist", "on",
        "--max-sim-s", "45",
        "--max-wall-s", "120",
        "--allow-gui-mouse-picking",
        "--render",
        "--preview",
        "--snapshot-dir", $snapshotDir,
        "--camera-telemetry", $telemetryPath,
        "--json", $reportPath
    )
    & $python @taskArgs
    $exitCode = $LASTEXITCODE
    if ($exitCode -ne 0 -or -not (Test-Path -LiteralPath $reportPath)) {
        throw ("Task did not produce a complete report (exit={0})" -f $exitCode)
    }

    $result = Get-Content -LiteralPath $reportPath -Raw | ConvertFrom-Json
    $summary = $result.reports[0].summary
    $status = if ($summary.successes -gt 0) { "success" } else { "failed" }
    $marker = Join-Path $stateDir ("task_{0:D2}_{1}.done" -f $entry.id, $entry.task)
    $stamp = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    Set-Content -LiteralPath $marker -Encoding UTF8 `
        -Value ("{0}`nstatus={1}`nrobot={2}`nreport={3}" -f `
            $stamp, $status, $Robot, $reportPath)
    Write-Host ("=== TASK {0:D2} COMPLETE: {1} ===" -f $entry.id, $status) `
        -ForegroundColor $(if ($status -eq "success") { "Green" } else { "Yellow" })
} finally {
    if ($null -ne $lock) {
        $lock.Dispose()
    }
    if (Test-Path -LiteralPath $lockPath) {
        Remove-Item -LiteralPath $lockPath -Force
    }
}
