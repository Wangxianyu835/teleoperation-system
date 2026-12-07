param(
    [Parameter(Mandatory = $true)]
    [ValidateRange(1, 30)]
    [int]$TaskNumber,
    [ValidateSet("h1_2", "gr1_t2", "g1")]
    [string]$Robot = "",
    [string]$VrIp = "",
    [string]$VrH5 = "",
    [switch]$Force
)

# VR column central entry. It deliberately reuses run_camera_task.py so the
# parameters (hand force, smoothing, calibration, startup gate, grasp assist,
# snapshot/telemetry/report paths) are identical to the MediaPipe column; only
# --source vr plus --vr-ip/--vr-h5 differ.
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$configPath = Join-Path $PSScriptRoot "vr30_config.json"
$config = $null
if (Test-Path -LiteralPath $configPath) {
    $config = Get-Content -LiteralPath $configPath -Raw | ConvertFrom-Json
}
if (-not $Robot) {
    $Robot = if ($null -ne $config -and $config.robot) { [string]$config.robot } else { "g1" }
}
if (-not $VrIp) {
    if ($env:VR_IP) {
        $VrIp = $env:VR_IP
    } elseif ($null -ne $config -and $config.ip) {
        $VrIp = [string]$config.ip
    } else {
        $VrIp = "172.20.10.10"
    }
}
if (-not $VrH5) { $VrH5 = $env:VR_H5 }

$python = "E:\cache\envs\teleop-pin\python.exe"
if (-not (Test-Path -LiteralPath $python)) { $python = "E:\python3.11.7\python.exe" }
$env:PYTHONPATH = "$root\src;$root\lib;E:\cache\teleop-pin-path;E:\python3.11.7\Lib\site-packages"
$env:PYTHONUTF8 = "1"

$taskArgs = @(
    (Join-Path $PSScriptRoot "run_camera_task.py"),
    "--task-number", $TaskNumber,
    "--source", "vr",
    "--robot", $Robot
)
if ($VrH5) {
    $taskArgs += @("--vr-h5", $VrH5)
} else {
    $taskArgs += @("--vr-ip", $VrIp)
}
if ($Force) { $taskArgs += "--force" }

Write-Host ("[VR] task={0} robot={1} source={2}" -f `
    $TaskNumber, $Robot, $(if ($VrH5) { "replay $VrH5" } else { "live $VrIp" })) `
    -ForegroundColor Cyan
& $python @taskArgs
exit $LASTEXITCODE
