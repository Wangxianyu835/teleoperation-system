# 队友一条命令跑 VR（Apple Vision Pro）—— 不用记 PYTHONPATH
#
#   .\vr\start.ps1                                  默认：看效果（g1 / pickcube / 15 s）
#   .\vr\start.ps1 -Ip 172.20.10.10                 指定 AVP 地址（Tracking Streamer 上显示的）
#   .\vr\start.ps1 -Action task -TaskNumber 1       跑一个任务（写报告 + 图库）
#   .\vr\start.ps1 -Action all -Robots g1           3 台 × 30 个任务批量（可断点续跑）
#   .\vr\start.ps1 -H5 outputs\tmp_probe\fake_vr.h5 没有头显时用录制回放验证代码
#
# 只做三件事：拼 PYTHONPATH、校验参数、调用 vr\ 里的脚本。不碰 MediaPipe / 相机链路。

param(
    [ValidateSet("quickcheck", "task", "all", "help")]
    [string]$Action = "quickcheck",
    [string]$Ip = "",
    [string]$H5 = "",
    [string]$Robot = "g1",
    [string[]]$Robots = @("g1"),
    [int]$TaskNumber = 1,
    [string]$Tasks = "",
    [double]$Seconds = 15,
    [string]$Python = "E:\cache\envs\teleop-pin\python.exe",
    [switch]$Headless,
    [switch]$NoWindow,
    [switch]$Force
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

if (-not (Test-Path $Python)) {
    $found = Get-Command python -ErrorAction SilentlyContinue
    if (-not $found) { throw "python not found; pass -Python <path>" }
    $Python = $found.Source
}

$env:PYTHONPATH = ($root + "\src;" + $root + "\lib;E:\cache\teleop-pin-path;E:\python3.11.7\Lib\site-packages")
$env:PYTHONUTF8 = "1"

function Show-Help {
    Write-Host "Usage (AVP: open Tracking Streamer, press Start, remember the address):"
    Write-Host ""
    Write-Host "  .\vr\start.ps1 -Ip 172.20.10.10                     quickcheck: window + one-screen digest"
    Write-Host "  .\vr\start.ps1 -Ip 172.20.10.10 -Action task -TaskNumber 1"
    Write-Host "  .\vr\start.ps1 -Ip 172.20.10.10 -Action all -Robots g1 h1_2 gr1_t2 -Headless"
    Write-Host ""
    Write-Host "Without the headset (validate the code path):"
    Write-Host "  .\vr\start.ps1 -H5 outputs\tmp_probe\fake_vr.h5 -NoWindow"
    Write-Host ""
    Write-Host "Pass line: hand% > 60, joint travel > 0.5 rad, wrist res 30-80 mm."
}

if ($Action -eq "help") { Show-Help; exit 0 }
if (-not $Ip -and -not $H5) { Show-Help; throw "need -Ip (live) or -H5 (replay)" }

$sourceArgs = @()
if ($H5) { $sourceArgs += @("--vr-h5", $H5) } else { $sourceArgs += @("--vr-ip", $Ip) }

# PowerShell 5.1 会把原生程序写到 stderr 的内容当成终止错误；调用 Python 前放宽。
$ErrorActionPreference = "Continue"

switch ($Action) {
    "quickcheck" {
        $callArgs = @("$root\vr\run_vr_quickcheck.py") + $sourceArgs
        $callArgs += @("--task", "pickcube", "--robot", $Robot, "--seconds", "$Seconds")
        if ($NoWindow) { $callArgs += "--no-window" }
        & $Python @callArgs
    }
    "task" {
        $callArgs = @("$root\vr\run_vr_task.py", "--task-number", "$TaskNumber", "--robot", $Robot) + $sourceArgs
        if ($Headless) { $callArgs += "--headless" }
        if ($Force) { $callArgs += "--force" }
        & $Python @callArgs
    }
    "all" {
        $callArgs = @("$root\vr\run_vr_all.py", "--robots") + $Robots + $sourceArgs
        if ($Tasks) { $callArgs += @("--tasks", $Tasks) }
        if ($Headless) { $callArgs += "--headless" }
        if ($Force) { $callArgs += "--force" }
        & $Python @callArgs
    }
}
exit $LASTEXITCODE
