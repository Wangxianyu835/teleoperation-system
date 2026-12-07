@echo off
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0..\run_camera_task.ps1" -TaskNumber 16
echo.
pause
