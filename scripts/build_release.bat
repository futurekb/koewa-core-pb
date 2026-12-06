@echo off
rem Build koewa.exe (CUDA + cuDNN) and collect the distribution files into dist\.
rem Thin wrapper around scripts\build_release.ps1. All arguments are passed through.
rem Example: scripts\build_release.bat -CudnnPath "C:\Program Files\NVIDIA\CUDNN\v9.21"
setlocal
set "SCRIPT=%~dp0build_release.ps1"
powershell -NoProfile -ExecutionPolicy Bypass -File "%SCRIPT%" %*
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" echo build_release failed with exit code %RC%
exit /b %RC%
