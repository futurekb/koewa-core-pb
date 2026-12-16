@echo off
rem Set up koewa-core from scratch (models, voice, config, build, smoke test).
rem Thin wrapper around scripts\setup.ps1. All arguments are passed through.
rem Example: scripts\setup.bat -VoiceWav C:\path\to\myvoice.wav
setlocal
set "SCRIPT=%~dp0setup.ps1"
powershell -NoProfile -ExecutionPolicy Bypass -File "%SCRIPT%" %*
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" echo setup failed with exit code %RC%
exit /b %RC%
