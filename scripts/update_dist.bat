@echo off
rem Rebuild koewa.exe and swap it into dist\, then restart it (keeps the previous koewa.log).
rem Double-click this file, or run it from a terminal. The app may stay open while it builds.
setlocal
call "%~dp0build_release.bat" -Restart %*
set "RC=%ERRORLEVEL%"
rem Keep the window open on failure when started by double-click
if not "%RC%"=="0" pause
exit /b %RC%
