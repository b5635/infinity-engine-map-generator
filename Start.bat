@echo off
setlocal EnableExtensions
title InfinityEngineMapGenerator

rem ============================================================================
rem  InfinityEngineMapGenerator - one-click entry point.
rem
rem  Double-click this file. It sets everything up automatically the first
rem  time (creating its own Python environment, downloading dependencies) and
rem  starts the application. No Python installation, no terminal commands and
rem  no administrator rights are needed.
rem
rem  To watch the setup process, run it from a terminal with:  Start.bat --debug
rem ============================================================================

cd /d "%~dp0"

rem --- Relaunch hidden so no console window appears during normal use -------
if /i "%~1"=="--hidden-run" goto :child
if /i "%~1"=="--debug" goto :debug_visible

powershell -NoProfile -ExecutionPolicy Bypass -Command ^
  "Start-Process -FilePath '%~f0' -ArgumentList '--hidden-run' -WindowStyle Hidden -WorkingDirectory '%~dp0'"
exit /b

rem --- Debug mode: keep the console visible ----------------------------------
:debug_visible
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\bootstrap.ps1" %2 %3 %4 %5
echo.
if errorlevel 1 (
  echo Setup or launch failed. See logs\setup.log for details.
  pause
)
exit /b

rem --- Child process (hidden): run the bootstrap ------------------------------
:child
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\bootstrap.ps1"
exit /b