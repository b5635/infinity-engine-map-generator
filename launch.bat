@echo off
setlocal EnableExtensions
title InfinityEngineMapGenerator

rem ============================================================================
rem  InfinityEngineMapGenerator - launcher with a visible window.
rem
rem  Behaves like Start.bat but keeps the console visible, which is useful
rem  when you want to watch setup messages or troubleshoot a launch problem.
rem ============================================================================

cd /d "%~dp0"

powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\bootstrap.ps1" %*

if errorlevel 1 (
  echo.
  echo  Something went wrong. See logs\setup.log for details.
  echo.
  pause
)
exit /b