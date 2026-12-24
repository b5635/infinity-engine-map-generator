@echo off
setlocal EnableExtensions
title InfinityEngineMapGenerator - Setup / Repair

rem ============================================================================
rem  InfinityEngineMapGenerator - setup and repair.
rem
rem  (Re)installs the application environment and dependencies, verifies the
rem  inference runtime, then starts the application. Use this when something
rem  seems wrong: it repairs missing or damaged dependencies without touching
rem  your downloaded model or generated maps.
rem ============================================================================

cd /d "%~dp0"
echo.
echo  InfinityEngineMapGenerator - setup / repair
echo  --------------------------------------------
echo.

powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\bootstrap.ps1" -Force

echo.
if errorlevel 1 (
  echo.
  echo  Setup failed. The message above explains what happened.
  echo  Detailed log: logs\setup.log
  echo.
  pause
  exit /b 1
)

echo.
echo  Setup complete. The application should now be starting.
echo  You can close this window.
timeout /t 6 >nul
exit /b 0