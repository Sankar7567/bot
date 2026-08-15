@echo off
:: ============================================================================
:: Binance Trading Bot - NSSM Windows Service Installer (setup_nssm_service.bat)
:: Run as Administrator to install, configure, start, or remove Windows Service.
:: ============================================================================

set SERVICE_NAME=BinanceTradingBot
set SCRIPT_DIR=%~dp0
:: Strip trailing backslash
set SCRIPT_DIR=%SCRIPT_DIR:~0,-1%
set LOG_FILE=%SCRIPT_DIR%\bot.log

net session >nul 2>&1
if %errorLevel% neq 0 (
    echo [ERROR] This script must be run as Administrator!
    echo Right-click setup_nssm_service.bat and select 'Run as administrator'.
    pause
    exit /b 1
)

:: Locate NSSM
where nssm >nul 2>&1
if %errorLevel% neq 0 (
    if exist "%SCRIPT_DIR%\nssm.exe" (
        set NSSM_EXE="%SCRIPT_DIR%\nssm.exe"
    ) else if exist "C:\tools\nssm\win64\nssm.exe" (
        set NSSM_EXE="C:\tools\nssm\win64\nssm.exe"
    ) else (
        echo [NOTICE] NSSM (Non-Sucking Service Manager) is not detected in PATH.
        echo Attempting to install via winget / chocolatey...
        winget install -e --id NSSM.NSSM >nul 2>&1
        where nssm >nul 2>&1
        if %errorLevel% neq 0 (
            echo.
            echo [MANUAL DOWNLOAD REQUIRED]
            echo 1. Download NSSM from: https://nssm.cc/download
            echo 2. Extract 'nssm.exe' (win64 version) into this bot directory (%SCRIPT_DIR%)
            echo 3. Re-run this script!
            echo.
            pause
            exit /b 1
        )
        set NSSM_EXE=nssm
    )
) else (
    set NSSM_EXE=nssm
)

:: Locate Python executable
for /f "delims=" %%I in ('where python') do (
    set PYTHON_EXE=%%I
    goto :found_python
)
:found_python
if "%PYTHON_EXE%"=="" (
    echo [ERROR] python.exe not found in PATH!
    pause
    exit /b 1
)

echo ============================================================================
echo   NSSM WINDOWS SERVICE SETUP: %SERVICE_NAME%
echo ============================================================================
echo Bot Directory: %SCRIPT_DIR%
echo Python Path:   %PYTHON_EXE%
echo Log Path:      %LOG_FILE%
echo.

echo Choose an action:
echo  1) Install and Start Windows Service (%SERVICE_NAME%)
echo  2) Start Existing Service
echo  3) Stop Service
echo  4) Restart Service
echo  5) Check Service Status
echo  6) Uninstall / Remove Service
echo.
set /p ACTION="Enter choice (1-6): "

if "%ACTION%"=="1" goto :install_service
if "%ACTION%"=="2" goto :start_service
if "%ACTION%"=="3" goto :stop_service
if "%ACTION%"=="4" goto :restart_service
if "%ACTION%"=="5" goto :status_service
if "%ACTION%"=="6" goto :remove_service
goto :eof

:install_service
echo [*] Installing service '%SERVICE_NAME%'...
%NSSM_EXE% install %SERVICE_NAME% "%PYTHON_EXE%" main.py
%NSSM_EXE% set %SERVICE_NAME% AppDirectory "%SCRIPT_DIR%"
%NSSM_EXE% set %SERVICE_NAME% AppStdout "%LOG_FILE%"
%NSSM_EXE% set %SERVICE_NAME% AppStderr "%LOG_FILE%"
%NSSM_EXE% set %SERVICE_NAME% AppRotateFiles 1
%NSSM_EXE% set %SERVICE_NAME% AppRotateBytes 10485760
%NSSM_EXE% set %SERVICE_NAME% AppRestartDelay 5000
%NSSM_EXE% set %SERVICE_NAME% AppEnvironmentExtra PYTHONUTF8=1 PYTHONIOENCODING=utf-8
%NSSM_EXE% set %SERVICE_NAME% Start SERVICE_AUTO_START
%NSSM_EXE% set %SERVICE_NAME% Description "Binance Futures 30m/3m Trend Scalping Bot with Persistent State"
%NSSM_EXE% start %SERVICE_NAME%
echo.
echo [SUCCESS] '%SERVICE_NAME%' installed and started!
echo It will now run in the background, auto-start on Windows boot, and log to:
echo %LOG_FILE%
pause
goto :eof

:start_service
%NSSM_EXE% start %SERVICE_NAME%
pause
goto :eof

:stop_service
%NSSM_EXE% stop %SERVICE_NAME%
pause
goto :eof

:restart_service
%NSSM_EXE% restart %SERVICE_NAME%
pause
goto :eof

:status_service
%NSSM_EXE% status %SERVICE_NAME%
sc query %SERVICE_NAME%
pause
goto :eof

:remove_service
%NSSM_EXE% stop %SERVICE_NAME% >nul 2>&1
%NSSM_EXE% remove %SERVICE_NAME% confirm
echo [SUCCESS] Service removed.
pause
goto :eof
