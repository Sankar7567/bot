@echo off
:: ============================================================================
:: Binance Trading Bot - Windows Background Start Helper (start_bot.bat)
:: ============================================================================

cd /d "%~dp0"
chcp 65001 >nul
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8

echo [*] Launching Binance Trading Bot in background...
cscript //nologo run_background.vbs

timeout /t 2 /nobreak >nul
echo.
echo [SUCCESS] Bot launched in background!
echo - Console Window: HIDDEN
echo - Log File: %~dp0bot.log
echo - State File: %~dp0state.json
echo.
echo To monitor logs in real-time, open PowerShell and run:
echo   Get-Content bot.log -Wait -Tail 30
echo.
echo To stop the bot, run stop_bot.bat
echo ============================================================================
pause
