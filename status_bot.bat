@echo off
:: ============================================================================
:: Binance Trading Bot - Status & Log Viewer (status_bot.bat)
:: ============================================================================

cd /d "%~dp0"
chcp 65001 >nul
echo ============================================================================
echo   BINANCE TRADING BOT - PROCESS & WALLET STATUS
echo ============================================================================

powershell -NoProfile -Command ^
  "$proc = Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -like '*main.py*' };" ^
  "if ($proc) { Write-Host '[STATUS] Active / Running (PID: ' $proc.ProcessId ')' -ForegroundColor Green } else { Write-Host '[STATUS] Not Running' -ForegroundColor Red }"

echo.
if exist state.json (
    echo [*] Current Persistent State (state.json):
    powershell -NoProfile -Command "Get-Content state.json | ConvertFrom-Json | Select-Object virtual_balance, cumulative_realized_pnl, total_trades, win_rate, roi_pct, last_updated | Format-List"
)

echo.
echo [*] Recent 15 Lines from bot.log:
echo ----------------------------------------------------------------------------
if exist bot.log (
    powershell -NoProfile -Command "Get-Content bot.log -Tail 15"
) else (
    echo (No bot.log file found yet)
)
echo ----------------------------------------------------------------------------
echo.
pause
