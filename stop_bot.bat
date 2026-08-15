@echo off
:: ============================================================================
:: Binance Trading Bot - Windows Stop Helper (stop_bot.bat)
:: Terminates running pythonw/python instances executing main.py
:: ============================================================================

echo [*] Stopping Binance Trading Bot background processes...

powershell -NoProfile -Command "Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -like '*main.py*' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force; Write-Host \"[+] Stopped Process ID: $($_.ProcessId)\" }"

echo.
echo [DONE] Any running bot processes have been terminated.
pause
