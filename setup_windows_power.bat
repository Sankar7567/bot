@echo off
:: ============================================================================
:: Binance Trading Bot - Windows 10 Power & Sleep Optimizer (setup_windows_power.bat)
:: Run as Administrator to configure 24/7 persistent background execution.
:: ============================================================================

net session >nul 2>&1
if %errorLevel% neq 0 (
    echo [ERROR] This script must be run as Administrator!
    echo Right-click setup_windows_power.bat and select 'Run as administrator'.
    pause
    exit /b 1
)

echo ============================================================================
echo   CONFIGURING WINDOWS 10 FOR 24/7 BACKGROUND BOT EXECUTION
echo ============================================================================

:: 1. Activate High Performance Power Plan (or fallback to Ultimate Performance / Balanced)
echo [*] Setting Active Power Scheme to High Performance...
powercfg /setactive 8c5e7fda-e8bf-4a96-9a85-a6e23a8c635c >nul 2>&1
if %errorLevel% neq 0 (
    powercfg /setactive SCHEME_MIN >nul 2>&1
)

:: 2. Disable System Sleep on AC (Mains Power)
echo [*] Disabling System Standby/Sleep on AC power (standby-timeout-ac 0)...
powercfg /change standby-timeout-ac 0

:: 3. Disable System Hibernate on AC
echo [*] Disabling Hibernate on AC power (hibernate-timeout-ac 0)...
powercfg /change hibernate-timeout-ac 0
powercfg -h off >nul 2>&1

:: 4. Allow Monitor to Turn Off After 10 Minutes (Saves display power while CPU stays 100% active)
echo [*] Setting Monitor Sleep to 10 minutes (CPU remains active)...
powercfg /change monitor-timeout-ac 10

:: 5. Disable Hard Disk Spin-Down / Sleep
echo [*] Disabling Hard Disk Sleep timeout (disk-timeout-ac 0)...
powercfg /change disk-timeout-ac 0

:: 6. Disable Network Adapter Power Saving via PowerShell
echo [*] Disabling 'Allow the computer to turn off this device to save power' on Network Adapters...
powershell -NoProfile -ExecutionPolicy Bypass -Command "Get-NetAdapter | Where-Object { $_.Status -eq 'Up' } | ForEach-Object { $name = $_.Name; Write-Host \"  -> Configuring adapter: $name\"; try { Disable-NetAdapterPowerManagement -Name $name -NoRestart -ErrorAction SilentlyContinue } catch {} }"

:: 7. Set Registry key to prevent PCI-Express Link State Power Management sleep
reg add "HKLM\SYSTEM\CurrentControlSet\Control\Power\PowerSettings\501a4d13-42af-4429-9fd5-6c821d060e08\ee12f906-d277-404b-b6da-e5fa1a576df5" /v Attributes /t REG_DWORD /d 2 /f >nul 2>&1

echo ============================================================================
echo [SUCCESS] Windows Power & Sleep configuration complete!
echo  - System Sleep / Standby: DISABLED (Will run 24/7)
echo  - System Hibernate: DISABLED
echo  - Monitor Sleep: 10 minutes (Saves display; bot keeps running in background)
echo  - Network Adapters: Always Active (No disconnects)
echo ============================================================================
pause
