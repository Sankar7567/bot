# Windows 10 Background Service & 24/7 Power Configuration Guide

This guide details how to run the Python Trading Bot continuously in the background on Windows 10 with **zero console window**, automatic startup on reboot, crash recovery, and continuous 24/7 power settings.

---

## 🛠️ Quick Start Script Index

| Script | Purpose |
| :--- | :--- |
| `setup_windows_power.bat` | Automated administrator script to disable sleep/hibernate and optimize network power settings. |
| `setup_nssm_service.bat` | Native Windows Service installer (auto-start on boot, auto-restart on crash). |
| `run_background.vbs` | Headless VBScript runner (executes `pythonw.exe main.py` completely hidden). |
| `start_bot.bat` | Double-click launcher to start background runner with output piped to `bot.log`. |
| `stop_bot.bat` | Double-click script to safely terminate running bot background processes. |
| `status_bot.bat` | Checks bot process status and displays wallet balance from `state.json` and recent logs. |

---

## 🚀 Option 1: Native Windows Service via NSSM (Recommended for 24/7 Production)

Using **NSSM (Non-Sucking Service Manager)** runs the bot as a true Windows Service that:
- Runs in the background without needing a user logged in.
- Automatically starts when Windows boots.
- Automatically restarts if the Python script or network crashes.
- Rotates logs (`bot.log`) automatically.

### Automated Setup (Single-Click)
1. Right-click **`setup_nssm_service.bat`** and select **Run as administrator**.
2. Press `1` to install and start the `BinanceTradingBot` service.

### Manual Commands (Command Prompt as Administrator)
```cmd
:: 1. Install NSSM via winget (or download from https://nssm.cc/download)
winget install -e --id NSSM.NSSM

:: 2. Register Service with python and main.py
nssm install BinanceTradingBot "C:\path\to\python.exe" "main.py"

:: 3. Configure Working Directory and Output Logs
nssm set BinanceTradingBot AppDirectory "C:\path\to\bot"
nssm set BinanceTradingBot AppStdout "C:\path\to\bot\bot.log"
nssm set BinanceTradingBot AppStderr "C:\path\to\bot\bot.log"

:: 4. Configure Auto-Restart & Log Rotation
nssm set BinanceTradingBot AppRestartDelay 5000
nssm set BinanceTradingBot AppRotateFiles 1
nssm set BinanceTradingBot AppRotateBytes 10485760
nssm set BinanceTradingBot Start SERVICE_AUTO_START

:: 5. Start Service
nssm start BinanceTradingBot
```

### Useful NSSM Service Commands
```cmd
nssm status BinanceTradingBot     :: Check status (SERVICE_RUNNING)
nssm stop BinanceTradingBot       :: Stop service
nssm restart BinanceTradingBot    :: Restart service
nssm remove BinanceTradingBot     :: Uninstall service
```

---

## 🪟 Option 2: Headless `pythonw.exe` & VBScript Background Runner

If you do not have administrative rights or do not want to install NSSM, you can use the built-in headless `pythonw.exe` runner.

### How to Run:
1. Double-click **`start_bot.bat`** (or run `cscript //nologo run_background.vbs`).
2. The bot runs silently in the background with **no Command Prompt window visible**.
3. All output, trades, and 10-minute balance heartbeats are recorded in `bot.log`.
4. Double-click **`status_bot.bat`** to view running status and wallet balance.
5. Double-click **`stop_bot.bat`** to stop the background bot.

---

## ⚡ Windows 10 Power & Sleep Configuration (24/7 Persistent Operation)

To prevent Windows from sleeping, suspending CPU execution, or turning off network adapters when unattended:

### Automated Setup:
Right-click **`setup_windows_power.bat`** and select **Run as administrator**.

### Manual `powercfg` Commands (Run in Admin CMD/PowerShell):

```cmd
:: 1. Disable System Sleep on AC (Mains Power)
powercfg /change standby-timeout-ac 0

:: 2. Disable System Hibernate on AC
powercfg /change hibernate-timeout-ac 0
powercfg -h off

:: 3. Allow Monitor to Turn Off After 10 Minutes (CPU stays 100% active while screen saves power)
powercfg /change monitor-timeout-ac 10

:: 4. Disable Hard Disk Sleep
powercfg /change disk-timeout-ac 0

:: 5. Set High Performance Power Scheme
powercfg /setactive 8c5e7fda-e8bf-4a96-9a85-a6e23a8c635c
```

### Network Adapter Power Management (Prevent Network Drops)
Windows by default turns off network adapters to save power when idle. To disable this:

#### PowerShell Command (Run as Admin):
```powershell
Get-NetAdapter | Where-Object { $_.Status -eq 'Up' } | ForEach-Object {
    Disable-NetAdapterPowerManagement -Name $_.Name -NoRestart -ErrorAction SilentlyContinue
}
```

#### GUI Method:
1. Press `Win + X` -> Open **Device Manager**.
2. Expand **Network adapters**.
3. Right-click your active Ethernet/Wi-Fi adapter -> **Properties**.
4. Go to the **Power Management** tab.
5. **Uncheck** *"Allow the computer to turn off this device to save power"*.
6. Click **OK**.

---

## 📊 Live Log & State Monitoring

To monitor the bot and watch 10-minute balance heartbeats in real time:

### PowerShell Live Streaming:
```powershell
Get-Content bot.log -Wait -Tail 30
```

### View Persistent Wallet State (`state.json`):
```powershell
Get-Content state.json | ConvertFrom-Json | Format-List
```
