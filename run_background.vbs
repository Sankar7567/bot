' ============================================================================
' Binance Trading Bot - Headless Windows Background Runner (run_background.vbs)
' Runs pythonw.exe main.py completely silently with zero console window.
' Redirects all stdout and stderr to bot.log
' ============================================================================

Set objFSO = CreateObject("Scripting.FileSystemObject")
Set objShell = CreateObject("WScript.Shell")

' Determine script directory
strScriptDir = objFSO.GetParentFolderName(WScript.ScriptFullName)
objShell.CurrentDirectory = strScriptDir

' Run via cmd wrapper with forced UTF-8 environment variables while hiding the console window (window style = 0)
strCommand = "cmd.exe /c set PYTHONUTF8=1 && set PYTHONIOENCODING=utf-8 && pythonw main.py >> bot.log 2>&1"
objShell.Run strCommand, 0, False

Set objShell = Nothing
Set objFSO = Nothing
