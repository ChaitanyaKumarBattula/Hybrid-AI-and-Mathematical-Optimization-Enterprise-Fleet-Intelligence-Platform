@echo off
setlocal
cd /d "%~dp0"
title FLEET INTELLIGENCE - FastAPI Server
if not exist ".venv\Scripts\python.exe" (
 echo [RED] Run Setup.cmd first.
 pause
 exit /b 1
)
call ".venv\Scripts\activate.bat"
if errorlevel 1 goto fail
".venv\Scripts\python.exe" -c "exec('import ctypes, socket, subprocess, threading, time, uvicorn\nfrom WEB_APP.launch import ready, chrome, URL\npath = chrome()\nif not path:\n    raise SystemExit(\'Google Chrome not found. Install Chrome and try again.\')\nwith socket.socket() as sock:\n    sock.settimeout(1)\n    if sock.connect_ex((\'127.0.0.1\', 8000)) == 0:\n        raise SystemExit(\'Port 8000 is already in use. Stop the existing server first.\')\ndef open_browser():\n    for _ in range(120):\n        if ready():\n            try:\n                subprocess.Popen([path, URL])\n                print(\'[GREEN] Browser launched. Restore this CMD and press Ctrl+C to stop the server.\', flush=True)\n                hwnd = ctypes.windll.kernel32.GetConsoleWindow()\n                if hwnd:\n                    ctypes.windll.user32.ShowWindow(hwnd, 6)\n            except Exception as exc:\n                print(\'Browser launch failed: \' + str(exc) + \'. Open \' + URL + \' manually.\', flush=True)\n            return\n        time.sleep(0.5)\n    print(\'Server readiness timeout. Check the console; press Ctrl+C to stop.\', flush=True)\nprint(\'Starting Fleet Intelligence. Press Ctrl+C to stop the server.\', flush=True)\nthreading.Thread(target=open_browser, daemon=True).start()\nuvicorn.run(\'WEB_APP.main:app\', host=\'127.0.0.1\', port=8000)\n')"
if errorlevel 1 goto fail
echo [GREEN] SERVER STOPPED
pause
exit /b 0
:fail
echo [RED] Application launch failed or was interrupted. See the messages above.
pause
exit /b 1
