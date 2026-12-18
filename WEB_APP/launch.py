"""Windows daily launcher. No pip, no model training."""
import ctypes, json, os, shutil, subprocess, sys, time, urllib.request, webbrowser
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];URL='http://127.0.0.1:8000';LOG=ROOT/'LOGS'/'web_server.log'
def ready():
 try:
  with urllib.request.urlopen(URL+'/health',timeout=1) as r:return json.load(r).get('service')=='fleet-intelligence-v24'
 except Exception:return False
def chrome():
 candidates=[shutil.which('chrome'),*(str(Path(os.environ.get(k,''))/'Google/Chrome/Application/chrome.exe') for k in ('PROGRAMFILES','PROGRAMFILES(X86)','LOCALAPPDATA') if os.environ.get(k))]
 return next((x for x in candidates if x and Path(x).is_file()),None)
def main():
 if sys.platform!='win32':print('Use python -m uvicorn WEB_APP.main:app --host 127.0.0.1 --port 8000 on this platform.');return 1
 if not ready():
  LOG.parent.mkdir(exist_ok=True)
  with LOG.open('ab') as log:
   proc=subprocess.Popen([sys.executable,'-m','uvicorn','WEB_APP.main:app','--host','127.0.0.1','--port','8000'],cwd=ROOT,stdout=log,stderr=log,creationflags=subprocess.CREATE_NO_WINDOW)
  for _ in range(80):
   if ready():break
   if proc.poll() is not None:print('Server exited; check log or port 8000.');return 1
   time.sleep(.25)
  else:proc.terminate();print('Server readiness timeout.');return 1
 path=chrome()
 if not path:print('Google Chrome not found; open '+URL+' manually.');return 1
 subprocess.Popen([path,URL]);print('[GREEN] APPLICATION STARTED SUCCESSFULLY');hwnd=ctypes.windll.kernel32.GetConsoleWindow()
 if hwnd:ctypes.windll.user32.ShowWindow(hwnd,6)
 return 0
if __name__=='__main__':raise SystemExit(main())
