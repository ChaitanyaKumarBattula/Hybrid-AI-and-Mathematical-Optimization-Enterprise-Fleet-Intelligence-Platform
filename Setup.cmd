@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    py -3.12 -m venv .venv
    if errorlevel 1 goto fail
)
call ".venv\Scripts\activate.bat"
if errorlevel 1 goto fail
python -c "import sys; assert sys.version_info[:2]==(3,12), 'Python 3.12 required'"
if errorlevel 1 goto fail
python.exe -m pip install --upgrade pip
if errorlevel 1 goto fail
python -m pip install -r requirements.txt
if errorlevel 1 goto fail
python -m pip check
if errorlevel 1 goto fail
python -c "import numpy,pandas,scipy,sklearn,joblib,xgboost,catboost,lightgbm,statsmodels,fastapi,uvicorn,jinja2,pydantic; from WEB_APP.models import verify_artifact; [verify_artifact(n) for n in range(1,23)]"
if errorlevel 1 goto fail
echo [GREEN] SETUP COMPLETED SUCCESSFULLY
pause
exit /b 0
:fail
echo [RED] SETUP FAILED - inspect the output above.
pause
exit /b 1
