@echo off
setlocal
cd /d "%~dp0"
title Fleet Intelligence - AWS deployment
py -3.12 cloud_deploy.py %*
if errorlevel 1 (
    color 0C
    echo RED - AWS operation stopped. Review the summary and retain state.
    exit /b 1
)
color 0A
echo GREEN - Requested operation completed. See evidence summary for scope.
exit /b 0
