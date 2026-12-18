@echo off
setlocal EnableExtensions DisableDelayedExpansion
REM Fleet Intelligence - central entry point. Individual phase runners retain ESC prompts.
REM Phase 7 is the read-only consolidated regression; no live AWS deployment menu exists.
cd /d "%~dp0"
:menu
color 07
cls
echo ================================================================
echo FLEET INTELLIGENCE - CLOUD VALIDATION
echo ================================================================
echo 1  Environment Setup
echo 2  Terraform Foundation (accepted V3)
echo 3  AWS Networking
echo 4  Compute and Containers
echo 5  Storage and Databases
echo 6  Security and Monitoring
echo 7  Integrated Infrastructure Validation (all 53 tests)
echo 8  Open evidence folder
echo 0  Exit
echo ================================================================
choice /c 123456780 /n /m "Select option: "
if errorlevel 9 exit /b 0
if errorlevel 8 goto evidence
if errorlevel 7 (set "RUNNER=Phase_07_Integrated_Infrastructure_Validation.cmd" & goto launch)
if errorlevel 6 (set "RUNNER=Phase_06_Security_and_Monitoring.cmd" & goto launch)
if errorlevel 5 (set "RUNNER=Phase_05_Storage_and_Databases.cmd" & goto launch)
if errorlevel 4 (set "RUNNER=Phase_04_Compute_and_Containers.cmd" & goto launch)
if errorlevel 3 (set "RUNNER=Phase_03_AWS_Networking.cmd" & goto launch)
if errorlevel 2 (set "RUNNER=Phase_02_Terraform_Foundation_V3.cmd" & goto launch)
if errorlevel 1 (set "RUNNER=Phase_01_Environment_Setup.cmd" & goto launch)
goto menu
:launch
if not exist "%~dp0%RUNNER%" (
    echo RED - Missing runner: %RUNNER%
    pause
    goto menu
)
call "%~dp0%RUNNER%"
if errorlevel 1 (
    echo RED - Selected runner returned a nonzero status.
    pause
)
goto menu
:evidence
if exist "%~dp0CLOUD_ENGINEERING\EVIDENCE\" (
    explorer "%~dp0CLOUD_ENGINEERING\EVIDENCE"
) else (
    echo Evidence folder does not exist yet.
    pause
)
goto menu
