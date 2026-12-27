@echo off
cd /d "%~dp0"
if not exist "training-runs" mkdir "training-runs"
echo stop>"training-runs\autonomy-stop.flag"
echo Autonomy stopped. Overlay and game remain running.
pause
