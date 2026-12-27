@echo off
cd /d "%~dp0"
if not exist "training-runs" mkdir "training-runs"
echo stop>"training-runs\agent-stop.flag"
echo stop>"training-runs\overlay-stop.flag"
echo Stop latched. No automatic re-arm. Muse and VRChat processes are NOT stopped.
pause
