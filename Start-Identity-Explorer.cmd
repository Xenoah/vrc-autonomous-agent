@echo off
cd /d "%~dp0"
if exist "training-runs\agent-stop.flag" goto stopped
if exist "training-runs\autonomy-stop.flag" goto stopped
echo Private solo practice, owner present, clear floor, current HUD calibration.
echo [R] Resume stored identity map in this connection. [N] New map. [Q] Quit.
choice /C RNQ /M "Choose"
if errorlevel 3 exit /b
if errorlevel 2 (set "RESUME=") else (set "RESUME=--resume-latest")
echo Switch focus to VRChat within 5 seconds.
timeout /t 5 /nobreak >nul
"%USERPROFILE%\vrc-private-captions\.venv\Scripts\python.exe" -B -X utf8 identity_nav.py --world "Black Cat private practice" --seconds 120 --steps 30 --teacher-cleared-square --muse-released --private-solo --owner-present --gameplay-visible --clear-floor --manual-stop-ready %RESUME%
pause
exit /b
:stopped
echo Stop latch is set. Review state before starting.
pause
