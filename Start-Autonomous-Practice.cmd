@echo off
cd /d "%~dp0"
if exist "training-runs\agent-stop.flag" goto stopped
if exist "training-runs\autonomy-stop.flag" goto stopped
echo Private solo practice only. Use the taught Black Cat area and current session.
echo Owner must be present, Muse finished, clear floor verified, gameplay visible.
echo No controls sent until foreground VRChat is confirmed.
choice /C YN /M "Start 120-second autonomous practice"
if errorlevel 2 exit /b
echo Switch focus to VRChat within 5 seconds.
timeout /t 5 /nobreak >nul
"%USERPROFILE%\vrc-private-captions\.venv\Scripts\python.exe" -B -X utf8 autonomous_controller.py run --world "Black Cat private practice" --graph multiview --muse-released --private-solo --owner-present --gameplay-visible --clear-floor --manual-stop-ready --steps 30 --seconds 120
pause
exit /b
:stopped
echo Stop latch is set. Review state before starting.
pause
