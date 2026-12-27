@echo off
cd /d "%~dp0"
echo Read-only overlay; no game input. Confirm Muse has finished and the private solo instance is supervised.
choice /C YN /M "Desktop released and private owner present? Start 30-second overlay"
if errorlevel 2 exit /b 0
"%USERPROFILE%\vrc-private-captions\.venv\Scripts\python.exe" -B -X utf8 overlay_session.py --fast-detector --seconds 30 --atlas-world "VRChat Home - continuous visual survey" --muse-released --private-solo --owner-present
rem Intentionally no auto-start or automatic rearm.
pause
