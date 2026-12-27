@echo off
cd /d "%~dp0"
"%USERPROFILE%\vrc-private-captions\.venv\Scripts\python.exe" -B -X utf8 agent_supervisor.py check --save
"%USERPROFILE%\vrc-private-captions\.venv\Scripts\python.exe" -B -X utf8 agent_supervisor.py plan
pause
