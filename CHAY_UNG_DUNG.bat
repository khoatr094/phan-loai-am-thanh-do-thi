@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
 echo Hay cai thu vien theo HUONG_DAN.txt truoc.
 pause
 exit /b 1
)
".venv\Scripts\python.exe" app.py
pause
