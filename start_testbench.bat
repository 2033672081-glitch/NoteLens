@echo off
cd /d "%~dp0"
set PYTHONUTF8=1
set "PYTHONPATH=%~dp0.;%~dp0vendor\copisteria\src"
echo Starting NoteLens at http://127.0.0.1:8000 ...
start "" /b cmd /c "timeout /t 2 /nobreak >nul & start http://127.0.0.1:8000"
"%~dp0runtime\python\python.exe" -X utf8 -m uvicorn app.server:app --host 127.0.0.1 --port 8000
if errorlevel 1 pause
