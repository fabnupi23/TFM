@echo off
cd /d "%~dp0"
echo Iniciando API en http://127.0.0.1:8000
call .venv\Scripts\activate.bat
python -m uvicorn iot_anomaly.api.main:app --host 127.0.0.1 --port 8000
if %errorlevel% neq 0 (
    pause
    exit /b 1
)
