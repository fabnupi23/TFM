@echo off
cd /d "%~dp0"
echo Ejecutando pruebas...
call .venv\Scripts\activate.bat
python -m pytest -v
if %errorlevel% neq 0 (
    pause
    exit /b 1
)
pause
exit /b 0
