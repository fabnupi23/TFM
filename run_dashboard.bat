@echo off
cd /d "%~dp0"
echo Iniciando dashboard en http://127.0.0.1:8501
call .venv\Scripts\activate.bat
python -m streamlit run dashboard/app.py
if %errorlevel% neq 0 (
    pause
    exit /b 1
)
