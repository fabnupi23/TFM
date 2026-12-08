@echo off
cd /d "%~dp0"
echo ========================================
echo  TFM IoT MVP - Inicio completo
echo ========================================
echo.
echo Iniciando API en nueva ventana...
start "TFM IoT API" cmd /c "call .venv\Scripts\activate.bat && python -m uvicorn iot_anomaly.api.main:app --host 127.0.0.1 --port 8000"

echo Esperando 5 segundos para que la API inicie...
ping -n 6 127.0.0.1 >nul

echo Iniciando dashboard...
start "TFM IoT Dashboard" cmd /c "call .venv\Scripts\activate.bat && python -m streamlit run dashboard/app.py"

echo.
echo API:      http://127.0.0.1:8000
echo Swagger:  http://127.0.0.1:8000/docs
echo Dashboard: http://127.0.0.1:8501
echo.
echo Cierra las ventanas para detener los servicios.
exit /b 0
