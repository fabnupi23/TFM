@echo off
cd /d "%~dp0"
echo Generando datos sinteticos...
call .venv\Scripts\activate.bat

python -m scripts.generate_sensor_data
if %errorlevel% neq 0 (
    echo ERROR: Fallo al generar datos de sensores.
    exit /b 1
)

python -m scripts.generate_thermal_data
if %errorlevel% neq 0 (
    echo ERROR: Fallo al generar datos termicos.
    exit /b 1
)

echo Datos generados exitosamente.
exit /b 0
