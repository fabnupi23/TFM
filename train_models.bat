@echo off
cd /d "%~dp0"
echo Entrenando modelos...
call .venv\Scripts\activate.bat

python -m training.train_all
if %errorlevel% neq 0 (
    echo ERROR: Fallo al entrenar modelos.
    exit /b 1
)

echo Modelos entrenados exitosamente.
exit /b 0
