@echo off
cd /d "%~dp0"
echo ========================================
echo  TFM IoT MVP - Configuracion del proyecto
echo ========================================
echo.

python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo ERROR: Python no encontrado. Instala Python 3.11 e intenta de nuevo.
    exit /b 1
)

if not exist ".venv\" (
    echo Creando entorno virtual...
    python -m venv .venv
    if %errorlevel% neq 0 (
        echo ERROR: No se pudo crear el entorno virtual.
        exit /b 1
    )
)

echo Activando entorno virtual...
call .venv\Scripts\activate.bat

echo Actualizando pip...
python -m pip install --upgrade pip setuptools wheel >nul 2>&1

echo Instalando dependencias...
pip install -e ".[dashboard,dev]"
if %errorlevel% neq 0 (
    echo ERROR: Fallo al instalar dependencias.
    exit /b 1
)

echo.
echo Verificando entorno...
python -m scripts.check_environment
if %errorlevel% neq 0 (
    echo ERROR: Verificacion de entorno fallida.
    exit /b 1
)

echo.
echo ========================================
echo  Configuracion completada exitosamente
echo ========================================
echo.
echo Pasos siguientes:
echo   call generate_data.bat    - Generar datos sinteticos
echo   call train_models.bat     - Entrenar modelos
echo   call run_api.bat          - Iniciar API
echo   call run_dashboard.bat    - Iniciar dashboard
echo   call run_tests.bat        - Ejecutar pruebas
exit /b 0
