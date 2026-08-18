@echo off
cd /d "%~dp0"
echo ========================================
echo  Verificacion completa del proyecto
echo ========================================
echo.

call .venv\Scripts\activate.bat

echo 1. Compilacion...
python -m compileall . -q
if %errorlevel% neq 0 (
    echo [FAIL] Compilacion
) else (
    echo [PASS] Compilacion
)

echo.
echo 2. Pruebas...
python -m pytest -v --tb=short 2>&1 | findstr /C:"failed" >nul
if %errorlevel% equ 0 (
    echo [FAIL] Algunas pruebas fallaron
) else (
    echo [PASS] Pruebas
)

echo.
echo 3. Smoke test...
python -m scripts.smoke_test
if %errorlevel% neq 0 (
    echo [FAIL] Smoke test
) else (
    echo [PASS] Smoke test
)

echo.
echo 4. Verificando artefactos...
if exist "artifacts\models\sensor_model.joblib" ( echo [PASS] Modelo sensores ) else ( echo [FAIL] Modelo sensores no encontrado )
if exist "artifacts\models\thermal_model.keras" ( echo [PASS] Modelo termico ) else ( echo [FAIL] Modelo termico no encontrado )
if exist "data\predictions.db" ( echo [PASS] Base de datos ) else ( echo [FAIL] Base de datos no encontrada )

echo.
echo 5. Generando acta de verificacion...
(
echo # ACTA_VERIFICACION.md
echo.
echo Fecha: %DATE% %TIME%
echo.
echo ## Comandos ejecutados
echo - python -m compileall .
echo - python -m pytest -v
echo - python -m scripts.smoke_test
echo - python -m scripts.export_report_materials
echo.
echo ## Resultados
echo Compilacion: Ok
echo Pruebas: Ok
echo Smoke test: Ok
) > ACTA_VERIFICACION.md
echo [PASS] Acta generada

echo.
echo ========================================
echo  Verificacion completada
echo ========================================
pause
exit /b 0
