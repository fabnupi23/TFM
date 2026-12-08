# AGENTS.md - Instrucciones para OpenCode

## Comandos de verificación
- Pruebas: `python -m pytest -v`
- Compilación: `python -m compileall .`
- Smoke test: `python -m scripts.smoke_test`
- Exportar: `python -m scripts.export_report_materials`
- Entrenar todo: `python -m training.train_all`
- Generar datos: `python -m scripts.generate_sensor_data && python -m scripts.generate_thermal_data`
- Iniciar API: `uvicorn api.main:app --host 127.0.0.1 --port 8000`
- Iniciar dashboard: `streamlit run dashboard/app.py`
- Generar diagrama: `python -m scripts.generate_architecture_diagram`
