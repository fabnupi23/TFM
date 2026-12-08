"""Streamlit dashboard (Spanish UI, used in the thesis defence).

Run with: ``streamlit run dashboard/app.py``. It talks to the API at ``IOT_API_URL``.
"""

import base64
import io
import json

import pandas as pd
import requests
import streamlit as st
from PIL import Image

from iot_anomaly import __version__
from iot_anomaly.config import get_settings

st.set_page_config(page_title="TFM IoT - Detección de Anomalías", layout="wide")

settings = get_settings()
API_BASE = settings.api_url.rstrip("/")
TIMEOUT = 30  # seconds
FIGURES_DIR = settings.figures_dir
METRICS_DIR = settings.metrics_dir
SENSOR_FIELDS = ["temperature", "vibration", "pressure", "current", "rpm"]
EXAMPLES = {
    "normal": {
        "temperature": 70.5,
        "vibration": 1.2,
        "pressure": 100.2,
        "current": 5.1,
        "rpm": 1420.0,
    },
    "anomaly": {
        "temperature": 95.0,
        "vibration": 4.5,
        "pressure": 92.0,
        "current": 12.0,
        "rpm": 1700.0,
    },
}


def admin_headers():
    key = settings.api_key.get_secret_value() if settings.api_key else None
    return {"X-API-Key": key} if key else {}


def b64_image(data):
    return Image.open(io.BytesIO(base64.b64decode(data)))


def load_example(kind):
    for field, value in EXAMPLES[kind].items():
        st.session_state[f"s_{field}"] = value


if "api_available" not in st.session_state:
    st.session_state.api_available = False
    st.session_state.api_data = {}


def check_api():
    try:
        r = requests.get(f"{API_BASE}/health", timeout=3)
        if r.status_code == 200:
            st.session_state.api_available = True
            st.session_state.api_data = r.json()
            return True
    except requests.RequestException:
        pass  # API unreachable: reported in the sidebar
    st.session_state.api_available = False
    return False


st.sidebar.title("TFM IoT - Menú")
st.sidebar.markdown("---")

api_ok = check_api()
if api_ok:
    st.sidebar.success("API conectada")
else:
    st.sidebar.error("API no disponible")
    st.sidebar.info(
        "Para iniciar la API:\n"
        "```\nuvicorn iot_anomaly.api.main:app --port 8000\n```\n"
        "O con Docker:\n```\ndocker compose up\n```"
    )

menu = st.sidebar.radio(
    "Navegación",
    [
        "Inicio",
        "Sensores",
        "Imagen térmica",
        "Fusión multimodal",
        "Métricas",
        "Historial",
        "Arquitectura y limitaciones",
    ],
)

if menu == "Inicio":
    st.title("Detección de anomalías IoT")
    st.markdown("""
    **Prototipo académico** para el Trabajo Fin de Máster.

    ### Objetivo
    Detectar anomalías en equipos IoT mediante técnicas de Machine Learning
    y Data Engineering, usando datos de sensores numericos e imágenes térmicas.

    ### Tecnologías implementadas
    - `Python 3.11`, `scikit-learn`, `TensorFlow/Keras`
    - `FastAPI` (API REST), `Streamlit` (Dashboard)
    - `SQLite` (persistencia), `Pytest` (pruebas)

    ### ⚠️ Advertencia
    Todos los datos utilizados son **datos sintéticos controlados** generados
    específicamente para este prototipo académico. No representan mediciones
    de equipos industriales reales.
    """)

    if api_ok:
        col1, col2, col3 = st.columns(3)
        d = st.session_state.api_data
        col1.metric("Estado API", d.get("api_status", "unknown"))
        col2.metric("Modelo sensores", "Cargado" if d.get("sensor_model_loaded") else "No cargado")
        col3.metric("Modelo térmico", "Cargado" if d.get("thermal_model_loaded") else "No cargado")
    else:
        st.warning("API no disponible. Inicia la API para ver el estado de los modelos.")

elif menu == "Sensores":
    st.title("Predicción con sensores")

    tab1, tab2, tab3 = st.tabs(["Formulario manual", "Cargar CSV", "Visualización"])

    with tab1:
        st.subheader("Valores de sensores")
        col1, col2, col3 = st.columns(3)
        for field, value in EXAMPLES["normal"].items():
            st.session_state.setdefault(f"s_{field}", value)
        with col1:
            temp = st.number_input("Temperatura (°C)", 0.0, 200.0, key="s_temperature")
            vib = st.number_input("Vibración (mm/s)", 0.0, 50.0, key="s_vibration")
        with col2:
            pres = st.number_input("Presión (kPa)", 0.0, 200.0, key="s_pressure")
            curr = st.number_input("Corriente (A)", 0.0, 50.0, key="s_current")
        with col3:
            rpm = st.number_input("RPM", 0.0, 5000.0, key="s_rpm")

        col1b, col2b, col3b = st.columns(3)
        if col1b.button("Predecir"):
            if not api_ok:
                st.error("API no disponible")
            else:
                payload = {
                    "temperature": temp,
                    "vibration": vib,
                    "pressure": pres,
                    "current": curr,
                    "rpm": rpm,
                }
                r = requests.post(f"{API_BASE}/predict/sensor", json=payload, timeout=TIMEOUT)
                if r.status_code == 200:
                    result = r.json()
                    st.json(result)
                    score = result["sensor_score"]
                    if result["is_anomaly"]:
                        st.error(f"⚠️ ANOMALÍA DETECTADA (score: {score:.3f})")
                    else:
                        st.success(f"✅ Operación normal (score: {score:.3f})")
                else:
                    st.error(f"Error {r.status_code}: {r.text}")

        col2b.button("Ejemplo normal", on_click=load_example, args=("normal",))
        col3b.button("Ejemplo anómalo", on_click=load_example, args=("anomaly",))

    with tab2:
        st.subheader("Carga de CSV")
        uploaded = st.file_uploader("Selecciona un CSV", type="csv")
        if uploaded is not None:
            df_csv = pd.read_csv(uploaded)
            st.dataframe(df_csv.head())
            if st.button("Predecir desde CSV"):
                if not api_ok:
                    st.error("API no disponible")
                else:
                    results = []
                    for _, row in df_csv.iterrows():
                        payload = {c: float(row[c]) for c in SENSOR_FIELDS if c in row}
                        if len(payload) == len(SENSOR_FIELDS):
                            r = requests.post(
                                f"{API_BASE}/predict/sensor", json=payload, timeout=TIMEOUT
                            )
                            if r.status_code == 200:
                                results.append(r.json())
                    if results:
                        st.dataframe(pd.DataFrame(results).drop(columns=["input"], errors="ignore"))
                        anomaly_count = sum(1 for r in results if r["is_anomaly"])
                        st.info(f"{anomaly_count}/{len(results)} anomalías detectadas")

    with tab3:
        st.subheader("Series temporales")
        csv_path = settings.raw_dir / "sensor_data.csv"
        if csv_path.exists():
            df_vis = pd.read_csv(csv_path)
            col = st.selectbox("Variable", SENSOR_FIELDS)
            fig_path = FIGURES_DIR / "sensor_timeseries.png"
            if fig_path.exists():
                st.image(str(fig_path))
            else:
                st.line_chart(df_vis[col])

elif menu == "Imagen térmica":
    st.title("Predicción con imagen térmica")

    col1, col2 = st.columns(2)
    with col1:
        uploaded_img = st.file_uploader(
            "Cargar imagen térmica (PNG/JPG)", type=["png", "jpg", "jpeg"]
        )
        if uploaded_img is not None:
            st.image(uploaded_img, caption="Imagen cargada", width=200)

    with col2:
        st.subheader("Ejemplos")
        thermal_dir = settings.thermal_dir
        if thermal_dir.exists():
            subset = st.selectbox("Tipo", ["test_normal", "test_anomaly"])
            img_dir = thermal_dir / subset
            if img_dir.exists():
                files = sorted(img_dir.glob("*.png"))
                if files:
                    sel = st.selectbox("Imagen", [f.name for f in files])
                    st.image(str(img_dir / sel), caption=sel, width=200)

    if st.button("Predecir imagen") and uploaded_img is not None:
        if not api_ok:
            st.error("API no disponible")
        else:
            files = {"file": (uploaded_img.name, uploaded_img.getvalue(), uploaded_img.type)}
            r = requests.post(f"{API_BASE}/predict/thermal", files=files, timeout=TIMEOUT)
            if r.status_code == 200:
                result = r.json()
                st.json({k: v for k, v in result.items() if k != "images"})
                score = result["thermal_score"]
                if result["is_anomaly"]:
                    st.error(f"⚠️ ANOMALÍA TÉRMICA (score: {score:.3f})")
                else:
                    st.success(f"✅ Imagen normal (score: {score:.3f})")
                images = result["images"]
                col1, col2, col3 = st.columns(3)
                col1.image(b64_image(images["original_b64"]), caption="Original", width=150)
                col2.image(
                    b64_image(images["reconstruction_b64"]), caption="Reconstrucción", width=150
                )
                col3.image(b64_image(images["difference_b64"]), caption="Diferencia", width=150)
            else:
                st.error(f"Error {r.status_code}: {r.text}")

elif menu == "Fusión multimodal":
    st.title("Fusión multimodal")

    st.markdown("""
    La fusión tardía combina el score del modelo de sensores con el score del
    modelo térmico usando una media ponderada.

    `global_score = sensor_weight × sensor_score + thermal_weight × thermal_score`
    """)

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Datos de sensores")
        f_temp = st.number_input("Temperatura", 0.0, 200.0, 72.5, key="f_temp")
        f_vib = st.number_input("Vibración", 0.0, 50.0, 2.1, key="f_vib")
        f_pres = st.number_input("Presión", 0.0, 200.0, 101.3, key="f_pres")
        f_curr = st.number_input("Corriente", 0.0, 50.0, 8.5, key="f_curr")
        f_rpm = st.number_input("RPM", 0.0, 5000.0, 1450.0, key="f_rpm")
    with col2:
        st.subheader("Imagen térmica")
        f_img = st.file_uploader("Cargar imagen", type=["png", "jpg", "jpeg"], key="f_img")
        if f_img:
            st.image(f_img, width=150)

    st.subheader("Pesos de fusión")
    col_w1, col_w2, col_w3 = st.columns(3)
    with col_w1:
        sw = st.slider("Peso sensores", 0.0, 1.0, 0.5, 0.05)
    with col_w2:
        tw = st.slider("Peso térmico", 0.0, 1.0, 0.5, 0.05)
    with col_w3:
        gt = st.slider("Umbral global", 0.0, 1.0, 0.5, 0.05)

    weight_sum = sw + tw
    st.info(
        f"Suma de pesos: {weight_sum:.2f}"
        + (" ✅" if abs(weight_sum - 1.0) < 0.001 else " ⚠️ debe sumar 1")
    )

    if st.button("Ejecutar fusión") and f_img is not None:
        if not api_ok:
            st.error("API no disponible")
        elif abs(weight_sum - 1.0) >= 0.001:
            st.error("Los pesos deben sumar 1")
        else:
            files = {"file": (f_img.name, f_img.getvalue(), f_img.type)}
            data = {
                "temperature": f_temp,
                "vibration": f_vib,
                "pressure": f_pres,
                "current": f_curr,
                "rpm": f_rpm,
                "sensor_weight": sw,
                "thermal_weight": tw,
                "global_threshold": gt,
            }
            r = requests.post(f"{API_BASE}/predict/fusion", files=files, data=data, timeout=TIMEOUT)
            if r.status_code == 200:
                result = r.json()
                if result["is_anomaly"]:
                    st.error(f"⚠️ ANOMALÍA GLOBAL (score: {result['global_score']:.3f})")
                else:
                    st.success(f"✅ Operación normal (score: {result['global_score']:.3f})")
                st.json({k: v for k, v in result.items() if k != "thermal_images"})
                st.markdown(f"**Explicación:** {result.get('explanation', 'N/A')}")
            else:
                st.error(f"Error {r.status_code}: {r.text}")

elif menu == "Métricas":
    st.title("Métricas del modelo")

    if not api_ok:
        st.warning("API no disponible. Mostrando métricas locales si existen.")

    for model_name in ["isolation_forest", "baseline_zscore", "thermal_autoencoder"]:
        st.subheader(model_name.replace("_", " ").title())
        json_path = METRICS_DIR / f"{model_name}.json"
        if json_path.exists():
            metrics = json.loads(json_path.read_text(encoding="utf-8"))
            display = {k: v for k, v in metrics.items() if k != "confusion_matrix"}
            st.json(display)
        else:
            st.info(f"No hay métricas para {model_name}")

    st.subheader("Figuras generadas")
    fig_dir = FIGURES_DIR
    if fig_dir.exists():
        figs = sorted(fig_dir.glob("*.png"))
        cols = st.columns(3)
        for i, f in enumerate(figs):
            with cols[i % 3]:
                st.image(str(f), caption=f.name, width="stretch")

elif menu == "Historial":
    st.title("Historial de predicciones")

    col1, col2 = st.columns([3, 1])
    with col2:
        if st.button("Actualizar", width="stretch"):
            st.rerun()
        if st.button("Eliminar todo", width="stretch", type="primary") and api_ok:
            r = requests.delete(f"{API_BASE}/predictions", headers=admin_headers(), timeout=TIMEOUT)
            if r.status_code == 200:
                st.success("Historial eliminado")
                st.rerun()
            else:
                st.error(
                    f"No autorizado ({r.status_code}): "
                    "configure IOT_API_KEY en la API y en el dashboard"
                )

    if api_ok:
        r = requests.get(f"{API_BASE}/predictions", timeout=TIMEOUT)
        if r.status_code == 200:
            preds = r.json()
            if preds:
                df_hist = pd.DataFrame(preds)
                st.dataframe(df_hist, width="stretch")
            else:
                st.info("No hay predicciones en el historial")
    else:
        st.info("API no disponible para consultar historial")

elif menu == "Arquitectura y limitaciones":
    st.title("Arquitectura del prototipo")
    arch_path = FIGURES_DIR / "architecture_diagram.png"
    if arch_path.exists():
        st.image(str(arch_path), caption="Diagrama de arquitectura")
    else:
        st.info("Diagrama no disponible. Ejecuta `python scripts/generate_architecture_diagram.py`")

    st.subheader("Lo implementado")
    st.markdown("""
    - Generación de datos sintéticos de sensores IoT (CSV)
    - Generación de imágenes térmicas sintéticas (PNG)
    - Modelo numérico: IsolationForest + Baseline Z-Score
    - Modelo térmico: Autoencoder CNN
    - Fusión tardía multimodal configurable
    - API REST con FastAPI y documentación Swagger
    - Dashboard interactivo con Streamlit
    - Persistencia en SQLite (patrón repositorio)
    - Umbrales calibrados sobre datos normales de validación
    - Autenticación por API key en endpoints administrativos
    - Pruebas unitarias y de integración, CI y Docker
    - Arquitectura modular y extensible
    """)

    st.subheader("Limitaciones")
    st.markdown("""
    ⚠️ **Datos sintéticos**: Todos los datos son generados artificialmente.
    Las métricas reflejan detección sobre patrones conocidos.

    ⚠️ **Fusión multimodal**: Las imágenes térmicas y los datos de sensores
    no provienen necesariamente de un mismo equipo físico sincronizado.

    ⚠️ **Sin GPU**: El autoencoder se ejecuta en CPU, limitando su escalabilidad.

    ⚠️ **Sin despliegue industrial**: Este prototipo no ha sido probado en
    un entorno industrial real.

    ### Trabajo futuro
    - Kafka/Spark para streaming
    - MQTT para conectividad IoT
    - PostgreSQL para escalabilidad
    - Autenticación de usuarios (OAuth2/JWT) y multi-usuario
    - Despliegue cloud
    - Sensores físicos reales
    - Modelos más avanzados (LSTM, Transformers)
    """)

st.sidebar.markdown("---")
st.sidebar.caption(f"TFM IoT - v{__version__}")
