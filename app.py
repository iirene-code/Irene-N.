from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st


ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT_DIR / "data" / "processed" / "inferencia_df_transformado.csv"
MODEL_PATH = ROOT_DIR / "models" / "modelo_final.joblib"
LAG_COLUMNS = [f"unidades_vendidas_lag_{day}" for day in range(1, 8)]
MOVING_AVERAGE_CANDIDATES = (
    "unidades_vendidas_ma7",
    "unidades_vendidas_media_movil_7",
)
COMPETITOR_COLUMNS = ["Amazon", "Decathlon", "Deporvillage"]
SCENARIOS = {
    "Actual (0%)": 0.0,
    "Competencia -5%": -0.05,
    "Competencia +5%": 0.05,
}


st.set_page_config(
    page_title="Predicción de ventas · Noviembre 2025",
    page_icon="📈",
    layout="wide",
)

st.markdown(
    """
    <style>
    .stApp { background: #f7f8fc; }
    [data-testid="stSidebar"] { background: #f0f2fb; }
    .hero {
        padding: 1.35rem 1.6rem;
        margin-bottom: 1rem;
        color: white;
        border-radius: 18px;
        background: linear-gradient(120deg, #667eea 0%, #764ba2 100%);
        box-shadow: 0 8px 24px rgba(67, 56, 120, .16);
    }
    .hero h1 { margin: 0; font-size: 2rem; }
    .hero p { margin: .4rem 0 0; opacity: .9; }
    [data-testid="stMetric"] {
        padding: 1rem 1.1rem;
        border: 1px solid #e8eaf3;
        border-radius: 14px;
        background: white;
        box-shadow: 0 4px 14px rgba(30, 40, 80, .05);
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"No se encontró el modelo: {MODEL_PATH}")
    model = joblib.load(MODEL_PATH)
    if not hasattr(model, "feature_names_in_"):
        raise AttributeError("El modelo no contiene feature_names_in_.")
    return model


@st.cache_data
def load_inference_data():
    if not DATA_PATH.is_file():
        raise FileNotFoundError(f"No se encontró el CSV de inferencia: {DATA_PATH}")
    data = pd.read_csv(DATA_PATH)
    required_columns = {
        "fecha",
        "producto_id",
        "nombre",
        "precio_base",
        "dia_semana_nombre",
        *LAG_COLUMNS,
        *COMPETITOR_COLUMNS,
    }
    missing_columns = sorted(required_columns.difference(data.columns))
    if missing_columns:
        raise ValueError(
            "Faltan columnas requeridas en el CSV: " + ", ".join(missing_columns)
        )

    data["fecha"] = pd.to_datetime(data["fecha"], errors="raise")
    if data.empty or not (data["fecha"].dt.strftime("%Y-%m") == "2025-11").all():
        raise ValueError("El CSV debe contener únicamente fechas de noviembre de 2025.")
    if data["nombre"].nunique() != 24:
        raise ValueError(
            f"Se esperaban 24 productos en el CSV; se encontraron "
            f"{data['nombre'].nunique()}."
        )
    return data


def predict_month(product_data, model, discount_percent, competitor_change):
    features = list(model.feature_names_in_)
    missing_features = [name for name in features if name not in product_data.columns]
    if missing_features:
        raise ValueError(
            "El modelo solicita columnas ausentes en el CSV: "
            + ", ".join(missing_features)
        )

    moving_average_column = next(
        (name for name in MOVING_AVERAGE_CANDIDATES if name in product_data.columns),
        None,
    )
    if moving_average_column is None or moving_average_column not in features:
        raise ValueError(
            "No se encontró la media móvil que espera el modelo "
            f"({', '.join(MOVING_AVERAGE_CANDIDATES)})."
        )

    result = product_data.sort_values("fecha").copy().reset_index(drop=True)
    result["precio_venta"] = result["precio_base"] * (
        1 - discount_percent / 100
    )
    result["descuento_porcentaje"] = discount_percent / 100
    result[COMPETITOR_COLUMNS] = result[COMPETITOR_COLUMNS] * (
        1 + competitor_change
    )
    result["precio_competencia"] = result[COMPETITOR_COLUMNS].mean(axis=1)
    if (result["precio_competencia"] <= 0).any():
        raise ValueError("El precio de competencia debe ser mayor que cero.")
    result["ratio_precio"] = result["precio_venta"] / result["precio_competencia"]

    if result["fecha"].duplicated().any() or len(result) != 30:
        raise ValueError("El producto debe tener exactamente 30 fechas distintas.")

    # Los lags del primer día son la ventana histórica (octubre) ya preparada.
    history = [float(result.loc[0, column]) for column in LAG_COLUMNS]
    predictions = []
    for day_index in range(len(result)):
        if day_index:
            for lag_index, column in enumerate(LAG_COLUMNS):
                result.loc[day_index, column] = history[lag_index]
            result.loc[day_index, moving_average_column] = float(
                np.mean(history)
            )

        model_input = result.loc[[day_index], features]
        prediction = max(0.0, float(model.predict(model_input)[0]))
        predictions.append(prediction)
        history = [prediction] + history[:-1]

    result["unidades_predichas"] = predictions
    result["ingresos_proyectados"] = (
        result["unidades_predichas"] * result["precio_venta"]
    )
    result["descuento_aplicado"] = discount_percent
    return result


def format_number_es(value, decimals=2):
    formatted = f"{value:,.{decimals}f}"
    return formatted.replace(",", "X").replace(".", ",").replace("X", ".")


def format_euros(value):
    return f"{format_number_es(value)} €"


try:
    model = load_model()
    inference_data = load_inference_data()
except Exception as error:
    st.error(f"No se pudieron cargar los datos o el modelo: {error}")
    st.stop()

model_features = list(model.feature_names_in_)
missing_model_features = [
    feature for feature in model_features if feature not in inference_data.columns
]
if missing_model_features:
    st.error(
        "El CSV no contiene todas las variables que espera el modelo: "
        + ", ".join(missing_model_features)
    )
    st.stop()

product_names = sorted(inference_data["nombre"].dropna().unique().tolist())

with st.sidebar:
    st.title("🎛️ Controles de Simulación")
    with st.form("simulation_controls"):
        selected_product = st.selectbox("Producto", product_names)
        discount_percent = st.slider(
            "Ajuste de descuento",
            min_value=-50,
            max_value=50,
            value=0,
            step=5,
            format="%d%%",
            help="Un valor negativo aumenta el precio sobre el precio base.",
        )
        selected_scenario = st.radio(
            "Escenario de competencia",
            list(SCENARIOS),
            index=0,
        )
        submitted = st.form_submit_button(
            "🚀 Simular Ventas",
            type="primary",
            width="stretch",
        )

if submitted:
    selected_product_data = inference_data.loc[
        inference_data["nombre"] == selected_product
    ].copy()
    try:
        with st.spinner(
            "Calculando las predicciones recursivas día por día y comparando escenarios..."
        ):
            scenario_results = {}
            for scenario_name, competitor_change in SCENARIOS.items():
                scenario_results[scenario_name] = predict_month(
                    selected_product_data,
                    model,
                    discount_percent,
                    competitor_change,
                )
        st.session_state["simulation"] = {
            "product": selected_product,
            "discount_percent": discount_percent,
            "selected_scenario": selected_scenario,
            "scenario_results": scenario_results,
        }
    except Exception as error:
        st.error(f"No se pudo completar la simulación: {error}")

simulation = st.session_state.get("simulation")
shown_product = simulation["product"] if simulation else selected_product
st.markdown(
    f"""
    <div class="hero">
      <h1>📊 Simulación de ventas · Noviembre 2025</h1>
      <p>Proyección diaria para <strong>{shown_product}</strong></p>
    </div>
    """,
    unsafe_allow_html=True,
)

if not simulation:
    st.info(
        "Elige un producto y configura el escenario en el panel izquierdo. "
        "Pulsa **Simular Ventas** para generar la predicción recursiva."
    )
    st.stop()

forecast = simulation["scenario_results"][simulation["selected_scenario"]].copy()
total_units = forecast["unidades_predichas"].sum()
total_revenue = forecast["ingresos_proyectados"].sum()
average_price = forecast["precio_venta"].mean()
average_discount = forecast["descuento_aplicado"].mean()

st.subheader("✨ Resumen de la proyección")
kpi_columns = st.columns(4)
kpi_columns[0].metric("Unidades proyectadas", format_number_es(total_units, 0))
kpi_columns[1].metric("Ingresos proyectados", format_euros(total_revenue))
kpi_columns[2].metric("Precio promedio de venta", format_euros(average_price))
kpi_columns[3].metric(
    "Descuento promedio", f"{format_number_es(average_discount, 2)}%"
)

st.divider()
st.subheader("📈 Predicción diaria")
st.caption(
    f"Escenario: {simulation['selected_scenario']} · "
    f"Ajuste de descuento: {simulation['discount_percent']}%"
)

sns.set_theme(style="whitegrid")
figure, axis = plt.subplots(figsize=(13, 4.5))
sns.lineplot(
    data=forecast,
    x=forecast["fecha"].dt.day,
    y="unidades_predichas",
    ax=axis,
    color="#667eea",
    linewidth=2.8,
    marker="o",
    markersize=4,
    legend=False,
)
black_friday_day = 28
black_friday = forecast.loc[forecast["fecha"].dt.day == black_friday_day]
axis.axvline(black_friday_day, color="#e53935", linestyle="--", linewidth=1.8)
if not black_friday.empty:
    black_friday_units = float(black_friday.iloc[0]["unidades_predichas"])
    axis.scatter(
        [black_friday_day],
        [black_friday_units],
        color="#e53935",
        edgecolor="white",
        linewidth=1.5,
        s=100,
        zorder=5,
    )
    axis.annotate(
        "Black Friday · 28 nov",
        xy=(black_friday_day, black_friday_units),
        xytext=(black_friday_day - 7, black_friday_units * 1.18 + 0.5),
        color="#c62828",
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": "#e53935"},
    )
axis.set(
    xlabel="Día de noviembre",
    ylabel="Unidades predichas",
    title="Unidades proyectadas por día",
    xlim=(1, 30),
    xticks=range(1, 31),
)
axis.tick_params(axis="x", labelrotation=0, labelsize=8)
axis.spines[["top", "right"]].set_visible(False)
figure.tight_layout()
st.pyplot(figure, width="stretch")
plt.close(figure)

st.divider()
st.subheader("🗓️ Detalle diario")
table = forecast[
    [
        "fecha",
        "dia_semana_nombre",
        "precio_venta",
        "precio_competencia",
        "descuento_aplicado",
        "unidades_predichas",
        "ingresos_proyectados",
    ]
].copy()
table["fecha"] = table["fecha"].dt.strftime("%d/%m/%Y")
table.loc[forecast["fecha"].dt.day == black_friday_day, "fecha"] = (
    "⭐ 28/11/2025 · Black Friday"
)
table = table.rename(
    columns={
        "fecha": "Fecha",
        "dia_semana_nombre": "Día de la semana",
        "precio_venta": "Precio venta",
        "precio_competencia": "Precio competencia",
        "descuento_aplicado": "Descuento aplicado",
        "unidades_predichas": "Unidades predichas",
        "ingresos_proyectados": "Ingresos proyectados",
    }
)
black_friday_row = forecast["fecha"].dt.day == black_friday_day
styled_table = (
    table.style.apply(
        lambda row: [
            "background-color: #fff0f0; color: #8e2424; font-weight: 600"
            if black_friday_row.iloc[row.name]
            else ""
            for _ in row
        ],
        axis=1,
    )
    .format(
        {
            "Precio venta": "{:,.2f} €",
            "Precio competencia": "{:,.2f} €",
            "Descuento aplicado": "{:,.2f}%",
            "Unidades predichas": "{:,.0f}",
            "Ingresos proyectados": "{:,.2f} €",
        },
        decimal=",",
        thousands=".",
    )
)
st.dataframe(styled_table, hide_index=True, width="stretch")

st.divider()
st.subheader("⚖️ Comparativa de escenarios de competencia")
scenario_columns = st.columns(3)
for column, (scenario_name, scenario_forecast) in zip(
    scenario_columns, simulation["scenario_results"].items()
):
    with column:
        st.markdown(f"#### {scenario_name}")
        st.metric(
            "Unidades totales",
            format_number_es(scenario_forecast["unidades_predichas"].sum(), 0),
        )
        st.metric(
            "Ingresos totales",
            format_euros(scenario_forecast["ingresos_proyectados"].sum()),
        )
