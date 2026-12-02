# 📈 Predicción de ventas · Noviembre 2025

Aplicación web interactiva hecha con **Streamlit** que simula las ventas diarias de noviembre de 2025 para 24 productos deportivos de las categorías Running, Fitness, Outdoor y Wellness. La simulación incluye el Black Friday.

Eliges un producto, un descuento y un escenario de precios de la competencia, y la app proyecta las unidades vendidas y los ingresos día a día.

🔗 **Demo en vivo:** [irene-n-ntcusawlv4hiuzrukcdkgw.streamlit.app](https://irene-n-ntcusawlv4hiuzrukcdkgw.streamlit.app/)

[![Abrir en Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://irene-n-ntcusawlv4hiuzrukcdkgw.streamlit.app/)

## ✨ Qué hace

- **Simulador de precios:** ajusta el descuento entre -50 % y +50 % sobre el precio base.
- **Escenarios de competencia:** compara los precios actuales con una competencia un 5 % más barata o un 5 % más cara (Amazon, Decathlon y Deporvillage).
- **Predicción recursiva:** el modelo predice cada día usando como entrada sus propias predicciones de los 7 días anteriores (lags y media móvil).
- **Visualización:** gráfico diario con el Black Friday (28 nov) destacado, tabla de detalle y comparativa de escenarios.

## 🧠 Modelo

- Algoritmo: `HistGradientBoostingRegressor` (scikit-learn)
- 85 variables: calendario (día de la semana, festivos, Black Friday, Cyber Monday…), precio, descuento, precio relativo frente a la competencia, lags de ventas de 1 a 7 días y media móvil de 7 días.
- Objetivo: unidades vendidas por producto y día.

## 🗂️ Estructura

```
├── app.py                          # Aplicación Streamlit
├── modelo_final.joblib             # Modelo entrenado
├── inferencia_df_transformado.csv  # Datos de noviembre 2025 ya preparados
├── requirements.txt                # Dependencias
└── .streamlit/config.toml          # Tema visual
```

## 🚀 Ejecutar en local

```bash
git clone https://github.com/iirene-code/Irene-N..git
cd Irene-N.
python -m venv .venv
source .venv/bin/activate        # En Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

> La versión de `scikit-learn` está fijada a la 1.9.1 porque es con la que se guardó el modelo. Con otra versión podría no cargar.

## 🛠️ Tecnologías

Python · pandas · NumPy · scikit-learn · Streamlit · Matplotlib · Seaborn

## 👩‍💻 Autora

**Irene** · [GitHub](https://github.com/iirene-code)
