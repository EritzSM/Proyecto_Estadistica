import streamlit as st
from scipy import stats
import pandas as pd

# Imports propios
from utils.parser import parsear_datos
from modules.estadistica import calcular_estadisticas_descriptivas
from modules.distribuciones import calcular_probabilidad, calcular_cuantil
from modules.bondad import prueba_bondad_ajuste_chi2  # ✅ se usa Chi²
from modules.intervalos import (
    calcular_intervalo_confianza_media,
    calcular_intervalo_confianza_proporcion
)
from modules.graficos import generar_visualizaciones

# Config
st.set_page_config(layout="wide", page_title="App de Estadística")
st.title("📊 Aplicación de Estadística y Probabilidad")

# Selección de módulo
modulo = st.sidebar.selectbox(
    "Selecciona un módulo:",
    [
        "Inicio",
        "1. Estadística Descriptiva",
        "2. Probabilidad y Distribuciones",
        "3. Prueba de Bondad de Ajuste (Chi-Cuadrado)",
        "4. Intervalos de Confianza"
    ],
    key="menu",
    index=0
)

# ======================= CONTENIDOS ======================= #

if modulo == "Inicio":
    st.header("Bienvenido a la App de Estadística 📘")

    st.write("""
    Esta aplicación te permite realizar análisis estadístico de forma interactiva:

    ✅ **1. Estadística Descriptiva**  
    Obtén medidas como media, mediana, moda, desviación estándar… y gráficos automáticos.

    ✅ **2. Probabilidad y Distribuciones**  
    Calcula probabilidades y cuantiles sobre distribuciones como Normal, T, Chi², F, Uniforme.

    ✅ **3. Prueba de Bondad Chi-Cuadrado**  
    Comprueba si tus datos podrían seguir una distribución observada vs esperada.

    ✅ **4. Intervalos de Confianza**  
    Estima el parámetro poblacional con un nivel de certeza.

    Selecciona un módulo desde la izquierda para comenzar 🚀
    """)

# ✅ ESTADÍSTICA DESCRIPTIVA
elif modulo == "1. Estadística Descriptiva":
    st.header("📌 Módulo 1: Estadística Descriptiva")

    st.info("""
    📍 **Datos:** representan una muestra de observaciones numéricas.  
    Deben ingresarse separados por comas, saltos de línea o espacios.
    """)

    datos_input = st.text_area("Ingresa tus datos:", "1,2,3,4,4,5,5,6,7,8")

    if st.button("Calcular Estadísticas y Gráficos"):
        datos = parsear_datos(datos_input)

        if datos:
            resultados = calcular_estadisticas_descriptivas(datos)

            # ✅ Mostrar en tabla en lugar de JSON
            df = pd.DataFrame.from_dict(resultados, orient='index', columns=["Valor"])
            st.subheader("📊 Resultados de Análisis")
            st.dataframe(df)

            st.subheader("📈 Visualizaciones")

            media = resultados["media"]
            std = resultados["desviacion_estandar"]
            dist = stats.norm(loc=media, scale=std)

            fig = generar_visualizaciones(datos, dist_teorica=dist)
            st.pyplot(fig)
        else:
            st.warning("⚠️ Ingresa datos válidos.")


# ✅ PROBABILIDADES
elif modulo == "2. Probabilidad y Distribuciones":
    st.header("📌 Módulo 2: Probabilidad y Cuantiles")

    st.info("""
    📍 Variables:
    - **X** → variable aleatoria asociada a una distribución teórica
    - **a, b** → límites para calcular probabilidades
    - **q** → probabilidad acumulada para cuantiles
    """)

    dist_tipo = st.selectbox("Distribución:", ["Normal", "T-Student", "Chi-Cuadrado", "F", "Uniforme"])

    params = {}

    if dist_tipo == "Normal":
        params["loc"] = st.number_input("Media (μ)", 0.0)
        params["scale"] = st.number_input("Desviación estándar (σ)", value=1.0,min_value=0.001)

        dist = stats.norm(**params)

    elif dist_tipo == "T-Student":
        params["df"] = st.number_input("Grados de libertad", value=10, min_value=1, step=1)
        dist = stats.t(**params)

    elif dist_tipo == "Chi-Cuadrado":
        params["df"] = st.number_input("Grados de libertad", value=5, min_value=1, step=1)
        dist = stats.chi2(**params)

    elif dist_tipo == "F":
        params["dfn"] = st.number_input("df numerador", 5)
        params["dfd"] = st.number_input("df denominador", 10)
        dist = stats.f(**params)

    else:
        params["loc"] = st.number_input("Inicio (a)", 0.0)
        params["scale"] = st.number_input("Ancho (b-a)", value=1.0, min_value=0.001)
        dist = stats.uniform(**params)

    x1 = st.number_input("Valor X₁", 0.0)
    rango = st.checkbox("Calcular P(a ≤ X ≤ b)")
    x2 = st.number_input("Valor X₂", 1.0) if rango else None

    if st.button("Calcular Probabilidad"):
        try:
            resultados = calcular_probabilidad(dist, x1, x2)
            df = pd.DataFrame.from_dict(resultados, orient='index', columns=["Valor"])
            st.subheader("📊 Resultados de Probabilidad")
            st.dataframe(df)
        except Exception as e:
            st.error(f"Error al calcular probabilidad: {str(e)}")

    q = st.slider("Probabilidad acumulada q", 0.01, 0.99, 0.95)
    if st.button("Calcular Cuantil"):
        try:
            cuantil = calcular_cuantil(dist, q)
            st.success(f"✅ Cuantil = {cuantil:.4f}")
        except Exception as e:
            st.error(f"Error al calcular cuantil: {str(e)}")


# ✅ CHI-CUADRADO
elif modulo == "3. Prueba de Bondad de Ajuste (Chi-Cuadrado)":
    st.header("📌 Módulo 3: Prueba Chi-Cuadrado")

    st.info("""
    📍 Objetivo: Verificar si la distribución observada podría ser igual a una distribución esperada.  
    - Datos → frecuencias observadas
    - Frecuencias esperadas → definidas por el usuario o iguales entre grupos
    """)

    datos_input = st.text_area("Frecuencias observadas:", "12, 15, 16, 10, 14")
    esperadas_input = st.text_area("Frecuencias esperadas:", "14, 14, 14, 14, 14")

    if st.button("Aplicar Chi-Cuadrado"):
        obs = parsear_datos(datos_input)
        exp = parsear_datos(esperadas_input)

        if len(obs) != len(exp):
            st.error("⚠️ Obs y Exp deben tener la misma cantidad de valores")
        else:
            resultados = prueba_bondad_ajuste_chi2(obs, exp)
            df = pd.DataFrame.from_dict(resultados, orient='index', columns=["Valor"])
            st.subheader("📊 Resultados de Prueba Chi-Cuadrado")
            st.dataframe(df)


# ✅ INTERVALOS
elif modulo == "4. Intervalos de Confianza":
    st.header("📌 Módulo 4: Intervalos de Confianza")

    st.info("""
    📍 Objetivo: Estimar el valor real de un parámetro poblacional  
    usando una muestra y un nivel de confianza.
    """)

    tipo = st.radio("Tipo de parámetro:", ["Media (μ)", "Proporción (p)"])
    conf = st.slider("Nivel de Confianza", 0.80, 0.99, 0.95)

    if tipo == "Media (μ)":
        datos_input = st.text_area("Datos:", "105,110,108,109")
        if st.button("Calcular"):
            datos = parsear_datos(datos_input)
            resultados = calcular_intervalo_confianza_media(datos, conf)
            df = pd.DataFrame.from_dict(resultados, orient='index', columns=["Valor"])
            st.subheader("📊 Resultados de Intervalo de Confianza para Media")
            st.dataframe(df)

    else:
        x = st.number_input("Éxitos (x)", 80)
        n = st.number_input("Ensayos (n)", 100)
        if st.button("Calcular"):
            resultados = calcular_intervalo_confianza_proporcion(x, n, conf)
            df = pd.DataFrame.from_dict(resultados, orient='index', columns=["Valor"])
            st.subheader("📊 Resultados de Intervalo de Confianza para Proporción")
            st.dataframe(df)
