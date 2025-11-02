import streamlit as st
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt
import re

# --- COMIENZA EL CÓDIGO DE BACKEND (Tus funciones) ---
# (Ligeramente modificadas para funcionar mejor con Streamlit)

# --- 1. Módulo: Estadística Descriptiva ---

def calcular_estadisticas_descriptivas(datos):
    """
    Calcula las principales estadísticas descriptivas para un conjunto de datos.
    """
    data_arr = np.array(datos)
    if data_arr.size == 0:
        return {"error": "El conjunto de datos está vacío."}

    media = np.mean(data_arr)
    mediana = np.median(data_arr)
    moda_result = stats.mode(data_arr, keepdims=False)
    moda = moda_result.mode
    desv_est = np.std(data_arr, ddof=1)
    asimetria = stats.skew(data_arr)
    curtosis = stats.kurtosis(data_arr)

    return {
        "media": media,
        "mediana": mediana,
        "moda": moda,
        "desviacion_estandar": desv_est,
        "varianza": np.var(data_arr, ddof=1),
        "asimetria": asimetria,
        "curtosis": curtosis,
        "conteo": data_arr.size,
        "min": np.min(data_arr),
        "max": np.max(data_arr)
    }

# --- 2, 3, 4. Módulo: Probabilidad y Distribuciones ---

def calcular_probabilidad(dist_obj, x1, x2=None):
    """
    Calcula probabilidades P(X <= x), P(X >= x) o P(a <= X <= b).
    """
    if x2 is None:
        p_menor_que = dist_obj.cdf(x1)
        p_mayor_que = dist_obj.sf(x1) # 1 - cdf()
        return {
            f"P(X <= {x1})": p_menor_que,
            f"P(X >= {x1})": p_mayor_que
        }
    else:
        a, b = min(x1, x2), max(x1, x2)
        p_entre = dist_obj.cdf(b) - dist_obj.cdf(a)
        return {
            f"P({a} <= X <= {b})": p_entre
        }

def calcular_cuantil(dist_obj, q):
    """
    Calcula el cuantil (valor x) para una probabilidad acumulada 'q'.
    """
    return dist_obj.ppf(q)

# --- 9. Módulo: Pruebas de Bondad de Ajuste ---

def prueba_bondad_ajuste_ks(datos, dist_nombre='norm'):
    """
    Realiza la prueba de Kolmogorov-Smirnov.
    """
    data_arr = np.array(datos)
    
    if dist_nombre == 'norm':
        media, std = np.mean(data_arr), np.std(data_arr, ddof=1)
        args = (media, std)
    elif dist_nombre == 'uniform':
        min_val, max_val = np.min(data_arr), np.max(data_arr)
        args = (min_val, max_val - min_val)
    else:
        args = () 

    stat, p_valor = stats.kstest(data_arr, dist_nombre, args=args)
    
    hipotesis_nula = f"Los datos siguen una distribución '{dist_nombre}'"
    
    if p_valor < 0.05:
        conclusion = f"Se rechaza H0 (p={p_valor:.4f}). Los datos NO parecen seguir una dist. {dist_nombre}."
    else:
        conclusion = f"No se rechaza H0 (p={p_valor:.4f}). Los datos PODRÍAN seguir una dist. {dist_nombre}."

    return {
        "prueba": "Kolmogorov-Smirnov",
        "distribucion_probada": dist_nombre,
        "estadistico_ks": stat,
        "p_valor": p_valor,
        "hipotesis_nula": hipotesis_nula,
        "conclusion_alpha_0.05": conclusion
    }

# --- 6, 7. Módulo: Métodos y Estimación por Intervalos ---

def calcular_intervalo_confianza_media(datos, confianza=0.95):
    """
    Calcula el intervalo de confianza para la media (μ)
    """
    data_arr = np.array(datos)
    n = len(data_arr)
    if n < 2:
        return {"error": "Se necesitan al menos 2 datos."}
    
    media = np.mean(data_arr)
    sem = stats.sem(data_arr)
    
    intervalo = stats.t.interval(confianza, df=n-1, loc=media, scale=sem)
    
    return {
        "tipo": "Media (Intervalo T)",
        "media_muestral": media,
        "nivel_confianza": confianza,
        "grados_libertad": n-1,
        "intervalo": intervalo
    }

def calcular_intervalo_confianza_proporcion(conteo, n_total, confianza=0.95):
    """
    Calcula el intervalo de confianza para la proporción (p)
    """
    if n_total == 0:
        return {"error": "n_total no puede ser cero."}
    
    p_hat = conteo / n_total
    alpha = 1 - confianza
    z_critico = stats.norm.ppf(1 - alpha / 2)
    margen_error = z_critico * np.sqrt( (p_hat * (1 - p_hat)) / n_total )
    intervalo = (p_hat - margen_error, p_hat + margen_error)
    
    return {
        "tipo": "Proporción (Aprox. Normal)",
        "proporcion_muestral": p_hat,
        "nivel_confianza": confianza,
        "intervalo": intervalo
    }

# --- Módulo: Gráficos (MODIFICADO para Streamlit) ---

def generar_visualizaciones(datos, dist_teorica=None):
    """
    Genera las visualizaciones y DEVUELVE la figura de matplotlib.
    No usa plt.show().
    """
    data_arr = np.array(datos)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    # 1. Histograma y PDF
    ax1.hist(data_arr, bins='auto', density=True, alpha=0.7, 
             label='Histograma (Datos)')
    ax1.set_xlabel('Valor')
    ax1.set_ylabel('Densidad')
    ax1.set_title('Histograma y Función de Densidad (PDF)')

    # 2. CDF Empírica (ECDF)
    datos_sorted = np.sort(data_arr)
    y_ecdf = np.arange(1, len(datos_sorted) + 1) / len(datos_sorted)
    ax2.plot(datos_sorted, y_ecdf, marker='.', linestyle='none', 
             label='ECDF (Datos)')
    ax2.set_xlabel('Valor')
    ax2.set_ylabel('Probabilidad Acumulada')
    ax2.set_title('Función de Distribución Acumulada (CDF)')

    # 3. Superponer PDF/CDF Teóricas
    if dist_teorica:
        x_min, x_max = ax1.get_xlim()
        x_teorico = np.linspace(x_min, x_max, 200)
        
        try:
            pdf_teorica = dist_teorica.pdf(x_teorico)
            ax1.plot(x_teorico, pdf_teorica, 'r-', lw=2, label='PDF Teórica')
        except AttributeError:
            pass
            
        cdf_teorica = dist_teorica.cdf(x_teorico)
        ax2.plot(x_teorico, cdf_teorica, 'r-', lw=2, label='CDF Teórica')

    ax1.legend()
    ax2.legend()
    plt.tight_layout()
    
    # Devuelve la figura para que Streamlit la muestre
    return fig

# --- FIN DEL CÓDIGO DE BACKEND ---


# --- COMIENZA EL CÓDIGO DE FRONTEND (Streamlit) ---

def parsear_datos(text_input):
    """Función helper para limpiar la entrada de texto del usuario."""
    try:
        # Usar regex para encontrar todos los números (incluyendo decimales y negativos)
        numeros_str = re.findall(r"[-+]?\d*\.\d+|[-+]?\d+", text_input)
        datos_num = [float(d) for d in numeros_str]
        return datos_num
    except ValueError:
        st.error("Error al procesar los datos. Asegúrate de que sean solo números.")
        return []

# --- Configuración de la Página ---
st.set_page_config(layout="wide", page_title="App de Estadística")
st.title("📊 Aplicación de Estadística y Probabilidad")

# --- Barra Lateral de Navegación ---
st.sidebar.title("Módulos")
modulo = st.sidebar.selectbox(
    "Selecciona el módulo que deseas usar:",
    [
        "Inicio",
        "1. Estadística Descriptiva",
        "2. Probabilidad y Distribuciones",
        "3. Pruebas de Bondad de Ajuste",
        "4. Intervalos de Confianza"
    ]
)

# --- Contenido Principal ---

if modulo == "Inicio":
    st.header("Bienvenido")
    st.write("""
    Usa la barra lateral de la izquierda para navegar entre los diferentes módulos de análisis estadístico.
    
    - **Estadística Descriptiva:** Calcula métricas clave y visualiza tus datos.
    - **Probabilidad y Distribuciones:** Calcula probabilidades y cuantiles para distribuciones comunes.
    - **Pruebas de Bondad de Ajuste:** Comprueba si tus datos siguen una distribución específica.
    - **Intervalos de Confianza:** Estima la media o proporción poblacional.
    """)

# --- MÓDULO 1: ESTADÍSTICA DESCRIPTIVA ---
elif modulo == "1. Estadística Descriptiva":
    st.header("1. Estadística Descriptiva y Gráficos")
    st.write("Calcula media, mediana, moda, desviación estándar, asimetría, curtosis y genera gráficos.")
    
    datos_input = st.text_area("Ingresa tus datos (separados por coma, espacio o nueva línea):", 
                               "1, 2, 3, 4, 4, 5, 5, 5, 6, 7, 8, 9, 10, 11, 15")
    
    if st.button("Calcular y Graficar"):
        datos_limpios = parsear_datos(datos_input)
        
        if datos_limpios:
            st.subheader("Resultados de Estadística Descriptiva")
            resultados_desc = calcular_estadisticas_descriptivas(datos_limpios)
            st.json(resultados_desc)
            
            st.subheader("Visualizaciones")
            # Ajustar una normal teórica a los datos para comparar
            media_muestra = resultados_desc["media"]
            std_muestra = resultados_desc["desviacion_estandar"]
            dist_ajustada = stats.norm(loc=media_muestra, scale=std_muestra)
            
            fig = generar_visualizaciones(datos_limpios, dist_teorica=dist_ajustada)
            st.pyplot(fig)
        else:
            st.warning("Por favor, ingresa datos válidos.")

# --- MÓDULO 2: PROBABILIDAD Y DISTRIBUCIONES ---
elif modulo == "2. Probabilidad y Distribuciones":
    st.header("2. Probabilidad y Distribuciones")
    # Simplemente añade la 'r' antes de la primera comilla
    st.write(r"Calcula probabilidades ($P(X \le x)$, $P(X \ge x)$, $P(a \le X \le b)$) y Cuantiles.")
    
    dist_tipo = st.selectbox("Selecciona la distribución:", 
                             ["Normal", "T-Student", "Chi-Cuadrado", "F", "Uniforme"])
    
    # Parámetros dinámicos según la distribución
    params = {}
    if dist_tipo == "Normal":
        col1, col2 = st.columns(2)
        params['loc'] = col1.number_input("Media (μ)", value=0.0)
        params['scale'] = col2.number_input("Desv. Estándar (σ)", value=1.0, min_value=0.01)
        dist_obj = stats.norm(**params)
        
    elif dist_tipo == "T-Student":
        params['df'] = st.number_input("Grados de libertad (df)", value=10, min_value=1, step=1)
        dist_obj = stats.t(**params)

    elif dist_tipo == "Chi-Cuadrado":
        params['df'] = st.number_input("Grados de libertad (df)", value=5, min_value=1, step=1)
        dist_obj = stats.chi2(**params)

    elif dist_tipo == "F":
        col1, col2 = st.columns(2)
        params['dfn'] = col1.number_input("Grados de libertad numerador (dfn)", value=5, min_value=1, step=1)
        params['dfd'] = col2.number_input("Grados de libertad denominador (dfd)", value=10, min_value=1, step=1)
        dist_obj = stats.f(**params)

    elif dist_tipo == "Uniforme":
        col1, col2 = st.columns(2)
        params['loc'] = col1.number_input("Inicio (a)", value=0.0)
        params['scale'] = col2.number_input("Ancho (b-a)", value=1.0, min_value=0.01)
        dist_obj = stats.uniform(**params)
        
    st.markdown("---")
    
    # Calcular Probabilidad
    st.subheader("Calcular Probabilidad")
    col1, col2 = st.columns([1, 1])
    x1 = col1.number_input("Valor x₁ (o 'a')", value=1.0)
    calc_rango = col1.checkbox("Calcular Rango P(a ≤ X ≤ b)")
    x2 = None
    if calc_rango:
        x2 = col2.number_input("Valor x₂ ('b')", value=2.0)
    
    if st.button("Calcular Probabilidad"):
        prob = calcular_probabilidad(dist_obj, x1, x2)
        st.json(prob)
        
    st.markdown("---")
    
    # Calcular Cuantil
    st.subheader("Calcular Cuantil")
    q = st.slider("Probabilidad acumulada (q)", 0.001, 0.999, 0.95, 0.001)
    
    if st.button("Calcular Cuantil"):
        cuantil = calcular_cuantil(dist_obj, q)
        st.success(f"El cuantil para q = {q} es: **{cuantil:.5f}**")

# --- MÓDULO 3: PRUEBAS DE BONDAD DE AJUSTE ---
elif modulo == "3. Pruebas de Bondad de Ajuste":
    st.header("3. Pruebas de Bondad de Ajuste")
    st.write("Realiza la Prueba de Kolmogorov-Smirnov para determinar si un conjunto de datos sigue una distribución específica.")
    
    datos_input = st.text_area("Ingresa tus datos (separados por coma, espacio o nueva línea):", 
                               "4.5, 5.1, 4.9, 5.5, 4.8, 5.3, 5.0, 4.7, 5.2, 4.9")
    
    dist_prueba = st.selectbox("Probar ajuste a la distribución:", ["norm", "uniform"])
    
    if st.button("Realizar Prueba K-S"):
        datos_limpios = parsear_datos(datos_input)
        if datos_limpios:
            resultado_ks = prueba_bondad_ajuste_ks(datos_limpios, dist_prueba)
            st.json(resultado_ks)
        else:
            st.warning("Por favor, ingresa datos válidos.")

# --- MÓDULO 4: INTERVALOS DE CONFIANZA ---
elif modulo == "4. Intervalos de Confianza":
    st.header("4. Métodos y Estimación por Intervalos")
    
    tipo_ic = st.selectbox("Tipo de Intervalo de Confianza:", ["Para la Media (μ)", "Para la Proporción (p)"])
    confianza = st.slider("Nivel de Confianza", 0.80, 0.99, 0.95, 0.01)
    
    st.markdown("---")

    if tipo_ic == "Para la Media (μ)":
        st.subheader("Intervalo de Confianza para la Media (μ)")
        datos_input = st.text_area("Ingresa tus datos (separados por coma, espacio o nueva línea):", 
                                   "105, 110, 107, 108, 112, 109, 106, 111, 108, 109")
        if st.button("Calcular IC para la Media"):
            datos_limpios = parsear_datos(datos_input)
            if datos_limpios:
                ic_media = calcular_intervalo_confianza_media(datos_limpios, confianza)
                st.json(ic_media)
                st.success(f"Intervalo: **({ic_media['intervalo'][0]:.4f}, {ic_media['intervalo'][1]:.4f})**")
            else:
                st.warning("Por favor, ingresa datos válidos.")
                
    elif tipo_ic == "Para la Proporción (p)":
        st.subheader("Intervalo de Confianza para la Proporción (p)")
        col1, col2 = st.columns(2)
        conteo = col1.number_input("Número de éxitos (x)", min_value=0, step=1, value=80)
        n_total = col2.number_input("Número total de ensayos (n)", min_value=1, step=1, value=100)
        
        if st.button("Calcular IC para la Proporción"):
            if conteo > n_total:
                st.error("El número de éxitos (x) no puede ser mayor al total de ensayos (n).")
            else:
                ic_prop = calcular_intervalo_confianza_proporcion(conteo, n_total, confianza)
                st.json(ic_prop)
                st.success(f"Intervalo: **({ic_prop['intervalo'][0]:.4f}, {ic_prop['intervalo'][1]:.4f})**")