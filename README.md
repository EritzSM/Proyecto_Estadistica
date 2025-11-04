# 📊 Aplicación de Estadística y Probabilidad

Proyecto final de estadística: Una aplicación interactiva construida con Streamlit para realizar análisis estadísticos, cálculos de probabilidad, pruebas de bondad de ajuste e intervalos de confianza.

## 🚀 Características

- **Estadística Descriptiva**: Calcula media, mediana, moda, desviación estándar, varianza, asimetría, curtosis y genera visualizaciones (histograma, PDF, CDF).
- **Probabilidad y Distribuciones**: Calcula probabilidades y cuantiles para distribuciones como Normal, T-Student, Chi-Cuadrado, F y Uniforme.
- **Pruebas de Bondad de Ajuste**: Realiza la prueba de Kolmogorov-Smirnov para verificar si los datos siguen una distribución específica.
- **Intervalos de Confianza**: Estima intervalos de confianza para la media poblacional o proporción.

## 📋 Requisitos

- Python 3.7 o superior
- Bibliotecas: Streamlit, NumPy, SciPy, Matplotlib, Pandas

## 🛠️ Instalación

### Opción 1: Instalación en Entorno Virtual (Recomendado)

1. Clona o descarga este repositorio.
2. Crea un entorno virtual:
   ```
   python -m venv venv
   ```
3. Activa el entorno virtual:
   - En Windows:
     ```
     venv\Scripts\activate
     ```
   - En macOS/Linux:
     ```
     source venv/bin/activate
     ```
4. Instala las dependencias:
   ```
   pip install -r requirements.txt
   ```

### Opción 2: Instalación Global (Sin Entorno Virtual)

1. Clona o descarga este repositorio.
2. Instala las dependencias directamente:
   ```
   pip install streamlit numpy scipy matplotlib pandas
   ```

**Nota:** Se recomienda usar un entorno virtual para evitar conflictos con otras instalaciones de Python en tu sistema.

## ▶️ Cómo Ejecutar la Aplicación

1. Navega al directorio del proyecto:
   ```
   cd Proyecto_Estadistica
   ```
2. Si usaste entorno virtual, actívalo (ver paso 3 de la instalación).
3. Ejecuta la aplicación con Streamlit:
   ```
   streamlit run app_estadistica.py
   ```
4. Abre tu navegador web y ve a la URL que Streamlit te indique (generalmente `http://localhost:8501`).

## 📖 Uso

- Usa la barra lateral para seleccionar el módulo deseado.
- Ingresa tus datos en los campos de texto proporcionados.
- Haz clic en los botones para calcular y visualizar los resultados.
- Los resultados se muestran en tablas elegantes en lugar de JSON para una mejor legibilidad.



## 📄 Licencia

Este proyecto es de uso educativo.
