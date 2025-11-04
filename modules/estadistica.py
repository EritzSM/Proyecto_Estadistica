import numpy as np
from scipy import stats

def calcular_estadisticas_descriptivas(datos):
    data_arr = np.array(datos)
    if data_arr.size == 0:
        return {"error": "El conjunto de datos está vacío."}

    moda_result = stats.mode(data_arr, keepdims=False)

    return {
        "media": np.mean(data_arr),
        "mediana": np.median(data_arr),
        "moda": moda_result.mode,
        "desviacion_estandar": np.std(data_arr, ddof=1),
        "varianza": np.var(data_arr, ddof=1),
        "asimetria": stats.skew(data_arr),
        "curtosis": stats.kurtosis(data_arr),
        "conteo": data_arr.size,
        "min": np.min(data_arr),
        "max": np.max(data_arr)
    }
