from scipy import stats
import numpy as np

def prueba_bondad_ajuste_chi2(observadas, esperadas):
    obs = np.array(observadas)
    exp = np.array(esperadas)

    # Normalizar las frecuencias esperadas para que sumen igual a las observadas
    total_obs = np.sum(obs)
    total_exp = np.sum(exp)
    if total_exp != 0:
        exp = exp * (total_obs / total_exp)

    chi2, p = stats.chisquare(f_obs=obs, f_exp=exp)

    return {
        "prueba": "Chi-Cuadrado",
        "estadistico_chi2": chi2,
        "p_valor": p,
        "conclusion": "No se rechaza H0" if p >= 0.05 else "Se rechaza H0"
    }
