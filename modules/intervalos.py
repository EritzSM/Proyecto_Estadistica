import numpy as np
from scipy import stats

def calcular_intervalo_confianza_media(datos, confianza=0.95):
    data_arr = np.array(datos)
    n = len(data_arr)
    if n < 2: return {"error": "Se necesitan al menos 2 datos."}

    media = np.mean(data_arr)
    sem = stats.sem(data_arr)
    intervalo = stats.t.interval(confianza, df=n-1, loc=media, scale=sem)

    return {"media_muestral": media, "intervalo_inferior": intervalo[0], "intervalo_superior": intervalo[1]}

def calcular_intervalo_confianza_proporcion(x, n, confianza=0.95):
    p = x/n
    z = stats.norm.ppf(1 - (1 - confianza)/2)
    margin = z * ((p*(1-p)/n)**0.5)
    return {"proporcion_muestral": p, "intervalo_inferior": p-margin, "intervalo_superior": p+margin}
