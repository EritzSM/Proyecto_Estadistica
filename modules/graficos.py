import numpy as np
import matplotlib.pyplot as plt

def generar_visualizaciones(datos, dist_teorica=None):
    data_arr = np.array(datos)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    ax1.hist(data_arr, bins="auto", density=True, alpha=0.7)
    ax2.plot(np.sort(data_arr),
             np.arange(1, len(data_arr)+1) / len(data_arr),
             marker='.', linestyle='none')

    if dist_teorica:
        x = np.linspace(min(data_arr), max(data_arr), 200)
        ax1.plot(x, dist_teorica.pdf(x), 'r-', lw=2)
        ax2.plot(x, dist_teorica.cdf(x), 'r-', lw=2)

    return fig
