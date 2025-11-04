from scipy import stats

def calcular_probabilidad(dist_obj, x1, x2=None):
    if x2 is None:
        return {
            f"P(X <= {x1})": dist_obj.cdf(x1),
            f"P(X >= {x1})": dist_obj.sf(x1)
        }
    else:
        a, b = min(x1, x2), max(x1, x2)
        return {
            f"P({a} <= X <= {b})": dist_obj.cdf(b) - dist_obj.cdf(a)
        }

def calcular_cuantil(dist_obj, q):
    return dist_obj.ppf(q)
