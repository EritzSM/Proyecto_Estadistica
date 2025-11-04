import re

def parsear_datos(text_input):
    numeros_str = re.findall(r"[-+]?\d*\.\d+|[-+]?\d+", text_input)
    return [float(d) for d in numeros_str]
