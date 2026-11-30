"""Funciones propias extraídas del notebook tfi_legajo_26216-y-31147.ipynb.

El módulo reúne la lógica que actualmente se usa en el trabajo:
conversión de nombres de países a ISO y el clasificador Naive Bayes
implementado a mano para predecir si el salario supera la mediana.
"""

import math
import random
from collections import Counter

import pandas as pd
import pycountry


_ULTIMO_MODELO = None


def get_iso_code(country_name):
    """Convierte un nombre de país a su código ISO Alpha-3.

    Si pycountry no encuentra coincidencia, devuelve el nombre original.
    """
    try:
        return pycountry.countries.search_fuzzy(country_name)[0].alpha_3
    except Exception:
        return country_name


def entrenar_naive_bayes(
    df,
    mediana_salario,
    objetivo="NivelSalarial",
    predictoras=None,
    semilla=42,
    proporcion_prueba=0.25,
):
    """Entrena el clasificador Naive Bayes usado en el notebook.

    Parameters
    ----------
    df : pandas.DataFrame
        Base limpia con las columnas ConvertedCompYearly, Country, EdLevel y WorkExp.
    mediana_salario : float
        Mediana salarial que define las clases "Sobre mediana" y "Hasta mediana".
    objetivo : str
        Nombre de la variable objetivo.
    predictoras : list[str] | None
        Variables usadas para clasificar. Por defecto usa las del notebook.
    semilla : int
        Semilla de la partición estratificada.
    proporcion_prueba : float
        Proporción de cada clase reservada para prueba.

    Returns
    -------
    dict
        Modelo con las particiones, clases, conteos y vocabularios.
    """
    global _ULTIMO_MODELO

    if predictoras is None:
        predictoras = ["Country", "EdLevel", "GrupoExperiencia"]

    columnas = ["ConvertedCompYearly", "Country", "EdLevel", "WorkExp"]
    df_modelo = df.dropna(subset=columnas).copy()
    df_modelo["GrupoExperiencia"] = pd.cut(
        df_modelo["WorkExp"],
        bins=[-math.inf, 5, 15, math.inf],
        labels=["0–5 años", "6–15 años", "Más de 15 años"],
    )
    df_modelo = df_modelo.dropna(subset=["GrupoExperiencia"]).copy()
    df_modelo[objetivo] = df_modelo["ConvertedCompYearly"].map(
        lambda salario: "Sobre mediana" if salario > mediana_salario else "Hasta mediana"
    )

    por_clase = {
        clase: grupo.to_dict("records")
        for clase, grupo in df_modelo.groupby(objetivo, sort=True, observed=True)
    }

    rng = random.Random(semilla)
    entrenamiento, prueba = [], []
    for clase in sorted(por_clase):
        grupo = por_clase[clase][:]
        rng.shuffle(grupo)
        n_prueba_clase = round(proporcion_prueba * len(grupo))
        prueba.extend(grupo[:n_prueba_clase])
        entrenamiento.extend(grupo[n_prueba_clase:])

    clases = sorted(por_clase)
    conteos_clase = Counter(fila[objetivo] for fila in entrenamiento)
    vocabularios = {
        variable: set(df_modelo[variable].astype(str))
        for variable in predictoras
    }
    conteos_condicionales = {
        clase: {
            variable: Counter(
                str(fila[variable])
                for fila in entrenamiento
                if fila[objetivo] == clase
            )
            for variable in predictoras
        }
        for clase in clases
    }

    modelo = {
        "df_modelo": df_modelo,
        "objetivo": objetivo,
        "predictoras": predictoras,
        "entrenamiento": entrenamiento,
        "prueba": prueba,
        "clases": clases,
        "conteos_clase": conteos_clase,
        "vocabularios": vocabularios,
        "conteos_condicionales": conteos_condicionales,
    }
    _ULTIMO_MODELO = modelo
    return modelo


def predecir(fila, modelo=None):
    """Predice la clase de una fila con el modelo Naive Bayes del notebook.

    Si no se pasa un modelo, usa el último modelo generado por
    entrenar_naive_bayes().
    """
    global _ULTIMO_MODELO

    if modelo is None:
        modelo = _ULTIMO_MODELO
    if modelo is None:
        raise RuntimeError(
            "No hay modelo entrenado. Ejecutá entrenar_naive_bayes() primero."
        )

    clases = modelo["clases"]
    predictoras = modelo["predictoras"]
    conteos_clase = modelo["conteos_clase"]
    vocabularios = modelo["vocabularios"]
    conteos_condicionales = modelo["conteos_condicionales"]
    n_entrenamiento = len(modelo["entrenamiento"])

    puntajes = {}
    for clase in clases:
        puntaje = math.log(conteos_clase[clase] / n_entrenamiento)
        for variable in predictoras:
            valor = str(fila[variable])
            conteo = conteos_condicionales[clase][variable][valor]
            k = len(vocabularios[variable])
            puntaje += math.log((conteo + 1) / (conteos_clase[clase] + k))
        puntajes[clase] = puntaje

    return max(clases, key=lambda clase: (puntajes[clase], clase))
