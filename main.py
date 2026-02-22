"""
Netflix Recommendation System PRO
Autor: Damián

Sistema de recomendación basado en similitud de contenido
utilizando TF-IDF y similitud coseno.
"""

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# -------------------------------------
# CARGA Y PREPARACIÓN DE DATOS
# -------------------------------------

def cargar_datos(ruta_archivo: str) -> pd.DataFrame:
    try:
        df = pd.read_csv(ruta_archivo)

        columnas = ['title', 'director', 'cast', 'listed_in', 'description']
        df[columnas] = df[columnas].fillna('')

        df['features'] = (
            df['director'] + ' ' +
            df['cast'] + ' ' +
            df['listed_in'] + ' ' +
            df['description']
        )

        return df

    except FileNotFoundError:
        print("❌ No se encontró el archivo CSV.")
        return None


# -------------------------------------
# MOTOR DE RECOMENDACIÓN
# -------------------------------------

def crear_matriz_similitud(df: pd.DataFrame):
    tfidf = TfidfVectorizer(stop_words='english')
    matriz = tfidf.fit_transform(df['features'])
    similitud = cosine_similarity(matriz, matriz)
    return similitud


def recomendar(titulo: str, df: pd.DataFrame, similitud):
    df['title_lower'] = df['title'].str.lower()

    if titulo.lower() not in df['title_lower'].values:
        return None

    idx = df[df['title_lower'] == titulo.lower()].index[0]

    puntajes = list(enumerate(similitud[idx]))
    puntajes = sorted(puntajes, key=lambda x: x[1], reverse=True)

    top_5 = puntajes[1:6]
    indices = [i[0] for i in top_5]

    return df['title'].iloc[indices]


# -------------------------------------
# PROGRAMA PRINCIPAL
# -------------------------------------

def main():
    print("===================================")
    print(" NETFLIX RECOMMENDER SYSTEM PRO")
    print("===================================")

    archivo = "netflix_titles.csv"

    df = cargar_datos(archivo)

    if df is None:
        return

    print("Procesando datos... (puede tardar unos segundos)")
    similitud = crear_matriz_similitud(df)

    titulo_usuario = input("\nEscribe una película o serie que te guste: ")

    recomendaciones = recomendar(titulo_usuario, df, similitud)

    if recomendaciones is None:
        print("❌ Título no encontrado en la base de datos.")
    else:
        print("\nSi te gustó esa, deberías ver:")
        for i, peli in enumerate(recomendaciones, 1):
            print(f"{i}. {peli}")


if __name__ == "__main__":
    main()