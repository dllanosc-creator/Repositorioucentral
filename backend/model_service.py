import pandas as pd

from backend.data_service import (
    cargar_comparacion_vectorizaciones,
    cargar_evaluacion_tfidf,
    cargar_evaluacion_transformers,
    cargar_evaluacion_kmeans,
    cargar_topicos_nmf,
    cargar_resumen_clusters,
    cargar_terminos_clusters,
    cargar_programas_clusters,
    cargar_kmeans_por_k_documentos,
    cargar_kmeans_por_k_resumen,
    cargar_kmeans_por_k_terminos,
    cargar_kmeans_por_k_programas,
)


# ============================================================
# MÉTRICAS PRINCIPALES DE RECUPERACIÓN
# ============================================================

def obtener_comparacion_modelos():
    """
    Devuelve una tabla homogénea con las métricas principales
    de los modelos evaluados.

    Los valores corresponden a la evaluación definitiva del
    corpus metadata_v3_final.
    """

    return pd.DataFrame(
        {
            "modelo": [
                "Count unigramas",
                "TF-IDF unigramas",
                "TF-IDF uni + bigramas",
                "Transformers",
            ],
            "precision_5": [
                0.2108,
                0.2316,
                0.2501,
                0.1152,
            ],
            "mrr": [
                0.4236,
                0.4390,
                0.4757,
                0.2596,
            ],
            "ndcg_10": [
                0.3097,
                0.3364,
                0.3796,
                0.1657,
            ],
            "hitrate_10": [
                0.6957,
                0.7378,
                0.7852,
                0.4796,
            ],
        }
    )


# ============================================================
# MEJOR MODELO POR MÉTRICA
# ============================================================

def obtener_mejor_modelo(metrica):
    """
    Retorna el modelo con mayor desempeño para una métrica.

    Métricas disponibles:
    - precision_5
    - mrr
    - ndcg_10
    - hitrate_10
    """

    comparacion = obtener_comparacion_modelos()

    if metrica not in comparacion.columns:
        raise ValueError(
            f"Métrica no válida: {metrica}"
        )

    fila = (
        comparacion
        .sort_values(
            metrica,
            ascending=False,
        )
        .iloc[0]
    )

    return {
        "modelo": fila["modelo"],
        "metrica": metrica,
        "valor": float(fila[metrica]),
    }


# ============================================================
# EVALUACIÓN TF-IDF
# ============================================================

def obtener_evaluacion_tfidf():
    """
    Carga la evaluación detallada de TF-IDF.
    """

    return cargar_evaluacion_tfidf()


# ============================================================
# EVALUACIÓN TRANSFORMERS
# ============================================================

def obtener_evaluacion_transformers():
    """
    Carga la evaluación del modelo Transformer.
    """

    return cargar_evaluacion_transformers()


# ============================================================
# COMPARACIÓN DE VECTORIZACIONES
# ============================================================

def obtener_comparacion_vectorizaciones():
    """
    Carga los resultados de Count Vectorizer y TF-IDF.
    """

    return cargar_comparacion_vectorizaciones()


# ============================================================
# KMEANS
# ============================================================

def obtener_evaluacion_kmeans():
    """
    Carga los resultados de evaluación para los diferentes
    valores de k probados.
    """

    return cargar_evaluacion_kmeans()


def obtener_mejor_kmeans():
    """
    Identifica el valor de k con mayor coeficiente de silueta.
    """

    df = cargar_evaluacion_kmeans()

    if df.empty:
        return None

    columna_k = None

    for candidato in [
        "k",
        "n_clusters",
    ]:
        if candidato in df.columns:
            columna_k = candidato
            break

    columna_silueta = None

    for candidato in [
        "silhouette_coseno",
        "silhouette",
        "silhouette_score",
    ]:
        if candidato in df.columns:
            columna_silueta = candidato
            break

    if (
        columna_k is None
        or columna_silueta is None
    ):
        return None

    fila = (
        df
        .sort_values(
            columna_silueta,
            ascending=False,
        )
        .iloc[0]
    )

    return {
        "k": int(fila[columna_k]),
        "silhouette": float(
            fila[columna_silueta]
        ),
    }


# ============================================================
# CLÚSTERES KMEANS
# ============================================================

def obtener_resumen_clusters():
    """
    Información resumida de los clústeres finales.
    """

    return cargar_resumen_clusters()


def obtener_terminos_clusters():
    """
    Términos representativos de cada clúster.
    """

    return cargar_terminos_clusters()


def obtener_programas_clusters():
    """
    Distribución de programas académicos por clúster.
    """

    return cargar_programas_clusters()


# ============================================================
# CLÚSTERES PARA CADA k (selector de k)
# ============================================================

def obtener_k_disponibles():
    """
    Valores de k para los que existen clústeres precalculados.
    Lista vacía si aún no se ejecutó
    src/12_precalcular_kmeans_por_k.py.
    """

    resumen = cargar_kmeans_por_k_resumen()

    if resumen.empty:
        return []

    return sorted(
        int(k)
        for k in resumen["k"].unique()
    )


def obtener_metricas_k(k):
    """
    Métricas de validación (Silhouette, Davies-Bouldin,
    Calinski-Harabasz y tamaños) del k indicado, tomadas de
    evaluacion_kmeans.csv. Retorna None si no existen.
    """

    evaluacion = cargar_evaluacion_kmeans()

    if evaluacion.empty or "k" not in evaluacion.columns:
        return None

    fila = evaluacion[
        evaluacion["k"] == k
    ]

    if fila.empty:
        return None

    return fila.iloc[0].to_dict()


def obtener_clusters_por_k(k, top_terminos=15):
    """
    Tarjetas de clústeres para el k indicado: una fila por
    clúster, ordenada de mayor a menor número de documentos,
    con sus términos principales y sus programas principales.
    """

    resumen = cargar_kmeans_por_k_resumen()
    terminos = cargar_kmeans_por_k_terminos()
    programas = cargar_kmeans_por_k_programas()

    if resumen.empty:
        return []

    resumen = (
        resumen[resumen["k"] == k]
        .sort_values(
            "documentos",
            ascending=False,
        )
    )

    tarjetas = []

    for _, fila in resumen.iterrows():

        cluster = int(fila["cluster_kmeans"])

        lista_terminos = (
            terminos[
                (terminos["k"] == k)
                & (terminos["cluster_kmeans"] == cluster)
            ]
            .sort_values("ranking")
            .head(top_terminos)["termino"]
            .tolist()
            if not terminos.empty
            else []
        )

        lista_programas = (
            programas[
                (programas["k"] == k)
                & (programas["cluster_kmeans"] == cluster)
            ]
            .sort_values("ranking_cluster")
            [["programa_academico", "documentos"]]
            .to_dict("records")
            if not programas.empty
            else []
        )

        datos = fila.to_dict()

        datos["cluster_kmeans"] = cluster
        datos["terminos"] = lista_terminos
        datos["programas_principales"] = lista_programas

        tarjetas.append(datos)

    return tarjetas


def asignar_clusters_k(df, k):
    """
    Devuelve una copia de df donde la columna nombre_topico pasa a
    ser el clúster K-Means del k indicado («Clúster 3 · términos»).
    La temática NMF original se conserva en tematica_nmf. Los
    documentos que no se modelaron quedan como
    «Sin tópico asignado».

    Así las páginas que ya trabajan con nombre_topico (tarjetas,
    gráficos y tablas) funcionan igual con cualquier k.
    """

    documentos = cargar_kmeans_por_k_documentos()
    resumen = cargar_kmeans_por_k_resumen()

    if (
        documentos.empty
        or resumen.empty
        or "id_documento" not in df.columns
    ):
        return df

    asignacion = documentos[
        documentos["k"] == k
    ][
        [
            "id_documento",
            "cluster_kmeans",
        ]
    ].rename(
        columns={
            "cluster_kmeans": "_cluster_k"
        }
    )

    nombres = {
        int(fila["cluster_kmeans"]): (
            f"Clúster {int(fila['cluster_kmeans'])} · "
            f"{fila['etiqueta_terminos']}"
        )
        for _, fila in resumen[
            resumen["k"] == k
        ].iterrows()
    }

    resultado = df.copy()

    resultado["id_documento"] = (
        resultado["id_documento"].astype(str)
    )

    resultado = resultado.merge(
        asignacion,
        on="id_documento",
        how="left",
    )

    if "nombre_topico" in resultado.columns:

        resultado["tematica_nmf"] = (
            resultado["nombre_topico"]
        )

    resultado["nombre_topico"] = (
        resultado["_cluster_k"]
        .map(nombres)
        .fillna("Sin tópico asignado")
    )

    return resultado.drop(
        columns=["_cluster_k"]
    )


# ============================================================
# NMF
# ============================================================

def obtener_topicos_nmf():
    """
    Carga los términos y pesos de los tópicos NMF.
    """

    return cargar_topicos_nmf()


# ============================================================
# INTERPRETACIÓN GENERAL DEL MODELO
# ============================================================

def obtener_resumen_modelado():
    """
    Retorna las decisiones metodológicas principales
    utilizadas por la aplicación.
    """

    mejor_tfidf = obtener_mejor_modelo(
        "hitrate_10"
    )

    mejor_k = obtener_mejor_kmeans()

    return {
        "modelo_recuperacion_principal":
            "TF-IDF uni + bigramas",

        "modelo_semantico_complementario":
            "Sentence Transformers",

        "hitrate_10_principal":
            mejor_tfidf["valor"],

        "numero_topicos_nmf":
            9,

        "kmeans_seleccionado":
            (
                mejor_k["k"]
                if mejor_k
                else 9
            ),

        "silhouette_kmeans":
            (
                mejor_k["silhouette"]
                if mejor_k
                else None
            ),

        "interpretacion_kmeans":
            (
                "El clustering presenta solapamiento entre "
                "grupos, por lo que debe interpretarse como "
                "una estructura exploratoria."
            ),

        "interpretacion_nmf":
            (
                "NMF se utiliza como representación temática "
                "interpretable del corpus."
            ),
    }