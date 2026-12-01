"""Búsqueda con los motores que ya usa la app (backend/search_service.py).

Así el chatbot y la pestaña «Explorar y buscar» devuelven lo mismo: usan el mismo
vectorizador TF-IDF (unigramas y bigramas), la misma matriz y los mismos embeddings
guardados en models/. No se reindexa nada.

Cubre el corpus apto para modelado (el que tiene índice en models/), que es un
subconjunto del total de documentos.
"""

from __future__ import annotations

import importlib
import importlib.util
import sys
from pathlib import Path

from .busqueda import Resultado
from .textos import a_texto, normalizar


def importar_servicio(raiz):
    """Importa backend.search_service poniendo la raíz del proyecto en sys.path."""
    raiz = str(Path(raiz))
    if raiz not in sys.path:
        sys.path.insert(0, raiz)
    return importlib.import_module("backend.search_service")


class BuscadorProyecto:
    def __init__(self, servicio, documentos, campos: dict, peso_lexico: float = 0.7, semantico_disponible=None):
        self.servicio = servicio
        self.documentos = list(documentos)
        self.campos = campos
        self.peso_lexico = peso_lexico
        self._por_id = {self._valor(d, "id"): d for d in self.documentos if self._valor(d, "id")}
        if semantico_disponible is None:
            semantico_disponible = _hay_sentence_transformers() and bool(
                getattr(servicio, "TRANSFORMERS_MATRIX_FILE", Path("__no_existe__")).exists()
            )
        self._semantico = bool(semantico_disponible)

    @property
    def tiene_semantico(self) -> bool:
        return self._semantico

    def buscar(self, consulta: str, k: int = 5, modo: str = "lexico", anio=None, programa=None) -> list:
        consulta = (consulta or "").strip()
        if not consulta:
            return []
        if modo in ("semantico", "hibrido") and not self.tiene_semantico:
            raise RuntimeError("No hay un modelo de embeddings disponible para ese modo")
        if modo not in ("lexico", "semantico", "hibrido"):
            raise ValueError(f"Modo de búsqueda desconocido: {modo}")
        tope = max(len(self.documentos), 2000)
        lex = sem = []
        if modo in ("lexico", "hibrido"):
            lex = self._filas(self.servicio.buscar_tfidf(consulta, top_n=tope), anio, programa, solo_positivos=True)
        if modo in ("semantico", "hibrido"):
            sem = self._filas(self.servicio.buscar_transformers(consulta, top_n=tope), anio, programa)
        if modo == "lexico":
            ranking = lex[:k]
        elif modo == "semantico":
            ranking = sem[:k]
        else:
            fusion: dict = {}
            filas: dict = {}
            for pos, fila in enumerate(lex):
                clave = fila["id"]
                filas[clave] = fila
                fusion[clave] = fusion.get(clave, 0.0) + self.peso_lexico / (60 + pos + 1)
            for pos, fila in enumerate(sem):
                clave = fila["id"]
                filas.setdefault(clave, fila)
                fusion[clave] = fusion.get(clave, 0.0) + (1 - self.peso_lexico) / (60 + pos + 1)
            ordenados = sorted(fusion.items(), key=lambda kv: -kv[1])[:k]
            ranking = [dict(filas[c], puntaje=p) for c, p in ordenados]
        return [self._resultado(f, modo) for f in ranking]

    # --- internos -------------------------------------------------------------------

    def _valor(self, doc: dict, clave: str) -> str:
        return a_texto(doc.get(self.campos.get(clave, clave)))

    def _filas(self, df, anio, programa, solo_positivos: bool = False) -> list:
        if df is None or len(df) == 0:
            return []
        filas = []
        for fila in df.to_dict("records"):
            puntaje = float(fila.get("similitud", 0.0) or 0.0)
            if solo_positivos and puntaje <= 0:
                continue
            anio_fila = _anio(fila.get("anio_publicacion"))
            if anio is not None and anio_fila != str(anio):
                continue
            programa_fila = a_texto(fila.get("programa_academico"))
            if programa and normalizar(programa) not in normalizar(programa_fila):
                continue
            filas.append(
                {
                    "id": a_texto(fila.get("id_documento")),
                    "titulo": a_texto(fila.get("titulo")),
                    "programa": programa_fila,
                    "anio": anio_fila,
                    "puntaje": puntaje,
                }
            )
        return filas

    def _resultado(self, fila: dict, modo: str) -> Resultado:
        doc = self._por_id.get(fila["id"], {})
        return Resultado(
            id=fila["id"],
            titulo=fila["titulo"] or "(sin título)",
            programa=fila["programa"],
            anio=fila["anio"],
            url=self._valor(doc, "url"),
            puntaje=fila["puntaje"],
            modo=modo,
        )


def _hay_sentence_transformers() -> bool:
    try:
        return importlib.util.find_spec("sentence_transformers") is not None
    except (ImportError, ValueError):
        return False


def _anio(valor) -> str:
    """2023, 2023.0 o '2023-05-01' -> '2023'. Vacío si no se puede leer."""
    texto = a_texto(valor)
    if not texto or texto.lower() in {"nan", "<na>", "none"}:
        return ""
    try:
        return str(int(float(texto)))
    except ValueError:
        return texto[:4]
