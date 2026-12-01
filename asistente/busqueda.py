"""Búsqueda sobre el corpus: TF-IDF (unigramas y bigramas) y, opcionalmente, embeddings.

En la tesis TF-IDF con unigramas y bigramas superó a Sentence Transformers
(HitRate@10 de 0,7852 frente a 0,479), por eso el modo por defecto es léxico y
el híbrido da más peso al léxico.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .textos import a_texto, normalizar


@dataclass
class Resultado:
    id: str
    titulo: str
    programa: str
    anio: str
    url: str
    puntaje: float
    modo: str


def cargar_embedder(nombre_modelo: str):
    """Devuelve una función textos -> matriz. Lanza ImportError si falta sentence-transformers."""
    from sentence_transformers import SentenceTransformer

    modelo = SentenceTransformer(nombre_modelo)

    def embeber(textos):
        return modelo.encode(list(textos), normalize_embeddings=True, show_progress_bar=False)

    return embeber


class Buscador:
    def __init__(self, documentos, campos: dict, embedder=None, peso_lexico: float = 0.7):
        self.documentos = list(documentos)
        self.campos = campos
        self.embedder = embedder
        self.peso_lexico = peso_lexico
        self.textos = [self._texto(d) for d in self.documentos]
        self._vec = None
        self._matriz = None
        self._emb = None
        if any(t.strip() for t in self.textos):
            from sklearn.feature_extraction.text import TfidfVectorizer

            vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, strip_accents="unicode")
            try:
                self._matriz = vec.fit_transform(self.textos)
                self._vec = vec
            except ValueError:  # vocabulario vacío
                self._vec = None

    @property
    def listo(self) -> bool:
        return self._vec is not None

    @property
    def tiene_semantico(self) -> bool:
        return self.embedder is not None

    def buscar(self, consulta: str, k: int = 5, modo: str = "lexico", anio=None, programa=None) -> list:
        consulta = (consulta or "").strip()
        if not consulta or not self.documentos:
            return []
        if modo in ("semantico", "hibrido") and not self.tiene_semantico:
            raise RuntimeError("No hay un modelo de embeddings cargado para ese modo")
        mascara = self._mascara(anio, programa)
        if not mascara.any():
            return []
        lex = self._puntajes_lexicos(consulta)
        if modo == "lexico":
            orden = self._orden(lex, mascara)[:k]
            ranking = [(int(i), float(lex[i])) for i in orden]
        elif modo == "semantico":
            sem = self._puntajes_semanticos(consulta)
            orden = self._orden(sem, mascara)[:k]
            ranking = [(int(i), float(sem[i])) for i in orden]
        elif modo == "hibrido":
            sem = self._puntajes_semanticos(consulta)
            fusion: dict = {}
            for pos, i in enumerate(self._orden(lex, mascara)):
                fusion[int(i)] = fusion.get(int(i), 0.0) + self.peso_lexico / (60 + pos + 1)
            for pos, i in enumerate(self._orden(sem, mascara)):
                fusion[int(i)] = fusion.get(int(i), 0.0) + (1 - self.peso_lexico) / (60 + pos + 1)
            ranking = sorted(fusion.items(), key=lambda kv: -kv[1])[:k]
        else:
            raise ValueError(f"Modo de búsqueda desconocido: {modo}")
        return [self._resultado(i, puntaje, modo) for i, puntaje in ranking]

    # --- internos -----------------------------------------------------------------

    def _valor(self, doc: dict, clave: str) -> str:
        return a_texto(doc.get(self.campos.get(clave, clave)))

    def _texto(self, doc: dict) -> str:
        texto = self._valor(doc, "texto")
        if texto:
            return texto
        partes = [self._valor(doc, "titulo"), self._valor(doc, "resumen"), self._valor(doc, "subjects")]
        return " ".join(p for p in partes if p)

    def _mascara(self, anio, programa) -> np.ndarray:
        mascara = np.ones(len(self.documentos), dtype=bool)
        for i, doc in enumerate(self.documentos):
            if anio is not None and self._valor(doc, "anio")[:4] != str(anio):
                mascara[i] = False
            if programa and normalizar(programa) not in normalizar(self._valor(doc, "programa")):
                mascara[i] = False
        return mascara

    def _puntajes_lexicos(self, consulta: str) -> np.ndarray:
        if not self.listo:
            return np.zeros(len(self.documentos))
        q = self._vec.transform([consulta])
        return (self._matriz @ q.T).toarray().ravel()

    def _puntajes_semanticos(self, consulta: str) -> np.ndarray:
        if self._emb is None:
            self._emb = self._normalizar_filas(np.asarray(self.embedder(self.textos), dtype=float))
        q = self._normalizar_filas(np.asarray(self.embedder([consulta]), dtype=float))
        return self._emb @ q[0]

    @staticmethod
    def _normalizar_filas(matriz: np.ndarray) -> np.ndarray:
        normas = np.linalg.norm(matriz, axis=1, keepdims=True)
        normas[normas == 0] = 1.0
        return matriz / normas

    @staticmethod
    def _orden(puntajes: np.ndarray, mascara: np.ndarray) -> np.ndarray:
        idx = np.where(mascara & (puntajes > 0))[0]
        return idx[np.argsort(-puntajes[idx], kind="stable")]

    def _resultado(self, i: int, puntaje: float, modo: str) -> Resultado:
        doc = self.documentos[i]
        return Resultado(
            id=self._valor(doc, "id") or a_texto(doc.get("_id", i)),
            titulo=self._valor(doc, "titulo") or "(sin título)",
            programa=self._valor(doc, "programa"),
            anio=self._valor(doc, "anio")[:4],
            url=self._valor(doc, "url"),
            puntaje=puntaje,
            modo=modo,
        )
