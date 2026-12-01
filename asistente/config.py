"""Configuración del asistente.

Todo se ajusta con variables de entorno (archivo .env en la raíz del proyecto)
y con pipeline.json, sin tocar el código.
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

PAQUETE = Path(__file__).resolve().parent
RAIZ_PROYECTO = PAQUETE.parent

# Nombre del campo (en MongoDB y en webapp_documentos_final.csv) para cada dato
# que usa el asistente. Son los nombres reales de tus scripts 00, 01, 03, 04b y 11.
# Si algún día los cambias, ajústalos con ASISTENTE_CAMPOS (JSON).
CAMPOS_POR_DEFECTO = {
    "id": "id_documento",
    "titulo": "titulo",
    "resumen": "resumen",
    "subjects": "subjects",
    "autores": "autores",
    "programa": "programa_academico",
    "facultad": "facultad",
    "anio": "anio_publicacion",
    "url": "url_consulta",
    "texto": "texto_limpio_v2",
    "topico": "nombre_topico",
    "topico_id": "topico_nmf",
}

RUTA_CORPUS_CSV = Path("data") / "processed" / "webapp_documentos_final.csv"
RUTA_TOPICOS_CSV = Path("data") / "processed" / "topicos_nmf.csv"


def detectar_python(raiz: Path) -> str:
    """Prefiere el entorno virtual del proyecto (.venv) para que los scripts vean sus paquetes."""
    for relativa in (Path(".venv") / "Scripts" / "python.exe", Path(".venv") / "bin" / "python"):
        candidato = raiz / relativa
        if candidato.is_file():
            return str(candidato)
    return sys.executable


@dataclass(frozen=True)
class Fase:
    id: int
    nombre: str
    scripts: tuple = ()
    larga: bool = False


@dataclass
class Config:
    mongo_uri: str = ""
    db_name: str = "repositorio_uc"
    coleccion: str = "trabajos_grado"
    coleccion_bitacora: str = "bitacora_automatizacion"
    coleccion_oai: str = "trabajos_grado_oai"
    oai_url: str = ""
    oai_prefijo: str = "oai_dc"
    oai_conjunto: str = ""
    raiz: Path = RAIZ_PROYECTO
    scripts_dir: Path = RAIZ_PROYECTO / "src"
    datos_dir: Path = PAQUETE / "data"
    python: str = sys.executable
    corpus_csv: Path = RAIZ_PROYECTO / RUTA_CORPUS_CSV
    topicos_csv: Path = RAIZ_PROYECTO / RUTA_TOPICOS_CSV
    fuente_corpus: str = "csv"  # csv (el mismo que usa la app) | mongo
    campos: dict = field(default_factory=lambda: dict(CAMPOS_POR_DEFECTO))
    fases: tuple = ()
    plan_actualizacion: tuple = (1, 2, 3, 4, 5, 6)
    timeout_horas: float = 168.0
    admin_password: str | None = None
    usar_semantico: bool = False
    usar_backend: bool = True  # buscar con backend/search_service.py (los mismos índices que la app)
    modelo_embeddings: str = "paraphrase-multilingual-MiniLM-L12-v2"

    def fase(self, fase_id: int):
        for f in self.fases:
            if f.id == fase_id:
                return f
        return None

    @classmethod
    def desde_entorno(cls, cargar_env: bool = True) -> "Config":
        if cargar_env:
            try:
                import logging

                from dotenv import load_dotenv

                # Si el .env tiene líneas que no son NOMBRE=valor, python-dotenv avisa una por una.
                # Aquí solo importan las variables que sí se leen, así que se silencia ese ruido.
                logging.getLogger("dotenv.main").setLevel(logging.ERROR)
                load_dotenv(RAIZ_PROYECTO / ".env", override=False)
            except ImportError:
                pass
        e = os.environ
        raiz = Path(e.get("ASISTENTE_RAIZ", str(RAIZ_PROYECTO)))
        cfg = cls(
            mongo_uri=e.get("MONGO_URI", ""),
            db_name=e.get("DB_NAME", "repositorio_uc"),
            coleccion=e.get("COLLECTION_NAME", "trabajos_grado"),
            coleccion_bitacora=e.get("ASISTENTE_COLECCION_BITACORA", "bitacora_automatizacion"),
            coleccion_oai=e.get("ASISTENTE_OAI_COLECCION", "trabajos_grado_oai"),
            oai_url=e.get("OAI_URL", ""),
            oai_prefijo=e.get("OAI_PREFIJO", "oai_dc"),
            oai_conjunto=e.get("OAI_CONJUNTO", ""),
            raiz=raiz,
            scripts_dir=Path(e.get("ASISTENTE_SCRIPTS_DIR", str(raiz / "src"))),
            datos_dir=Path(e.get("ASISTENTE_DATOS_DIR", str(PAQUETE / "data"))),
            python=e.get("ASISTENTE_PYTHON") or detectar_python(raiz),
            corpus_csv=Path(e.get("ASISTENTE_CORPUS_CSV", str(raiz / RUTA_CORPUS_CSV))),
            topicos_csv=Path(e.get("ASISTENTE_TOPICOS_CSV", str(raiz / RUTA_TOPICOS_CSV))),
            fuente_corpus=e.get("ASISTENTE_FUENTE", "csv").strip().lower(),
            timeout_horas=float(e.get("ASISTENTE_TIMEOUT_HORAS", "168")),
            admin_password=e.get("ASISTENTE_ADMIN_PASSWORD") or None,
            usar_semantico=_como_bool(e.get("ASISTENTE_USAR_SEMANTICO", "0")),
            usar_backend=_como_bool(e.get("ASISTENTE_USAR_BACKEND", "1")),
            modelo_embeddings=e.get(
                "ASISTENTE_MODELO_EMBEDDINGS", "paraphrase-multilingual-MiniLM-L12-v2"
            ),
        )
        extra = e.get("ASISTENTE_CAMPOS")
        if extra:
            try:
                cfg.campos.update(json.loads(extra))
            except json.JSONDecodeError as exc:
                raise ValueError(f"ASISTENTE_CAMPOS no es un JSON válido: {exc}") from exc
        ruta_pipeline = Path(e.get("ASISTENTE_PIPELINE_JSON", str(PAQUETE / "pipeline.json")))
        if ruta_pipeline.is_file():
            cfg.fases, cfg.plan_actualizacion = cargar_pipeline(ruta_pipeline, cfg.plan_actualizacion)
        return cfg


def cargar_pipeline(ruta: Path, plan_por_defecto: tuple = (1, 2, 3, 4, 5, 6)):
    """Lee pipeline.json y devuelve (fases, plan_actualizacion)."""
    datos = json.loads(Path(ruta).read_text(encoding="utf-8"))
    fases = tuple(
        Fase(
            id=int(f["id"]),
            nombre=f.get("nombre", f"Fase {f['id']}"),
            scripts=tuple(f.get("scripts", [])),
            larga=bool(f.get("larga", False)),
        )
        for f in datos.get("fases", [])
    )
    plan = tuple(int(i) for i in datos.get("plan_actualizacion", plan_por_defecto))
    return fases, plan


def _como_bool(valor: str) -> bool:
    return str(valor).strip().lower() in {"1", "true", "si", "sí", "yes", "y"}
