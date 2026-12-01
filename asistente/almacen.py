"""Acceso a MongoDB y bitácora de ejecuciones."""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

from .textos import a_iso, ahora


class FuenteCSV:
    """Lee el corpus consolidado que usa la app (data/processed/webapp_documentos_final.csv).

    No necesita MongoDB ni credenciales. Vuelve a leer el archivo si cambia en disco,
    así el asistente ve los datos nuevos cuando termina la fase 6 del pipeline.
    """

    def __init__(self, ruta):
        self.ruta = Path(ruta)
        self._marca = None
        self._cache: list = []

    def documentos(self) -> list:
        if not self.ruta.is_file():
            raise FileNotFoundError(
                f"No encontré el corpus consolidado: {self.ruta}. "
                "Genera el archivo ejecutando la fase 6 (11_preparar_datos_webapp.py)."
            )
        marca = self.ruta.stat().st_mtime
        if marca != self._marca:
            import pandas as pd

            df = pd.read_csv(self.ruta, dtype=str, keep_default_na=False, encoding="utf-8-sig")
            registros = df.to_dict("records")
            for r in registros:
                # El CSV trae las listas como texto con corchetes; las columnas *_texto vienen limpias.
                for lista, limpia in (("subjects", "subjects_texto"), ("autores", "autores_texto")):
                    if r.get(limpia):
                        r[lista] = r[limpia]
            self._cache, self._marca = registros, marca
        return self._cache


def _cliente_mongo(config):
    """Crea el cliente de MongoDB con MONGO_URI o, si no hay, con el módulo db_mongo del proyecto."""
    try:
        from pymongo import MongoClient
    except ImportError as exc:
        raise RuntimeError("Falta pymongo. Instálalo con: pip install pymongo") from exc
    if config.mongo_uri:
        opciones = {"serverSelectionTimeoutMS": 15000}
        try:
            import certifi

            opciones.update(tls=True, tlsCAFile=certifi.where())
        except ImportError:
            pass
        return MongoClient(config.mongo_uri, **opciones)
    ruta = str(config.scripts_dir)
    agregado = ruta not in sys.path
    if agregado:
        sys.path.insert(0, ruta)
    try:
        modulo = importlib.import_module("db_mongo")
    except ImportError as exc:
        raise RuntimeError(
            "No encontré MONGO_URI ni el módulo db_mongo del proyecto. "
            "Define MONGO_URI en el archivo .env."
        ) from exc
    finally:
        if agregado and ruta in sys.path:
            sys.path.remove(ruta)
    return modulo.crear_cliente()


class Almacen:
    """Datos del asistente: corpus (CSV o MongoDB) y colecciones de MongoDB para bitácora y cosecha."""

    def __init__(self, config, coleccion=None, coleccion_oai=None, coleccion_bitacora=None, fuente=None):
        self.config = config
        self.coleccion = coleccion
        self.coleccion_oai = coleccion_oai
        self.coleccion_bitacora = coleccion_bitacora
        self.fuente = fuente

    @classmethod
    def conectar(cls, config, fuente=None) -> "Almacen":
        """Conecta con MongoDB. Si `fuente` es un FuenteCSV, el corpus se lee de ahí."""
        cliente = _cliente_mongo(config)
        cliente.admin.command("ping")
        db = cliente[config.db_name]
        return cls(
            config, db[config.coleccion], db[config.coleccion_oai], db[config.coleccion_bitacora], fuente=fuente
        )

    @classmethod
    def solo_csv(cls, config) -> "Almacen":
        """Modo sin MongoDB: solo consulta y búsqueda sobre el CSV de la app."""
        return cls(config, fuente=FuenteCSV(config.corpus_csv))

    @property
    def tiene_mongo(self) -> bool:
        return self.coleccion is not None

    def documentos(self) -> list:
        """Trae los documentos con los campos que usa el asistente."""
        if self.fuente is not None:
            return self.fuente.documentos()
        if self.coleccion is None:
            raise RuntimeError("No hay fuente de datos: ni CSV ni MongoDB.")
        proyeccion = {nombre: 1 for nombre in set(self.config.campos.values())}
        return [dict(d) for d in self.coleccion.find({}, proyeccion)]


class Bitacora:
    """Registro de ejecuciones. Usa MongoDB si está disponible y un archivo JSONL como respaldo."""

    def __init__(self, coleccion=None, ruta=None):
        if coleccion is None and ruta is None:
            raise ValueError("La bitácora necesita una colección de MongoDB, un archivo o ambos")
        self.coleccion = coleccion
        self.ruta = Path(ruta) if ruta else None

    def registrar(self, evento: dict) -> None:
        evento = dict(evento)
        evento.setdefault("registrado", a_iso(ahora()))
        if self.coleccion is not None:
            try:
                self.coleccion.insert_one(dict(evento))
                return
            except Exception:
                if self.ruta is None:
                    raise
        self._escribir_archivo(evento)

    def ultimos(self, n: int = 5, tipo: str | None = None) -> list:
        eventos = self._leer()
        if tipo:
            eventos = [e for e in eventos if e.get("tipo") == tipo]
        eventos.sort(key=lambda e: e.get("inicio") or e.get("registrado") or "")
        return eventos[-n:][::-1]

    def _escribir_archivo(self, evento: dict) -> None:
        self.ruta.parent.mkdir(parents=True, exist_ok=True)
        with self.ruta.open("a", encoding="utf-8") as f:
            f.write(json.dumps(evento, ensure_ascii=False, default=str) + "\n")

    def _leer(self) -> list:
        if self.coleccion is not None:
            try:
                return [dict(d) for d in self.coleccion.find({}, {"_id": 0})]
            except Exception:
                if self.ruta is None:
                    raise
        eventos = []
        if self.ruta and self.ruta.is_file():
            for linea in self.ruta.read_text(encoding="utf-8").splitlines():
                try:
                    eventos.append(json.loads(linea))
                except json.JSONDecodeError:
                    continue
        return eventos
