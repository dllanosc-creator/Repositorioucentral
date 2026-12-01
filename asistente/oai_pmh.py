"""Cosecha incremental por OAI-PMH.

Por seguridad, escribe en una colección aparte (por defecto `trabajos_grado_oai`)
y no toca tu colección principal. Desde ahí tu script de importación decide qué
fusionar. Para escribir directo en la principal, apunta ASISTENTE_OAI_COLECCION a ella.
"""

from __future__ import annotations

import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections import defaultdict
from datetime import timezone
from typing import Callable, Iterator

from .textos import a_iso, ahora

NS = {"oai": "http://www.openarchives.org/OAI/2.0/", "dc": "http://purl.org/dc/elements/1.1/"}


class OAIError(Exception):
    def __init__(self, codigo: str, mensaje: str = ""):
        super().__init__(f"OAI-PMH {codigo}: {mensaje}".strip())
        self.codigo = codigo


def _fetch_http(url: str, params: dict, timeout: int = 120) -> bytes:
    if not url.lower().startswith(("http://", "https://")):
        raise ValueError("OAI_URL debe empezar por http:// o https://")
    separador = "&" if "?" in url else "?"
    destino = f"{url}{separador}{urllib.parse.urlencode(params)}"
    with urllib.request.urlopen(destino, timeout=timeout) as respuesta:
        return respuesta.read()


def cosechar(
    url: str,
    desde: str | None = None,
    conjunto: str | None = None,
    prefijo: str = "oai_dc",
    fetch: Callable = _fetch_http,
    max_paginas: int = 10000,
) -> Iterator[dict]:
    """Recorre ListRecords siguiendo los resumptionToken. `desde` en formato AAAA-MM-DD."""
    params = {"verb": "ListRecords", "metadataPrefix": prefijo}
    if desde:
        params["from"] = desde
    if conjunto:
        params["set"] = conjunto
    for _ in range(max_paginas):
        raiz = ET.fromstring(fetch(url, params))
        error = raiz.find("oai:error", NS)
        if error is not None:
            if error.get("code") == "noRecordsMatch":
                return
            raise OAIError(error.get("code", "desconocido"), (error.text or "").strip())
        for registro in raiz.iterfind(".//oai:record", NS):
            cabecera = registro.find("oai:header", NS)
            if cabecera is None or cabecera.get("status") == "deleted":
                continue
            campos = defaultdict(list)
            metadatos = registro.find("oai:metadata", NS)
            if metadatos is not None:
                for elemento in metadatos.iter():
                    if elemento.tag.startswith("{" + NS["dc"] + "}"):
                        texto = (elemento.text or "").strip()
                        if texto:
                            campos[elemento.tag.split("}")[1]].append(texto)
            yield {
                "identificador": cabecera.findtext("oai:identifier", namespaces=NS) or "",
                "datestamp": cabecera.findtext("oai:datestamp", namespaces=NS) or "",
                "dc": dict(campos),
            }
        token = (raiz.findtext(".//oai:resumptionToken", namespaces=NS) or "").strip()
        if not token:
            return
        params = {"verb": "ListRecords", "resumptionToken": token}
    raise OAIError("max_paginas", "Se superó el máximo de páginas de la cosecha")


def a_documento(registro: dict, campos: dict) -> dict:
    """Convierte un registro Dublin Core en un documento con los nombres de campo de tu colección."""
    dc = registro["dc"]

    def primero(clave: str) -> str:
        valores = dc.get(clave) or []
        return valores[0] if valores else ""

    fecha = primero("date")
    anio = int(fecha[:4]) if fecha[:4].isdigit() else None
    url = next((v for v in dc.get("identifier", []) if v.lower().startswith(("http://", "https://"))), "")
    return {
        campos["titulo"]: primero("title"),
        campos["resumen"]: " ".join(dc.get("description", [])).strip(),
        campos["subjects"]: list(dc.get("subject", [])),
        campos["autores"]: list(dc.get("creator", [])),
        campos["anio"]: anio,
        campos["url"]: url,
        "id_oai": registro["identificador"],
        "datestamp_oai": registro["datestamp"],
    }


class Cosechador:
    def __init__(self, config, almacen, bitacora, fetch: Callable | None = None, reloj: Callable = ahora):
        self.config = config
        self.almacen = almacen
        self.bitacora = bitacora
        self.fetch = fetch or _fetch_http
        self.reloj = reloj

    def ultima_fecha(self) -> str | None:
        for evento in self.bitacora.ultimos(50, tipo="cosecha_oai"):
            if evento.get("estado") == "ok" and evento.get("hasta"):
                return evento["hasta"]
        return None

    def ejecutar(self, progreso: Callable | None = None) -> str:
        if not self.config.oai_url:
            raise RuntimeError("Falta OAI_URL en el archivo .env (dirección del endpoint OAI-PMH).")
        if self.almacen.coleccion_oai is None:
            raise RuntimeError("No hay colección destino para la cosecha.")
        inicio = self.reloj()
        desde = self.ultima_fecha()
        nuevos = actualizados = 0
        try:
            for registro in cosechar(
                self.config.oai_url,
                desde=desde,
                conjunto=self.config.oai_conjunto or None,
                prefijo=self.config.oai_prefijo,
                fetch=self.fetch,
            ):
                documento = a_documento(registro, self.config.campos)
                resultado = self.almacen.coleccion_oai.update_one(
                    {"id_oai": documento["id_oai"]}, {"$set": documento}, upsert=True
                )
                if getattr(resultado, "upserted_id", None) is not None:
                    nuevos += 1
                else:
                    actualizados += 1
                total = nuevos + actualizados
                if progreso and total % 100 == 0:
                    progreso(f"{total} registros cosechados")
        except Exception as exc:
            self._registrar(inicio, "error", nuevos, actualizados, desde, str(exc))
            raise
        self._registrar(inicio, "ok", nuevos, actualizados, desde, "")
        origen = desde or "el inicio"
        return f"Cosecha OAI-PMH desde {origen}: {nuevos} nuevos y {actualizados} actualizados."

    def _registrar(self, inicio, estado, nuevos, actualizados, desde, error):
        fin = self.reloj()
        self.bitacora.registrar(
            {
                "tipo": "cosecha_oai",
                "estado": estado,
                "inicio": a_iso(inicio),
                "fin": a_iso(fin),
                "duracion_s": (fin - inicio).total_seconds(),
                "nuevos": nuevos,
                "actualizados": actualizados,
                "desde": desde,
                "hasta": inicio.astimezone(timezone.utc).date().isoformat(),
                "error": error,
            }
        )
