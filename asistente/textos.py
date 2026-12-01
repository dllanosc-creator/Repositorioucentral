"""Utilidades de texto y de tiempo compartidas por todo el paquete."""

from __future__ import annotations

import re
import unicodedata
from datetime import datetime


def normalizar(texto) -> str:
    """Minúsculas, sin tildes y con espacios simples ("Año" -> "ano")."""
    texto = unicodedata.normalize("NFKD", str(texto or ""))
    texto = "".join(c for c in texto if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", texto.lower()).strip()


def a_texto(valor) -> str:
    """Convierte None, listas o números en un texto plano."""
    if valor is None:
        return ""
    if isinstance(valor, (list, tuple, set)):
        return " ".join(a_texto(v) for v in valor if v is not None).strip()
    return str(valor).strip()


def miles(n) -> str:
    """1388 -> '1.388' (separador de miles a la española)."""
    return f"{int(n):,}".replace(",", ".")


def pct(parte, total) -> str:
    """78.82 % escrito como '78,82 %'."""
    if not total:
        return "0,00 %"
    return f"{100 * parte / total:.2f}".replace(".", ",") + " %"


def duracion_legible(segundos: float) -> str:
    """Formato de la bitácora de la tesis: '3 d 21 h 25 min'."""
    s = int(round(segundos))
    d, s = divmod(s, 86400)
    h, s = divmod(s, 3600)
    m, s = divmod(s, 60)
    partes = []
    if d:
        partes.append(f"{d} d")
    if h:
        partes.append(f"{h} h")
    if m:
        partes.append(f"{m} min")
    if s or not partes:
        partes.append(f"{s} s")
    return " ".join(partes)


def ahora() -> datetime:
    """Fecha y hora actuales con zona horaria local."""
    return datetime.now().astimezone()


def a_iso(momento: datetime) -> str:
    return momento.isoformat(timespec="seconds")


def de_iso(texto: str) -> datetime:
    return datetime.fromisoformat(texto)
