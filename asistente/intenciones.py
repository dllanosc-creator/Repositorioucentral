"""Interpreta mensajes en español y los convierte en acciones.

Es un enrutador por reglas: no usa un modelo de lenguaje, así que es gratuito,
predecible y seguro para lanzar procesos. Si más adelante quieres un enrutador
con LLM, solo hay que reemplazar `interpretar` por otra función que devuelva `Accion`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .textos import normalizar


@dataclass(frozen=True)
class Accion:
    nombre: str
    args: dict = field(default_factory=dict)


_SI = re.compile(r"^(si|sii+|confirmo|confirmar|confirmado|dale|adelante|ok|okay|claro|hazlo|ejecutalo|procede|de acuerdo)\b")
_NO = re.compile(r"^(no|nop|cancela|cancelar|cancelalo|olvidalo|mejor no|detente|alto)\b")
_HOLA = re.compile(r"^(hola|buenas( tardes| noches| dias)?|buenos dias|hey|saludos)\b[\s,.!]*")
_AYUDA = re.compile(r"\b(ayuda|ayudame|que puedes|que sabes|que haces|como funcionas|comandos)\b")
_ELIMINAR_PROG = re.compile(
    r"\b(cancela|cancelar|elimina|eliminar|borra|borrar|quita|quitar)\b.*\bprogramacion\s*(?:numero\s*|no\.?\s*|#\s*)?(\d+)"
)
_LISTAR_PROG = re.compile(r"\b(programaciones|programado|programadas|agendado|agendadas|tareas programadas)\b")
_VERBO_PROGRAMAR = re.compile(r"\b(programa|programar|programame|agenda|agendar|agendame|automatiza|automatizar)\b")
_ESTADO_PROCESO = re.compile(
    r"\b(como va|en que va|como vamos|sigue corriendo|ya termino|bitacora|historial|ultimas ejecuciones|ejecuciones recientes)\b"
    r"|estado (?:del|de la|de las|de los) (?:proceso|procesos|ejecucion|ejecuciones|pipeline|trabajo)"
)
_VERBOS_EJECUTAR = re.compile(
    r"\b(ejecuta|ejecutar|ejecutame|corre|correr|lanza|lanzar|inicia|iniciar|actualiza|actualizar|actualizame"
    r"|trae|traer|cosecha|cosechar|procesa|procesar|dispara)\b"
)
_FASE = re.compile(r"\bfase\s*(\d+)\b")
_COSECHA = re.compile(
    r"\b(cosecha|cosechar|oai|oai-pmh|oaipmh|trabajos nuevos|registros nuevos|documentos nuevos"
    r"|nuevos trabajos|nuevos registros|nuevos documentos)\b"
)
_PIPELINE = re.compile(r"\b(pipeline|proceso|procesos|todo|repositorio|actualizacion|completo|completa|flujo)\b")
_ACTUALIZA = re.compile(r"\b(actualiza|actualizar|actualizame)\b")
_CORPUS = re.compile(
    r"\b(cuantos|cuantas)\b.*\b(documentos|trabajos|registros|tesis|productos)\b"
    r"|\b(cuantos|cuantas)\b.*\b(no tienen|sin|faltan|les falta|incompletos)\b"
    r"|\b(estado|resumen|panorama|radiografia|volumetria|estadisticas?)\b.*\b(corpus|repositorio|coleccion|base)\b"
    r"|\b(corpus|volumetria|completitud|cobertura)\b"
    r"|\bsin resumen\b"
    r"|\bpor (programa|programas|ano|anos|anio|anios|facultad|facultades)\b"
)
_GUARDA_CORPUS = re.compile(r"\b(sobre|acerca de|relacionad[oa]s?)\b")
_EMPIEZA_BUSCAR = re.compile(
    r"^(busca|buscar|buscame|encuentra|encuentrame|encontrar|muestrame|muestra|dame|recomienda|recomiendame|quiero ver|necesito)\b"
)
_FRASE_BUSCAR = re.compile(
    r"\b(documentos|trabajos|tesis|investigaciones|proyectos|estudios|articulos)\s+(sobre|de|acerca de|relacionad[oa]s? con|que traten? de)\b"
)
_PALABRAS_TEMA = {
    "tematica", "tematicas", "tema", "temas", "topico", "topicos", "linea", "lineas", "area", "areas",
    "investigacion", "investigaciones",
}
_RELLENO_TEMA = {
    "mas", "populares", "popular", "frecuentes", "frecuente", "comunes", "comun", "principales", "principal",
    "importantes", "predominantes", "grandes", "de", "del", "la", "las", "los", "el", "un", "una", "cuales", "cual",
    "son", "es", "que", "hay", "en", "corpus", "repositorio", "se", "investigan", "investiga", "muestrame",
    "muestra", "dame", "dime", "quiero", "ver", "top", "por", "favor", "trabajos", "grado", "tesis", "documentos",
    "con", "mayor", "mayores", "numero", "cantidad", "abordan", "tratan", "y", "o", "tienen", "tiene", "existen",
    "existe", "cuantos", "cuantas", "estudiadas", "analizadas", "encuentran",
}
_RELLENO_ANIO = {
    "documentos", "documento", "trabajos", "trabajo", "tesis", "de", "del", "en", "el", "la", "los", "las", "ano",
    "anio", "hay", "cuantos", "cuantas", "publicados", "publicadas", "por", "favor", "dame", "muestrame",
    "muestra", "ver", "quiero", "dime", "durante", "para", "existen", "tiene", "tienen", "y", "un", "una", "total",
    "numero", "cantidad", "que", "se",
}
_INICIO_VACIO = {
    "busca", "buscar", "buscame", "encuentra", "encuentrame", "encontrar", "muestrame", "muestra", "dame",
    "recomienda", "recomiendame", "quiero", "ver", "necesito", "documentos", "documento", "trabajos", "trabajo",
    "tesis", "investigaciones", "proyectos", "estudios", "articulos", "grado", "de", "del", "la", "el", "los",
    "las", "un", "una", "unos", "unas", "por", "favor", "me", "sobre", "acerca", "relacionados", "relacionado",
    "con", "algo", "todo", "todos", "que", "hay", "traten", "trate", "hablen",
    "tema", "temas", "tematica", "tematicas",
}


def interpretar(texto: str, hay_pendiente: bool = False) -> Accion:
    t = normalizar(texto)
    if hay_pendiente:
        if _SI.match(t):
            return Accion("confirmar")
        if _NO.match(t):
            return Accion("cancelar")
    t = _HOLA.sub("", t, count=1).strip(" ,.!¡")
    if not t:
        return Accion("saludo")
    if len(t.split()) <= 2:
        if _SI.match(t) or _NO.match(t):
            return Accion("sin_pendiente")
        if re.match(r"^(gracias|muchas gracias|vale|listo|perfecto|genial|excelente|chao|adios)\b", t):
            return Accion("cortesia")
    if _AYUDA.search(t) and len(t.split()) <= 6:
        return Accion("ayuda")

    m = _ELIMINAR_PROG.search(t)
    if m:
        return Accion("eliminar_programacion", {"id": int(m.group(2))})
    if _LISTAR_PROG.search(t):
        return Accion("listar_programaciones")

    verbo = _VERBO_PROGRAMAR.search(t)
    horario = _parse_horario(t)
    if verbo and (horario is not None or verbo.group(1) != "programa"):
        if horario is None:
            return Accion("ayuda_programar")
        if "error" in horario:
            return Accion("programar_invalido", {"motivo": horario["error"]})
        return Accion("programar", {"objetivo": _objetivo(t), **horario})

    if _ESTADO_PROCESO.search(t):
        return Accion("estado_proceso")

    palabras = re.findall(r"[a-z0-9]+", t)
    if any(p in _PALABRAS_TEMA for p in palabras) and all(p in _PALABRAS_TEMA | _RELLENO_TEMA for p in palabras):
        return Accion("tematicas")
    anios = [p for p in palabras if re.fullmatch(r"(?:19|20)\d\d", p)]
    if len(anios) == 1 and all(p in _RELLENO_ANIO or p == anios[0] for p in palabras):
        return Accion("estado_corpus", {"dimension": "anio", "anio": int(anios[0])})

    empieza_buscar = bool(_EMPIEZA_BUSCAR.match(t))
    if _VERBOS_EJECUTAR.search(t) and not empieza_buscar:
        return _interpretar_ejecucion(t)

    if _CORPUS.search(t) and not _GUARDA_CORPUS.search(t):
        return Accion("estado_corpus", {"dimension": _dimension(t)})

    if empieza_buscar or _FRASE_BUSCAR.search(t):
        return _interpretar_busqueda(t, inferida=False, original=texto)
    return _interpretar_busqueda(t, inferida=True, original=texto)


def _interpretar_ejecucion(t: str) -> Accion:
    m = _FASE.search(t)
    if m:
        return Accion("ejecutar_fase", {"fase": int(m.group(1))})
    if _COSECHA.search(t):
        return Accion("cosechar")
    if _PIPELINE.search(t) or _ACTUALIZA.search(t):
        return Accion("ejecutar_actualizacion")
    return Accion("ayuda_ejecutar")


def _objetivo(t: str) -> str:
    m = _FASE.search(t)
    if m:
        return f"fase:{int(m.group(1))}"
    if _COSECHA.search(t):
        return "cosecha"
    return "actualizacion"


def _parse_horario(t: str):
    """None si no hay horario; {'error': ...} si es inválido; si no, la programación."""
    m = re.search(r"cada\s+(\d+)\s+horas?\b", t)
    if m:
        horas = int(m.group(1))
        if 1 <= horas <= 720:
            return {"tipo": "intervalo", "horas": horas}
        return {"error": "El intervalo debe estar entre 1 y 720 horas."}
    if re.search(r"\bcada\s+hora\b", t):
        return {"tipo": "intervalo", "horas": 1}
    diaria = re.search(r"\b(todos los dias|cada dia|diari[ao]s?|diariamente|a diario)\b", t)
    a_las = re.search(r"\ba las?\s+(\d{1,2})(?::(\d{2}))?\s*(am|pm)?\b", t)
    if diaria or a_las:
        hora, minuto = 2, 0
        if a_las:
            hora = int(a_las.group(1))
            minuto = int(a_las.group(2) or 0)
            sufijo = a_las.group(3)
            if sufijo == "pm" and hora < 12:
                hora += 12
            if sufijo == "am" and hora == 12:
                hora = 0
        if not (0 <= hora <= 23 and 0 <= minuto <= 59):
            return {"error": "La hora no es válida. Usa el formato HH:MM, por ejemplo 02:30."}
        return {"tipo": "diaria", "hora": f"{hora:02d}:{minuto:02d}"}
    return None


def _dimension(t: str) -> str:
    if re.search(r"\bprogramas?\b", t):
        return "programa"
    if re.search(r"\b(facultad|facultades|escuela|escuelas)\b", t):
        return "facultad"
    if re.search(r"\b(ano|anos|anio|anios|year)\b", t):
        return "anio"
    if re.search(r"\b(resumen|resumenes|completitud|cobertura|incompletos|subjects|descriptores)\b", t):
        return "completitud"
    return "total"


def _limpiar_tema(texto: str) -> str:
    tokens = re.sub(r"[¿?¡!]", " ", texto).split()
    while tokens and tokens[0].strip(",.:;") in _INICIO_VACIO:
        tokens.pop(0)
    while tokens and tokens[-1].strip(",.:;") in {"por", "favor", "gracias"}:
        tokens.pop()
    return " ".join(tokens).strip(" ,.:;")


def _interpretar_busqueda(t: str, inferida: bool, original: str = "") -> Accion:
    k, anio, modo = 5, None, None

    m = re.search(r"\b(\d{1,2})\s+(resultados|documentos|trabajos|tesis|opciones)\b", t) or re.search(
        r"\b(?:top|los primeros)\s+(\d{1,2})\b", t
    )
    if m:
        k = max(1, min(20, int(m.group(1))))
        t = t.replace(m.group(0), " ")

    m = re.search(r"\b(?:de|del|en|durante|ano|anio)\s+((?:19|20)\d\d)\b", t)
    if m:
        anio = int(m.group(1))
        t = t.replace(m.group(0), " ")

    for patron, valor in (
        (r"\b(semantic[ao]s?|conceptual(?:es)?)\b", "semantico"),
        (r"\b(hibrid[ao]s?)\b", "hibrido"),
        (r"\b(lexic[ao]s?|literal(?:es)?|exact[ao]s?|tf-?idf)\b", "lexico"),
    ):
        m = re.search(patron, t)
        if m:
            modo = valor
            t = t.replace(m.group(0), " ")
            t = re.sub(r"\b(en modo|modo|busqueda)\b", " ", t)
            break

    m = re.search(
        r"\b(?:sobre|acerca de|relacionad[oa]s? con|que traten? de|que hablen? de|que tengan que ver con)\s+(.+)$", t
    )
    if m:
        tema = m.group(1)
    elif ":" in t:
        tema = t.split(":", 1)[1]
    else:
        tema = t
    tema = _limpiar_tema(tema)
    if not tema:
        return Accion("ayuda_buscar")
    tema = _con_tildes(tema, original)
    return Accion("buscar", {"tema": tema, "k": k, "modo": modo, "anio": anio, "inferida": inferida})


def _con_tildes(tema: str, original: str) -> str:
    """Devuelve el tema con las tildes que escribió la persona («tributacion» -> «tributación»)."""
    mapa: dict = {}
    for palabra in re.findall(r"\w+", original.lower()):
        mapa.setdefault(normalizar(palabra), palabra)
    return " ".join(mapa.get(palabra, palabra) for palabra in tema.split())
