"""Núcleo del asistente: decide qué hacer con cada mensaje y devuelve la respuesta."""

from __future__ import annotations

import hmac
import threading
from collections import Counter
from dataclasses import dataclass

from .almacen import Almacen, Bitacora
from .busqueda import Buscador, cargar_embedder
from .busqueda_proyecto import BuscadorProyecto, importar_servicio
from .config import Config
from .intenciones import Accion, interpretar
from .oai_pmh import Cosechador
from .pipeline import GestorTrabajos, Pipeline
from .programador import Programador, objetivo_legible
from .textos import a_texto, duracion_legible, miles, normalizar, pct

NOMBRE_MODO = {"lexico": "léxica", "semantico": "semántica", "hibrido": "híbrida"}
ADMIN_ACCIONES = {"ejecutar_actualizacion", "ejecutar_fase", "cosechar", "programar", "eliminar_programacion"}
CONFIRMAN = {"ejecutar_actualizacion", "ejecutar_fase", "cosechar", "programar"}

AYUDA = """Puedo hacer esto:

- **Consultar el corpus:** «cuántos documentos hay», «documentos por programa», «por año», «documentos de 2022», «cuántos no tienen resumen».
- **Ver las temáticas:** «temáticas más populares» (los tópicos del modelo NMF y cuántos documentos tiene cada uno).
- **Buscar trabajos:** «busca calidad del aire», «trabajos sobre tributación de 2023», «busca 10 documentos sobre analítica de datos en modo semántico».
- **Ver el estado de los procesos:** «cómo va», «últimas ejecuciones».

Solo en modo administrador:

- **Ejecutar procesos:** «actualiza el repositorio», «ejecuta la fase 3», «trae los trabajos nuevos» (cosecha OAI-PMH).
- **Programar tareas:** «programa la actualización todos los días a las 2:00», «programa la cosecha cada 12 horas», «qué tengo programado», «cancela la programación 1».

Antes de ejecutar o programar algo te pido confirmación."""


@dataclass
class Sesion:
    pendiente: Accion | None = None
    admin: bool = False


@dataclass
class Respuesta:
    texto: str
    pide_confirmacion: bool = False


class Asistente:
    def __init__(
        self,
        config: Config,
        almacen: Almacen,
        bitacora: Bitacora,
        pipeline: Pipeline | None = None,
        trabajos: GestorTrabajos | None = None,
        cosechador: Cosechador | None = None,
        programador: Programador | None = None,
        buscador_fabrica=None,
        sincrono: bool = False,
    ):
        self.config = config
        self.almacen = almacen
        self.bitacora = bitacora
        self.pipeline = pipeline or Pipeline(config, bitacora)
        self.trabajos = trabajos or GestorTrabajos(sincrono=sincrono)
        if self.trabajos.al_terminar is None:
            self.trabajos.al_terminar = self.invalidar_indice
        self.cosechador = cosechador or Cosechador(config, almacen, bitacora)
        self.programador = programador or Programador(
            config.datos_dir / "programaciones.json", self._lanzar_programado
        )
        self.aviso_semantico = ""
        self.aviso_conexion = ""
        self.hooks_post: list = []  # funciones que se llaman cuando termina un proceso
        self._buscador = None
        self._buscador_fabrica = buscador_fabrica
        self._lock = threading.Lock()

    # --- acceso ------------------------------------------------------------------

    def autenticar(self, clave: str) -> bool:
        """Compara la clave con ASISTENTE_ADMIN_PASSWORD. Sin contraseña configurada, nadie es admin."""
        if not self.config.admin_password:
            return False
        return hmac.compare_digest(str(clave).encode("utf-8"), self.config.admin_password.encode("utf-8"))

    def _mensaje_admin(self) -> str:
        if not self.config.admin_password:
            return (
                "Esa acción solo está disponible en modo administrador, y está desactivado: "
                "define ASISTENTE_ADMIN_PASSWORD en el archivo .env para activarlo."
            )
        return "Esa acción requiere modo administrador. Actívalo con la contraseña en el panel «Modo administrador»."

    # --- índice de búsqueda ---------------------------------------------------------

    def buscador(self):
        with self._lock:
            if self._buscador is None:
                if self._buscador_fabrica:
                    self._buscador = self._buscador_fabrica()
                else:
                    self._buscador = self._crear_buscador()
            return self._buscador

    def _crear_buscador(self):
        documentos = self.almacen.documentos()
        self.aviso_semantico = ""
        if self.config.usar_backend:
            try:
                servicio = importar_servicio(self.config.raiz)
                return BuscadorProyecto(servicio, documentos, self.config.campos)
            except Exception as exc:  # falta un paquete, un modelo guardado, etc.
                self.aviso_semantico = (
                    f"No pude usar los índices de la app ({exc.__class__.__name__}: {exc}); "
                    "busco con un índice TF-IDF propio."
                )
        embedder = None
        if self.config.usar_semantico:
            try:
                embedder = cargar_embedder(self.config.modelo_embeddings)
            except Exception as exc:
                self.aviso_semantico += f" No pude cargar el modelo semántico ({exc}); uso solo TF-IDF."
        return Buscador(documentos, self.config.campos, embedder)

    def invalidar_indice(self) -> None:
        """Se llama cuando termina un proceso: la búsqueda debe ver los datos y modelos nuevos."""
        with self._lock:
            self._buscador = None
        for gancho in self.hooks_post:
            try:
                gancho()
            except Exception:
                pass

    # --- conversación ----------------------------------------------------------------

    def responder(self, texto: str, sesion: Sesion) -> Respuesta:
        accion = interpretar(texto, hay_pendiente=sesion.pendiente is not None)
        if accion.nombre == "confirmar":
            pendiente, sesion.pendiente = sesion.pendiente, None
            return self._ejecutar_confirmada(pendiente, sesion)
        if accion.nombre == "cancelar":
            sesion.pendiente = None
            return Respuesta("Listo, cancelé la acción pendiente. No ejecuté nada.")
        prefijo = ""
        if sesion.pendiente is not None:
            sesion.pendiente = None
            prefijo = "(Descarté la acción pendiente.)\n\n"
        respuesta = self._despachar(accion, sesion)
        if prefijo:
            respuesta = Respuesta(prefijo + respuesta.texto, respuesta.pide_confirmacion)
        return respuesta

    def _despachar(self, accion: Accion, sesion: Sesion) -> Respuesta:
        n, a = accion.nombre, accion.args
        if n == "saludo":
            return Respuesta("Hola. " + AYUDA)
        if n == "ayuda":
            return Respuesta(AYUDA)
        if n == "sin_pendiente":
            return Respuesta("No tengo ninguna acción pendiente por confirmar. Escribe «ayuda» para ver lo que puedo hacer.")
        if n == "cortesia":
            return Respuesta("Con gusto. Si necesitas algo más, aquí estoy.")
        if n in ADMIN_ACCIONES and not sesion.admin:
            return Respuesta(self._mensaje_admin())
        if n == "estado_corpus":
            return Respuesta(self._texto_corpus(a.get("dimension", "total"), a.get("anio")))
        if n == "tematicas":
            return Respuesta(self._texto_tematicas())
        if n == "buscar":
            return Respuesta(
                self.buscar_texto(a["tema"], a.get("k", 5), a.get("modo"), a.get("anio"), a.get("inferida", False))
            )
        if n == "ayuda_buscar":
            return Respuesta("¿Sobre qué tema quieres buscar? Por ejemplo: «busca calidad del aire».")
        if n == "estado_proceso":
            return Respuesta(self._texto_estado_proceso())
        if n == "listar_programaciones":
            return Respuesta(self._texto_programaciones())
        if n == "eliminar_programacion":
            if self.programador.eliminar(a["id"]):
                return Respuesta(f"Eliminé la programación {a['id']}.")
            return Respuesta(f"No encontré la programación {a['id']}. Pregúntame «qué tengo programado».")
        if n == "ayuda_programar":
            return Respuesta(
                "Dime cuándo. Por ejemplo: «programa la actualización todos los días a las 2:00» "
                "o «programa la cosecha cada 12 horas»."
            )
        if n == "programar_invalido":
            return Respuesta(a["motivo"])
        if n == "ayuda_ejecutar":
            return Respuesta(
                "¿Qué quieres ejecutar? Puedo «actualizar el repositorio» (fases del plan), "
                "«ejecutar la fase N» o «traer los trabajos nuevos» (cosecha OAI-PMH)."
            )
        if n in CONFIRMAN:
            error = self._validar(accion)
            if error:
                return Respuesta(error)
            sesion.pendiente = accion
            return Respuesta(self._describir(accion) + "\n\n¿Confirmas? Responde «sí» o «no».", pide_confirmacion=True)
        return Respuesta(AYUDA)

    def _ejecutar_confirmada(self, accion: Accion, sesion: Sesion) -> Respuesta:
        if accion.nombre in ADMIN_ACCIONES and not sesion.admin:
            return Respuesta(self._mensaje_admin())
        n, a = accion.nombre, accion.args
        if n == "ejecutar_actualizacion":
            return Respuesta(self.lanzar_objetivo("actualizacion", "chat")[1])
        if n == "ejecutar_fase":
            return Respuesta(self.lanzar_objetivo(f"fase:{a['fase']}", "chat")[1])
        if n == "cosechar":
            return Respuesta(self.lanzar_objetivo("cosecha", "chat")[1])
        if n == "programar":
            try:
                p = self.programador.agregar(a["objetivo"], a["tipo"], a.get("horas"), a.get("hora"))
            except ValueError as exc:
                return Respuesta(str(exc))
            return Respuesta(
                f"Quedó programada (n.º {p.id}): {p.descripcion()}. "
                "Se ejecutará mientras la app o el servidor del asistente esté encendido."
            )
        return Respuesta(AYUDA)

    # --- validación y descripción de acciones ---------------------------------------------

    def _validar(self, accion: Accion) -> str | None:
        n, a = accion.nombre, accion.args
        objetivo = a.get("objetivo", "")
        if n == "ejecutar_fase" or objetivo.startswith("fase:"):
            fase_id = a["fase"] if n == "ejecutar_fase" else int(objetivo.split(":", 1)[1])
            if self.config.fase(fase_id) is None:
                ids = ", ".join(str(f.id) for f in self.config.fases) or "ninguna"
                return f"La fase {fase_id} no existe en pipeline.json. Las que conozco: {ids}."
        if n == "cosechar" or objetivo == "cosecha":
            if not self.config.oai_url:
                return "No tengo configurada la dirección OAI-PMH. Agrega OAI_URL en el archivo .env."
            if not self.almacen.tiene_mongo:
                return "La cosecha OAI-PMH necesita MongoDB y ahora estoy sin conexión (modo solo CSV)."
        elif n == "ejecutar_actualizacion" or n == "ejecutar_fase" or objetivo:
            if not self.config.scripts_dir.is_dir():
                return f"No encuentro la carpeta de scripts: {self.config.scripts_dir}."
        return None

    def _describir_fases(self, ids) -> str:
        lineas = []
        for fase_id in ids:
            fase = self.config.fase(fase_id)
            if fase is None:
                continue
            detalle = ", ".join(fase.scripts) if fase.scripts else "sin scripts configurados (se omite)"
            lineas.append(f"- Fase {fase.id} · {fase.nombre}: {detalle}")
        larga = [self.config.fase(i) for i in ids if self.config.fase(i) and self.config.fase(i).larga]
        if larga:
            nombres = ", ".join(f"fase {f.id}" for f in larga)
            lineas.append(f"\nOjo: {nombres} puede tardar horas o días.")
        return "\n".join(lineas)

    def _describir(self, accion: Accion) -> str:
        n, a = accion.nombre, accion.args
        aviso = "Una vez iniciado, el proceso no se puede detener desde el chat."
        if n == "ejecutar_actualizacion":
            ids = list(self.config.plan_actualizacion)
            return f"Voy a ejecutar la actualización del pipeline:\n{self._describir_fases(ids)}\n{aviso}"
        if n == "ejecutar_fase":
            return f"Voy a ejecutar una sola fase:\n{self._describir_fases([a['fase']])}\n{aviso}"
        if n == "cosechar":
            return f"Voy a cosechar los registros nuevos por OAI-PMH desde {self.config.oai_url} hacia la colección «{self.config.coleccion_oai}»."
        if n == "programar":
            cuando = f"cada {a['horas']} h" if a["tipo"] == "intervalo" else f"todos los días a las {a['hora']}"
            return f"Voy a programar la {objetivo_legible(a['objetivo'])} {cuando}."
        return ""

    # --- ejecución de procesos --------------------------------------------------------------

    def lanzar_objetivo(self, objetivo: str, origen: str = "chat"):
        """Inicia un proceso. Devuelve (se_inicio, mensaje)."""
        if objetivo == "actualizacion":
            ids = list(self.config.plan_actualizacion)
            nombre = "la actualización del pipeline"
            tarea = lambda progreso: self._tarea_fases(ids, origen, progreso)  # noqa: E731
        elif objetivo.startswith("fase:"):
            fase_id = int(objetivo.split(":", 1)[1])
            if self.config.fase(fase_id) is None:
                return False, f"La fase {fase_id} no existe en pipeline.json."
            nombre = f"la fase {fase_id}"
            tarea = lambda progreso: self._tarea_fases([fase_id], origen, progreso)  # noqa: E731
        elif objetivo == "cosecha":
            nombre = "la cosecha OAI-PMH"
            tarea = lambda progreso: self.cosechador.ejecutar(progreso)  # noqa: E731
        else:
            return False, f"No conozco el objetivo «{objetivo}»."
        return self.trabajos.iniciar(nombre, tarea, origen)

    def _tarea_fases(self, ids, origen, progreso) -> str:
        resumen = self.pipeline.ejecutar_fases(
            ids, origen, al_progresar=lambda fase, script: progreso(f"fase {fase}: {script}")
        )
        if not resumen.ok:
            raise RuntimeError(resumen.texto())
        return resumen.texto()

    def _lanzar_programado(self, objetivo: str):
        return self.lanzar_objetivo(objetivo, "programador")

    # --- consultas ------------------------------------------------------------------------------

    def buscar_texto(self, tema: str, k: int = 5, modo: str | None = None, anio=None, inferida: bool = False) -> str:
        buscador = self.buscador()
        if not buscador.documentos:
            return (
                f"No hay documentos cargados en la colección «{self.config.coleccion}». "
                "Revisa MONGO_URI, DB_NAME y COLLECTION_NAME."
            )
        aviso = ""
        if modo is None:
            # En la tesis TF-IDF superó a los embeddings: el modo por defecto es léxico.
            modo = "hibrido" if (self.config.usar_semantico and buscador.tiene_semantico) else "lexico"
        elif modo in ("semantico", "hibrido") and not buscador.tiene_semantico:
            aviso = (
                "No tengo disponible el modelo semántico, así que usé búsqueda léxica (TF-IDF). "
                "Requiere sentence-transformers y models/embeddings_transformers_metadata_v3.npy.\n\n"
            )
            modo = "lexico"
        if self.aviso_semantico:  # se muestra una sola vez por índice
            aviso += self.aviso_semantico + "\n\n"
            self.aviso_semantico = ""
        resultados = buscador.buscar(tema, k=k, modo=modo, anio=anio)
        filtro = f" de {anio}" if anio else ""
        entrada = "Lo entendí como una búsqueda. " if inferida else ""
        if not resultados:
            sugerencia = "Prueba con otras palabras" + (" o sin el año." if anio else ".")
            return f"{aviso}{entrada}No encontré documentos para «{tema}»{filtro}. {sugerencia}"
        lineas = [f"{aviso}{entrada}Encontré {len(resultados)} resultado(s) para «{tema}»{filtro} (búsqueda {NOMBRE_MODO.get(modo, modo)}):", ""]
        for i, r in enumerate(resultados, 1):
            detalle = ", ".join(x for x in (r.programa, r.anio) if x)
            puntaje = f"{r.puntaje:.3f}".replace(".", ",")
            lineas.append(f"{i}. **{r.titulo}**" + (f" — {detalle}" if detalle else "") + f" · puntaje {puntaje}")
            if r.url:
                lineas.append(f"   [Abrir registro]({r.url})")
        return "\n".join(lineas)

    def _texto_corpus(self, dimension: str, anio=None) -> str:
        docs = self.almacen.documentos()
        total = len(docs)
        if total == 0:
            return (
                f"No encontré documentos en la colección «{self.config.coleccion}». "
                "Revisa MONGO_URI, DB_NAME y COLLECTION_NAME."
            )
        campos = self.config.campos

        def valor(doc, clave):
            return a_texto(doc.get(campos[clave]))

        def conteo(clave, vacio):
            return Counter(valor(d, clave) or vacio for d in docs)

        def completitud():
            c = Counter()
            for d in docs:
                resumen, subjects = bool(valor(d, "resumen")), bool(valor(d, "subjects"))
                if resumen and subjects:
                    c["Completos (título, resumen y subjects)"] += 1
                elif subjects:
                    c["Sin resumen (título y subjects)"] += 1
                elif resumen:
                    c["Sin subjects (título y resumen)"] += 1
                else:
                    c["Solo título"] += 1
            return c

        def lista(contador, limite=None):
            items = contador.most_common()
            lineas = [f"- {_inicial(nombre)}: {miles(n)} ({pct(n, total)})" for nombre, n in items[:limite]]
            if limite and len(items) > limite:
                resto = sum(n for _, n in items[limite:])
                lineas.append(f"- Otros ({len(items) - limite}): {miles(resto)} ({pct(resto, total)})")
            return "\n".join(lineas)

        if dimension == "anio" and anio is not None:
            del_anio = [d for d in docs if valor(d, "anio")[:4] == str(anio)]
            if not del_anio:
                return f"No hay documentos de {anio} en el corpus ({miles(total)} en total)."
            por_programa = Counter(valor(d, "programa") or "(sin programa)" for d in del_anio)
            n = len(del_anio)
            items = por_programa.most_common(5)
            lineas = [f"- {_inicial(nombre)}: {miles(c)} ({pct(c, n)})" for nombre, c in items]
            if len(por_programa) > 5:
                resto = sum(c for _, c in por_programa.most_common()[5:])
                lineas.append(f"- Otros ({len(por_programa) - 5}): {miles(resto)} ({pct(resto, n)})")
            return (
                f"**{miles(n)} documentos de {anio}** ({pct(n, total)} del corpus). Por programa:\n"
                + "\n".join(lineas)
                + f"\n\nPara ver trabajos de ese año, busca un tema: «busca analítica de datos de {anio}»."
            )
        if dimension == "programa":
            return f"**{miles(total)} documentos por programa:**\n{lista(conteo('programa', '(sin programa)'), 10)}"
        if dimension == "facultad":
            return f"**{miles(total)} documentos por facultad o escuela:**\n{lista(conteo('facultad', '(sin dato)'))}"
        if dimension == "anio":
            c = conteo("anio", "(sin año)")
            ordenado = sorted(c.items(), key=lambda kv: str(kv[0])[:4])
            lineas = [f"- {str(a)[:4] if a != '(sin año)' else a}: {miles(n)} ({pct(n, total)})" for a, n in ordenado]
            return f"**{miles(total)} documentos por año:**\n" + "\n".join(lineas)
        if dimension == "completitud":
            return f"**Completitud de los {miles(total)} documentos:**\n{lista(completitud())}"
        programas = {valor(d, "programa") for d in docs if valor(d, "programa")}
        facultades = {valor(d, "facultad") for d in docs if valor(d, "facultad")}
        anios = sorted({valor(d, "anio")[:4] for d in docs if valor(d, "anio")})
        rango = f"{anios[0]}–{anios[-1]}" if anios else "sin datos"
        return (
            f"**{miles(total)} documentos** en la colección «{self.config.coleccion}».\n"
            f"- Programas: {len(programas)} · Facultades o escuelas: {len(facultades)} · Años: {rango}\n"
            f"{lista(completitud())}\n\n"
            "Puedo darte el detalle «por programa», «por año», «por facultad» o «sin resumen»."
        )

    def _terminos_topicos(self, cuantos: int = 5) -> dict:
        """{número de tópico: [términos principales]} desde topicos_nmf.csv (vacío si no existe)."""
        import csv

        ruta = self.config.topicos_csv
        if not ruta.is_file():
            return {}
        terminos: dict = {}
        with ruta.open(encoding="utf-8-sig", newline="") as f:
            for fila in csv.DictReader(f):
                try:
                    topico, rango = int(float(fila["topico"])), int(float(fila["ranking"]))
                except (KeyError, ValueError):
                    continue
                if rango <= cuantos:
                    terminos.setdefault(topico, []).append((rango, fila.get("termino", "")))
        return {t: [x for _, x in sorted(v)] for t, v in terminos.items()}

    def _texto_tematicas(self) -> str:
        docs = self.almacen.documentos()
        campos = self.config.campos
        conteo: Counter = Counter()
        ids: dict = {}
        sin_topico = 0
        for d in docs:
            nombre = a_texto(d.get(campos["topico"]))
            if not nombre or normalizar(nombre).startswith("sin topico"):
                sin_topico += 1
                continue
            conteo[nombre] += 1
            try:
                ids.setdefault(nombre, int(float(a_texto(d.get(campos["topico_id"])))))
            except ValueError:
                pass
        if not conteo:
            return (
                "No encontré tópicos en el corpus. Se calculan en la fase 5 (modelado temático) "
                "y llegan a la app con la fase 6; pídele al administrador que las ejecute."
            )
        total = sum(conteo.values())
        terminos = self._terminos_topicos()
        lineas = []
        for i, (nombre, n) in enumerate(conteo.most_common(), 1):
            detalle = ", ".join(terminos.get(ids.get(nombre), []))
            extra = f" · términos: {detalle}" if detalle else ""
            unidad = "documento" if n == 1 else "documentos"
            lineas.append(f"{i}. **{nombre}**: {miles(n)} {unidad} ({pct(n, total)}){extra}")
        pie = (
            f"\n\n{miles(sin_topico)} "
            + ("documento más no tiene" if sin_topico == 1 else "documentos más no tienen")
            + " tópico asignado (su texto es demasiado corto para el modelo)."
            if sin_topico
            else ""
        )
        return (
            f"**Temáticas del corpus** — {len(conteo)} tópicos del modelo NMF sobre {miles(total)} documentos. "
            "Cada documento cuenta una sola vez, en su tópico dominante:\n\n"
            + "\n".join(lineas)
            + pie
            + "\n\nPara ver trabajos de una temática, escribe por ejemplo «busca tributación»."
        )

    def texto_bitacora(self, n: int = 5) -> str:
        eventos = self.bitacora.ultimos(n)
        if not eventos:
            return "Todavía no hay ejecuciones registradas."
        lineas = []
        for e in eventos:
            cuando = str(e.get("inicio") or e.get("registrado") or "")[:16].replace("T", " ")
            duracion = duracion_legible(e.get("duracion_s") or 0)
            if e.get("tipo") == "cosecha_oai":
                detalle = f"cosecha OAI-PMH · {e.get('estado')} · {e.get('nuevos', 0)} nuevos, {e.get('actualizados', 0)} actualizados"
            else:
                detalle = f"fase {e.get('fase')} · {e.get('script')} · {e.get('estado')}"
            lineas.append(f"- {cuando} · {detalle} ({duracion})")
        return "\n".join(lineas)

    def _texto_estado_proceso(self) -> str:
        e = self.trabajos.estado()
        if e.get("activo"):
            actual = f"**En curso:** {e['nombre']} desde {e['inicio']} (origen: {e['origen']})."
            if e.get("detalle"):
                actual += f" Va en {e['detalle']}."
        elif e.get("nombre"):
            if e.get("error"):
                actual = f"**Último proceso con error:** {e['nombre']}.\n{e['error']}"
            else:
                actual = f"**Último proceso terminado:** {e['nombre']} ({e.get('fin')})."
        else:
            actual = "No hay procesos en curso."
        return f"{actual}\n\n**Últimas ejecuciones:**\n{self.texto_bitacora(5)}"

    def _texto_programaciones(self) -> str:
        lista = self.programador.listar()
        if not lista:
            return "No hay tareas programadas."
        lineas = []
        for p in lista:
            ultima = f" · última: {p.ultima[:16].replace('T', ' ')}" if p.ultima else " · aún no se ejecuta"
            lineas.append(f"{p.id}. {p.descripcion()}{ultima}")
        return "**Tareas programadas:**\n" + "\n".join(lineas)


def _inicial(texto: str) -> str:
    """'maestría en tributación' -> 'Maestría en tributación' (el CSV trae programas en minúscula)."""
    return texto[:1].upper() + texto[1:]


def crear_asistente(config: Config | None = None, sincrono: bool = False) -> Asistente:
    """Arma el asistente.

    - Corpus: el CSV de la app (data/processed/webapp_documentos_final.csv), o MongoDB si
      ASISTENTE_FUENTE=mongo. Con CSV no hace falta ninguna credencial.
    - MongoDB (bitácora y cosecha OAI-PMH): solo si el modo administrador está activo
      (hay ASISTENTE_ADMIN_PASSWORD) o la fuente es MongoDB. Si no conecta, el asistente
      sigue funcionando y deja la bitácora en un archivo.
    """
    config = config or Config.desde_entorno()
    fuente = None if config.fuente_corpus == "mongo" else _fuente_csv(config)
    necesita_mongo = bool(config.admin_password) or fuente is None
    aviso = ""
    almacen = None
    if necesita_mongo:
        try:
            almacen = Almacen.conectar(config, fuente=fuente)
        except Exception as exc:
            if fuente is None:
                raise RuntimeError(f"No pude conectar con MongoDB: {exc}") from exc
            aviso = f"Sin conexión a MongoDB ({exc.__class__.__name__}); la bitácora se guarda en un archivo."
    if almacen is None:
        almacen = Almacen(config, fuente=fuente)
    bitacora = Bitacora(almacen.coleccion_bitacora, config.datos_dir / "bitacora.jsonl")
    asistente = Asistente(config, almacen, bitacora, sincrono=sincrono)
    asistente.aviso_conexion = aviso
    return asistente


def _fuente_csv(config: Config):
    from .almacen import FuenteCSV

    return FuenteCSV(config.corpus_csv)
