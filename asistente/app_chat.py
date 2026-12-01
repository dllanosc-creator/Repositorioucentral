"""Pestaña de chat para la app Streamlit.

Se usa desde web_app_final.py:

    from asistente.app_chat import render_asistente
    ...
    elif pagina == "Asistente":
        render_asistente()
"""

from __future__ import annotations

import os

import streamlit as st

from .nucleo import Sesion, crear_asistente

EJEMPLOS = (
    "¿Cuántos documentos hay?",
    "Documentos por programa",
    "Busca analítica de datos",
    "Cómo va el proceso",
)


@st.cache_resource(show_spinner="Iniciando el asistente…")
def _asistente_compartido():
    """Una sola instancia por servidor: comparte el índice de búsqueda y el programador."""
    asistente = crear_asistente()
    asistente.hooks_post.append(_limpiar_caches_de_la_app)
    if asistente.config.admin_password and os.environ.get("ASISTENTE_PROGRAMADOR", "1") != "0":
        asistente.programador.iniciar_hilo()
    return asistente


def _limpiar_caches_de_la_app() -> None:
    """Cuando termina el pipeline, la app debe releer el CSV y los modelos."""
    st.cache_data.clear()
    try:
        from backend import search_service

        search_service.cargar_modelo_tfidf.cache_clear()
        search_service.cargar_embeddings_transformers.cache_clear()
    except Exception:
        pass


def render_asistente(titulo: str = "Asistente del repositorio") -> None:
    st.header(titulo)
    try:
        asistente = _asistente_compartido()
    except Exception as exc:
        st.error(f"No pude iniciar el asistente: {exc}")
        return

    if "asistente_sesion" not in st.session_state:
        st.session_state["asistente_sesion"] = Sesion()
        st.session_state["asistente_mensajes"] = [
            {
                "rol": "assistant",
                "texto": "Hola. Puedo consultar el corpus y buscar trabajos de grado. "
                "Escribe «ayuda» para ver todo lo que sé hacer.",
            }
        ]
    sesion: Sesion = st.session_state["asistente_sesion"]
    mensajes: list = st.session_state["asistente_mensajes"]

    _panel_administrador(asistente, sesion)
    if asistente.aviso_conexion:
        st.caption(asistente.aviso_conexion)
    _estado_del_proceso(asistente)

    for m in mensajes:
        with st.chat_message(m["rol"]):
            st.markdown(m["texto"])

    entrada = st.chat_input("Escribe tu mensaje")
    if not entrada:
        columnas = st.columns(len(EJEMPLOS))
        for columna, ejemplo in zip(columnas, EJEMPLOS):
            if columna.button(ejemplo):
                entrada = ejemplo
    if entrada:
        mensajes.append({"rol": "user", "texto": entrada})
        with st.chat_message("user"):
            st.markdown(entrada)
        with st.chat_message("assistant"):
            with st.spinner("Pensando…"):
                try:
                    respuesta = asistente.responder(entrada, sesion).texto
                except Exception as exc:
                    respuesta = f"Algo falló al procesar tu mensaje: {exc}"
            st.markdown(respuesta)
        mensajes.append({"rol": "assistant", "texto": respuesta})


def _panel_administrador(asistente, sesion: Sesion) -> None:
    with st.expander("Modo administrador", expanded=False):
        if sesion.admin:
            st.success("Activo: puedes ejecutar y programar procesos.")
            if st.button("Salir del modo administrador"):
                sesion.admin = False
                st.rerun()
            return
        if not asistente.config.admin_password:
            st.info("Desactivado. Define ASISTENTE_ADMIN_PASSWORD en el archivo .env para activarlo.")
            return
        clave = st.text_input("Contraseña", type="password", key="asistente_clave")
        if st.button("Entrar"):
            if asistente.autenticar(clave):
                sesion.admin = True
                st.rerun()
            else:
                st.error("Contraseña incorrecta.")


def _estado_del_proceso(asistente) -> None:
    estado = asistente.trabajos.estado()
    if estado.get("activo"):
        detalle = f" · {estado['detalle']}" if estado.get("detalle") else ""
        st.info(f"Proceso en curso: {estado['nombre']} (desde {estado['inicio'][:16].replace('T', ' ')}){detalle}")
        if st.button("Actualizar estado"):
            st.rerun()
