"""Asistente conversacional que automatiza el pipeline del repositorio institucional.

Uso rápido dentro de la app Streamlit:

    from asistente.app_chat import render_asistente
    render_asistente()
"""

from .config import Config
from .nucleo import Asistente, Respuesta, Sesion, crear_asistente

__all__ = ["Asistente", "Config", "Respuesta", "Sesion", "crear_asistente"]
