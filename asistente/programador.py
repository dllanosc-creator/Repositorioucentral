"""Programación de tareas recurrentes (cada N horas o todos los días a una hora)."""

from __future__ import annotations

import json
import re
import threading
from dataclasses import asdict, dataclass
from datetime import timedelta
from pathlib import Path
from typing import Callable

from .textos import a_iso, ahora, de_iso

OBJETIVOS_LEGIBLES = {"actualizacion": "actualización del pipeline", "cosecha": "cosecha OAI-PMH"}


def objetivo_legible(objetivo: str) -> str:
    if objetivo.startswith("fase:"):
        return f"fase {objetivo.split(':', 1)[1]}"
    return OBJETIVOS_LEGIBLES.get(objetivo, objetivo)


@dataclass
class Programacion:
    id: int
    objetivo: str
    tipo: str  # intervalo | diaria
    horas: int | None
    hora: str | None
    creada: str
    ultima: str | None = None

    def descripcion(self) -> str:
        cuando = f"cada {self.horas} h" if self.tipo == "intervalo" else f"todos los días a las {self.hora}"
        return f"{objetivo_legible(self.objetivo)} {cuando}"


class Programador:
    """Guarda las programaciones en un JSON y las lanza cuando vencen.

    `lanzar(objetivo)` debe devolver (se_inicio, mensaje). Si devuelve False
    (por ejemplo, porque hay otro proceso en curso) la tarea se reintenta en el
    siguiente ciclo.
    """

    def __init__(self, ruta, lanzar: Callable, reloj: Callable = ahora):
        self.ruta = Path(ruta)
        self.lanzar = lanzar
        self.reloj = reloj
        self._lock = threading.RLock()
        self._parar = threading.Event()
        self._hilo: threading.Thread | None = None

    def listar(self) -> list:
        with self._lock:
            return self._cargar()

    def agregar(self, objetivo: str, tipo: str, horas: int | None = None, hora: str | None = None) -> Programacion:
        if tipo == "intervalo":
            if not horas or not 1 <= int(horas) <= 24 * 30:
                raise ValueError("El intervalo debe estar entre 1 y 720 horas")
            horas, hora = int(horas), None
        elif tipo == "diaria":
            if not hora or not re.fullmatch(r"([01]\d|2[0-3]):[0-5]\d", hora):
                raise ValueError("La hora debe tener el formato HH:MM")
            horas = None
        else:
            raise ValueError(f"Tipo de programación desconocido: {tipo}")
        with self._lock:
            lista = self._cargar()
            nueva = Programacion(
                id=max((p.id for p in lista), default=0) + 1,
                objetivo=objetivo,
                tipo=tipo,
                horas=horas,
                hora=hora,
                creada=a_iso(self.reloj()),
            )
            lista.append(nueva)
            self._guardar(lista)
            return nueva

    def eliminar(self, programacion_id: int) -> bool:
        with self._lock:
            lista = self._cargar()
            resto = [p for p in lista if p.id != programacion_id]
            if len(resto) == len(lista):
                return False
            self._guardar(resto)
            return True

    def vencida(self, p: Programacion, momento) -> bool:
        base = de_iso(p.ultima or p.creada)
        if p.tipo == "intervalo":
            return momento >= base + timedelta(hours=p.horas)
        h, m = (int(x) for x in p.hora.split(":"))
        franja = momento.replace(hour=h, minute=m, second=0, microsecond=0)
        return base < franja <= momento

    def tick(self, momento=None) -> list:
        """Lanza las tareas vencidas. Devuelve un mensaje por cada una que se inició."""
        momento = momento or self.reloj()
        mensajes = []
        with self._lock:
            lista = self._cargar()
            cambio = False
            for p in lista:
                if not self.vencida(p, momento):
                    continue
                iniciado, mensaje = self.lanzar(p.objetivo)
                if iniciado:
                    p.ultima = a_iso(momento)
                    cambio = True
                    mensajes.append(f"{p.descripcion()}: {mensaje}")
            if cambio:
                self._guardar(lista)
        return mensajes

    def iniciar_hilo(self, cada_s: float = 30.0) -> threading.Thread:
        """Revisa las programaciones cada `cada_s` segundos en un hilo de fondo."""
        if self._hilo is not None and self._hilo.is_alive():
            return self._hilo
        self._parar.clear()

        def bucle():
            while not self._parar.wait(cada_s):
                try:
                    self.tick()
                except Exception:
                    pass

        self._hilo = threading.Thread(target=bucle, name="programador-asistente", daemon=True)
        self._hilo.start()
        return self._hilo

    def detener(self) -> None:
        self._parar.set()

    # --- persistencia --------------------------------------------------------------

    def _cargar(self) -> list:
        if not self.ruta.is_file():
            return []
        try:
            datos = json.loads(self.ruta.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return []
        return [Programacion(**d) for d in datos]

    def _guardar(self, lista: list) -> None:
        self.ruta.parent.mkdir(parents=True, exist_ok=True)
        self.ruta.write_text(
            json.dumps([asdict(p) for p in lista], ensure_ascii=False, indent=2), encoding="utf-8"
        )
