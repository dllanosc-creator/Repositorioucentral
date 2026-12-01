"""Ejecución de las fases del pipeline y gestión de procesos en segundo plano."""

from __future__ import annotations

import os
import subprocess
import threading
from dataclasses import dataclass, field
from typing import Callable

from .textos import a_iso, ahora, duracion_legible


@dataclass
class ResultadoScript:
    fase: int
    script: str
    estado: str  # ok | error | no_encontrado | timeout
    returncode: int | None
    duracion_s: float
    salida: str = ""


@dataclass
class ResumenEjecucion:
    resultados: list = field(default_factory=list)
    omitidas: list = field(default_factory=list)
    ok: bool = True

    def texto(self) -> str:
        marcas = {
            "ok": "[ok]",
            "error": "[error]",
            "no_encontrado": "[no encontrado]",
            "timeout": "[tiempo agotado]",
        }
        lineas = []
        for r in self.resultados:
            marca = marcas.get(r.estado, f"[{r.estado}]")
            lineas.append(f"{marca} fase {r.fase} · {r.script} ({duracion_legible(r.duracion_s)})")
            if r.estado != "ok" and r.salida.strip():
                lineas.append("    " + r.salida.strip().splitlines()[-1][:300])
        for fase in self.omitidas:
            lineas.append(f"[omitida] fase {fase}: no tiene scripts en pipeline.json")
        lineas.append("Terminó sin errores." if self.ok else "Se detuvo por un error.")
        return "\n".join(lineas)


def ejecutor_subprocess(comando: list, cwd, timeout: float | None):
    """Ejecuta un comando y devuelve (código, salida). Lanza TimeoutError si se agota el tiempo."""
    # En Windows la consola usa cp1252 y los scripts imprimen tildes: forzamos UTF-8.
    entorno = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
    try:
        p = subprocess.run(
            comando,
            cwd=str(cwd),
            env=entorno,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
    except subprocess.TimeoutExpired as exc:
        raise TimeoutError(f"Se agotó el tiempo ({timeout} s)") from exc
    return p.returncode, (p.stdout or "") + (p.stderr or "")


class Pipeline:
    """Corre los scripts de cada fase en orden y deja constancia en la bitácora."""

    def __init__(self, config, bitacora, ejecutor: Callable = ejecutor_subprocess, reloj: Callable = ahora):
        self.config = config
        self.bitacora = bitacora
        self.ejecutor = ejecutor
        self.reloj = reloj

    def ejecutar_fases(self, ids, origen: str = "manual", al_progresar: Callable | None = None) -> ResumenEjecucion:
        resumen = ResumenEjecucion()
        for fase_id in ids:
            fase = self.config.fase(fase_id)
            if fase is None:
                resumen.resultados.append(
                    ResultadoScript(fase_id, "", "error", None, 0.0, f"La fase {fase_id} no existe en pipeline.json")
                )
                resumen.ok = False
                break
            if not fase.scripts:
                resumen.omitidas.append(fase_id)
                continue
            for script in fase.scripts:
                if al_progresar:
                    al_progresar(fase_id, script)
                resultado = self._ejecutar_script(fase_id, script, origen)
                resumen.resultados.append(resultado)
                if resultado.estado != "ok":
                    resumen.ok = False
                    break
            if not resumen.ok:
                break
        return resumen

    def _ejecutar_script(self, fase_id: int, script: str, origen: str) -> ResultadoScript:
        ruta = self.config.scripts_dir / script
        inicio = self.reloj()
        codigo, salida, estado = None, "", "ok"
        if not ruta.is_file():
            estado, salida = "no_encontrado", f"No encontré el script: {ruta}"
        else:
            try:
                codigo, salida = self.ejecutor(
                    [self.config.python, str(ruta)], self.config.raiz, self.config.timeout_horas * 3600
                )
                estado = "ok" if codigo == 0 else "error"
            except TimeoutError as exc:
                estado, salida = "timeout", str(exc)
            except OSError as exc:
                estado, salida = "error", f"No pude lanzar el script: {exc}"
        fin = self.reloj()
        duracion = (fin - inicio).total_seconds()
        self.bitacora.registrar(
            {
                "tipo": "script",
                "fase": fase_id,
                "script": script,
                "estado": estado,
                "returncode": codigo,
                "inicio": a_iso(inicio),
                "fin": a_iso(fin),
                "duracion_s": duracion,
                "origen": origen,
                "salida_final": salida[-1500:],
            }
        )
        return ResultadoScript(fase_id, script, estado, codigo, duracion, salida)


class GestorTrabajos:
    """Permite un solo proceso largo a la vez y lo corre en un hilo para no bloquear el chat."""

    def __init__(self, sincrono: bool = False, al_terminar: Callable | None = None):
        self.sincrono = sincrono
        self.al_terminar = al_terminar
        self._lock = threading.Lock()
        self._hilo: threading.Thread | None = None
        self._estado: dict = {"activo": False}

    def iniciar(self, nombre: str, tarea: Callable, origen: str = "chat"):
        """`tarea(progreso)` debe devolver un texto. Devuelve (se_inicio, mensaje)."""
        with self._lock:
            if self._estado.get("activo"):
                return False, (
                    f"Ya hay un proceso en curso: {self._estado['nombre']} "
                    f"(desde {self._estado['inicio']}). Espera a que termine."
                )
            self._estado = {
                "activo": True,
                "nombre": nombre,
                "origen": origen,
                "inicio": a_iso(ahora()),
                "fin": None,
                "detalle": "",
                "resultado": None,
                "error": None,
            }
        if self.sincrono:
            self._correr(tarea)
            error = self.estado().get("error")
            if error:
                return True, f"Falló {nombre}.\n{error}"
            return True, f"Terminó: {nombre}."
        self._hilo = threading.Thread(target=self._correr, args=(tarea,), daemon=True)
        self._hilo.start()
        return True, f"Inicié {nombre} en segundo plano. Pregúntame «cómo va» para ver el avance."

    def estado(self) -> dict:
        with self._lock:
            return dict(self._estado)

    def esperar(self, timeout: float | None = None) -> None:
        if self._hilo is not None:
            self._hilo.join(timeout)

    def _progreso(self, detalle: str) -> None:
        with self._lock:
            self._estado["detalle"] = detalle

    def _correr(self, tarea: Callable) -> None:
        resultado, error = None, None
        try:
            resultado = tarea(self._progreso)
        except Exception as exc:  # el hilo nunca debe morir en silencio
            error = str(exc) or exc.__class__.__name__
        finally:
            with self._lock:
                self._estado.update(activo=False, fin=a_iso(ahora()), resultado=resultado, error=error)
            if self.al_terminar:
                try:
                    self.al_terminar()
                except Exception:
                    pass
