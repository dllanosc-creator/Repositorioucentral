"""Línea de comandos del asistente: sirve para probar, para tareas programadas del sistema
(Programador de tareas de Windows o cron) y para ejecutar el pipeline sin abrir la app.

    python -m asistente estado
    python -m asistente buscar "calidad del aire" -k 5 --anio 2023
    python -m asistente ejecutar actualizacion
    python -m asistente ejecutar fase:6
    python -m asistente programadas        # revisa y lanza lo vencido (úsalo cada 5-15 min)
    python -m asistente bitacora -n 10
"""

from __future__ import annotations

import argparse
import sys

from .nucleo import Sesion, crear_asistente


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="asistente", description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = p.add_subparsers(dest="comando", required=True)

    sub.add_parser("estado", help="Resumen del corpus y del último proceso")

    b = sub.add_parser("buscar", help="Busca trabajos de grado")
    b.add_argument("tema")
    b.add_argument("-k", type=int, default=5)
    b.add_argument("--modo", choices=["lexico", "semantico", "hibrido"])
    b.add_argument("--anio", type=int)

    e = sub.add_parser("ejecutar", help="Ejecuta un proceso y espera a que termine")
    e.add_argument("objetivo", help="actualizacion | fase:N | cosecha")

    sub.add_parser("programadas", help="Lanza las tareas programadas que ya vencieron (una sola revisión)")

    g = sub.add_parser("bitacora", help="Últimas ejecuciones")
    g.add_argument("-n", type=int, default=10)
    return p


def main(argv=None) -> int:
    args = _parser().parse_args(argv)
    try:
        asistente = crear_asistente(sincrono=True)
    except Exception as exc:
        print(f"No pude iniciar el asistente: {exc}", file=sys.stderr)
        return 2
    if asistente.aviso_conexion:
        print(asistente.aviso_conexion, file=sys.stderr)

    if args.comando == "estado":
        print(asistente.responder("cuántos documentos hay", Sesion()).texto)
        print()
        print(asistente.responder("cómo va", Sesion()).texto)
    elif args.comando == "buscar":
        print(asistente.buscar_texto(args.tema, args.k, args.modo, args.anio))
    elif args.comando == "ejecutar":
        iniciado, mensaje = asistente.lanzar_objetivo(args.objetivo, "cli")
        print(mensaje)
        estado = asistente.trabajos.estado()
        if estado.get("error"):
            print(estado["error"], file=sys.stderr)
            return 1
        if estado.get("resultado"):
            print(estado["resultado"])
        return 0 if iniciado else 1
    elif args.comando == "programadas":
        mensajes = asistente.programador.tick()
        print("\n".join(mensajes) if mensajes else "No hay tareas vencidas.")
        if asistente.trabajos.estado().get("error"):
            print(asistente.trabajos.estado()["error"], file=sys.stderr)
            return 1
    elif args.comando == "bitacora":
        print(asistente.texto_bitacora(args.n))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
