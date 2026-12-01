"""Línea de comandos de la hormiga de Langton.

Dos subcomandos:

- ``simular``: corre la simulación, imprime las métricas canónicas en JSON
  (la salida estable que usa la serie de comparación de lenguajes) y, si se
  pide, genera frames y vídeo timelapse.
- ``autopista``: verifica el ciclo de 104 pasos desde un paso dado.

Ejemplos:
    hormiga simular --pasos 12000
    hormiga simular --pasos 12000 --metricas metricas.json --frames-dir frames --video timelapse.mp4
    hormiga autopista --desde 9977 --ciclos 6
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

from hormiga_langton.nucleo import (
    PASO_AUTOPISTA,
    PERIODO_AUTOPISTA,
    Hormiga,
    detectar_autopista,
)
from hormiga_langton.render import generar_frames, generar_video

# Pasos muestreados para los frames del reel: lentos al inicio (simetría),
# cada vez más espaciados en el caos, y densos al aparecer la autopista.
MUESTRAS_REEL = [
    0, 25, 50, 100, 200, 400, 800, 1500, 3000, 5000,
    7000, 9000, 9500, 9900, 9977, 10100, 10400, 10800, 11200, 12000,
]


def _parsear_muestras(texto: str) -> list[int]:
    """Convierte "0,100,200" en [0, 100, 200]."""
    return [int(p) for p in texto.split(",") if p.strip()]


def _fallo(parser: argparse.ArgumentParser, mensaje: str) -> int:
    """Imprime un error de uso y devuelve el código de salida 2."""
    print(f"hormiga: error: {mensaje}", file=sys.stderr)
    parser.print_usage(sys.stderr)
    return 2


def cmd_simular(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    """Ejecuta ``simular``: corre una sola vez, mide, y opcionalmente renderiza."""
    if args.pasos < 0:
        return _fallo(parser, "--pasos no puede ser negativo")
    if args.video_cada <= 0:
        return _fallo(parser, "--video-cada debe ser mayor que 0")
    if args.metricas:
        Path(args.metricas).parent.mkdir(parents=True, exist_ok=True)

    # Una sola simulación: la unión de los puntos del reel y del vídeo se
    # recorre una vez y las fotos se reparten después.
    muestras = _parsear_muestras(args.muestras) if args.muestras else MUESTRAS_REEL
    muestras = sorted(set(m for m in muestras if 0 <= m <= args.pasos))
    puntos_video: list[int] = []
    if args.video:
        puntos_video = list(range(0, args.pasos + 1, args.video_cada))
        if not puntos_video or puntos_video[-1] != args.pasos:
            puntos_video.append(args.pasos)
    puntos = sorted(set(muestras) | set(puntos_video))
    if args.pasos not in puntos:
        puntos.append(args.pasos)
    hormiga = Hormiga()
    fotos = hormiga.instantaneas(puntos) if puntos else []
    if not fotos:
        hormiga.avanzar(args.pasos)

    if args.frames_dir:
        fotos_reel = [f for f in fotos if f["paso"] in set(muestras)]
        rutas = generar_frames(fotos_reel, args.frames_dir)
        print(f"frames: {len(rutas)} en {args.frames_dir}", file=sys.stderr)
    if args.video:
        fotos_video = [f for f in fotos if f["paso"] in set(puntos_video)]
        # Directorio temporal: no se mezclan frames de corridas previas ni
        # se deja basura en el directorio de trabajo.
        with tempfile.TemporaryDirectory(prefix="hormiga-timelapse-") as tmp:
            generar_frames(fotos_video, tmp, plantilla="tl_{i:05d}.png")
            generar_video(tmp, args.video, fps=args.fps)
        print(f"video: {args.video}", file=sys.stderr)

    resultado = hormiga.resultado()
    metricas = resultado.como_diccionario()
    if args.metricas:
        with open(args.metricas, "w", encoding="utf-8") as f:
            json.dump(metricas, f, indent=2, ensure_ascii=False)
    print(json.dumps(metricas, ensure_ascii=False))
    return 0


def cmd_autopista(args: argparse.Namespace) -> int:
    """Ejecuta ``autopista``: verifica el ciclo de 104 pasos."""
    try:
        det = detectar_autopista(desde_paso=args.desde, periodo=PERIODO_AUTOPISTA, ciclos=args.ciclos)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    print(json.dumps(det, ensure_ascii=False))
    return 0 if det["verificado"] else 1


def construir_parser() -> argparse.ArgumentParser:
    """Construye el parser de argumentos del CLI."""
    parser = argparse.ArgumentParser(
        prog="hormiga",
        description="Hormiga de Langton: dos reglas, caos y una autopista de 104 pasos.",
    )
    sub = parser.add_subparsers(dest="comando", required=True)
    p_sim = sub.add_parser("simular", help="Simula N pasos e imprime las métricas en JSON.")
    p_sim.add_argument("--pasos", type=int, default=12_000, help="Pasos a simular (def: 12000).")
    p_sim.add_argument("--metricas", help="Archivo JSON donde guardar las métricas.")
    p_sim.add_argument("--frames-dir", help="Directorio de los frames del reel.")
    p_sim.add_argument("--muestras", help="Pasos de los frames, separados por comas.")
    p_sim.add_argument("--video", help="MP4 timelapse a generar.")
    p_sim.add_argument("--video-cada", type=int, default=100, help="Pasos entre fotos del vídeo (def: 100).")
    p_sim.add_argument("--fps", type=int, default=30, help="FPS del vídeo (def: 30).")
    p_sim.set_defaults(func=cmd_simular)
    p_aut = sub.add_parser("autopista", help="Verifica el ciclo de 104 pasos.")
    p_aut.add_argument("--desde", type=int, default=PASO_AUTOPISTA, help="Paso desde el que comprobar (def: 10000).")
    p_aut.add_argument("--ciclos", type=int, default=6, help="Ciclos de 104 pasos a comprobar (def: 6).")
    p_aut.set_defaults(func=cmd_autopista)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Punto de entrada del comando ``hormiga``."""
    parser = construir_parser()
    args = parser.parse_args(argv)
    if args.comando == "simular":
        return args.func(args, parser)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
