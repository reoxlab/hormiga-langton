"""Render estilo papel para la hormiga de Langton (frames y vídeo).

Estética del reel: fondo blanco, casillas negras, hormiga en vino (#80001E,
color de marca Reox Lab). Sin ejes ni adornos: solo la rejilla y la hormiga.
Las ventanas siguen a la hormiga (centradas en ella), para que el caos y la
autopista se lean a la misma escala en el vídeo.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COLOR_VINO = "#80001E"

# Ángulo del marcador triangular por dirección: 0 norte, 1 este, 2 sur, 3 oeste.
ANGULOS_MARCADOR = (0, -90, 180, 90)


def dibujar_instantanea(
    filas_negras: np.ndarray,
    columnas_negras: np.ndarray,
    fila_hormiga: int,
    columna_hormiga: int,
    direccion: int,
    ruta: str | Path,
    titulo: str | None = None,
    lado_ventana: int | None = 160,
    dpi: int = 150,
) -> Path:
    """Dibuja una instantánea de la rejilla en ``ruta`` (PNG).

    Parámetros:
        filas_negras, columnas_negras: coordenadas de las casillas negras.
        fila_hormiga, columna_hormiga: posición de la hormiga.
        direccion: 0 norte, 1 este, 2 sur, 3 oeste.
        ruta: archivo PNG de salida.
        titulo: texto opcional arriba (p. ej. el número de paso).
        lado_ventana: si se da, recorta a una ventana cuadrada de ese lado
            centrada en la hormiga; si es None, encuadra toda la caja
            envolvente de casillas negras con margen.
        dpi: resolución del PNG.

    Devuelve la ruta del archivo escrito.
    """
    ruta = Path(ruta)
    if lado_ventana is not None:
        mitad = lado_ventana // 2
        f_min, f_max = fila_hormiga - mitad, fila_hormiga + mitad
        c_min, c_max = columna_hormiga - mitad, columna_hormiga + mitad
    elif filas_negras.size:
        f_min, f_max = int(filas_negras.min()) - 5, int(filas_negras.max()) + 5
        c_min, c_max = int(columnas_negras.min()) - 5, int(columnas_negras.max()) + 5
    else:
        f_min, f_max, c_min, c_max = -5, 5, -5, 5
    alto = f_max - f_min + 1
    ancho = c_max - c_min + 1
    rejilla = np.zeros((alto, ancho), dtype=np.uint8)
    dentro = (
        (filas_negras >= f_min)
        & (filas_negras <= f_max)
        & (columnas_negras >= c_min)
        & (columnas_negras <= c_max)
    )
    rejilla[filas_negras[dentro] - f_min, columnas_negras[dentro] - c_min] = 1
    fig, ax = plt.subplots(figsize=(8, 8))
    fig.patch.set_facecolor("white")
    ax.imshow(rejilla, cmap=matplotlib.colors.ListedColormap(["white", "black"]),
              interpolation="nearest", vmin=0, vmax=1)
    ax.plot(
        columna_hormiga - c_min,
        fila_hormiga - f_min,
        marker=(3, 0, ANGULOS_MARCADOR[direccion]),
        markersize=18,
        markerfacecolor=COLOR_VINO,
        markeredgecolor=COLOR_VINO,
    )
    ax.set_xlim(-0.5, ancho - 0.5)
    ax.set_ylim(alto - 0.5, -0.5)
    ax.axis("off")
    if titulo:
        ax.set_title(titulo, fontsize=14, color="#131315", pad=10)
    try:
        fig.savefig(ruta, dpi=dpi, facecolor="white", bbox_inches="tight", pad_inches=0.1)
    finally:
        plt.close(fig)
    return ruta


def generar_frames(
    fotos: list[dict],
    dir_salida: str | Path,
    lado_ventana: int | None = 160,
    plantilla: str = "frame_{i:04d}_paso_{paso:06d}.png",
) -> list[Path]:
    """Genera un PNG por foto (ver ``Hormiga.instantaneas``) en ``dir_salida``.

    ``plantilla`` nombra cada archivo con ``{i}`` (índice) y ``{paso}``.
    Devuelve la lista de rutas, en el mismo orden de las fotos.
    """
    dir_salida = Path(dir_salida)
    dir_salida.mkdir(parents=True, exist_ok=True)
    rutas = []
    for i, foto in enumerate(fotos):
        ruta = dir_salida / plantilla.format(i=i, paso=foto["paso"])
        dibujar_instantanea(
            foto["filas_negras"],
            foto["columnas_negras"],
            foto["fila"],
            foto["columna"],
            foto["direccion"],
            ruta,
            titulo=f"Paso {foto['paso']:,}".replace(",", " "),
            lado_ventana=lado_ventana,
        )
        rutas.append(ruta)
    return rutas


def generar_video(
    dir_frames: str | Path,
    salida: str | Path,
    fps: int = 30,
    patron: str = "tl_%05d.png",
) -> Path:
    """Monta los PNG de ``dir_frames`` que casen con ``patron`` en un MP4 con ffmpeg.

    El patrón por defecto (``tl_%05d.png``) es el que escribe
    ``generar_frames`` cuando se le pasa ``plantilla="tl_{i:05d}.png"``;
    si los frames se generaron con otra plantilla, hay que pasar el patrón
    correspondiente (con ``%05d`` se admiten hasta 99,999 frames).
    Usa libx264 con píxeles yuv420p (compatible con reproductores y
    editores). Devuelve la ruta del vídeo. Falla con RuntimeError si ffmpeg
    devuelve un código distinto de cero.
    """
    dir_frames = Path(dir_frames)
    salida = Path(salida)
    salida.parent.mkdir(parents=True, exist_ok=True)
    patron = str(dir_frames / patron)
    cmd = [
        "ffmpeg", "-y", "-framerate", str(fps),
        "-i", patron, "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", str(salida),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg falló ({proc.returncode}): {proc.stderr[-500:]}")
    return salida
