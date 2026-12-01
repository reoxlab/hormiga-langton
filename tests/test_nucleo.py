"""Tests del núcleo de la hormiga de Langton.

Los valores fijados (posición, conteo, hash) salen de corridas verificadas
en Magi; si cambian, es que cambió el motor, no el test.
"""

import json

import numpy as np
import pytest

from hormiga_langton.cli import main
from hormiga_langton.nucleo import (
    Hormiga,
    detectar_autopista,
    simular,
)


def test_primeros_pasos_bloque_2x2():
    """Los primeros 5 pasos forman el bloque 2x2 clásico, a mano."""
    h = Hormiga()
    h.avanzar(1)
    assert (h.fila, h.columna, h.direccion) == (0, 1, 1)
    assert len(h.negras) == 1
    h.avanzar(3)
    assert (h.fila, h.columna, h.direccion) == (0, 0, 0)
    assert len(h.negras) == 4
    h.avanzar(1)
    # La casilla (0, 0) es negra: gira a la izquierda y la vuelve blanca.
    assert (h.fila, h.columna, h.direccion) == (0, -1, 3)
    assert len(h.negras) == 3


def test_doce_mil_pasos_valores_fijados():
    """12,000 pasos: posición, conteo, caja y hash fijados."""
    r, _ = simular(12_000)
    assert (r.fila, r.columna) == (32, -56)
    assert r.nombre_direccion == "norte"
    assert r.celdas_negras == 952
    assert r.caja == (-22, 34, -57, 29)
    assert r.hash_estado.startswith("68e39d322899bc5b")


def test_determinismo():
    """Dos corridas de 12,000 pasos dan el mismo estado bit a bit."""
    r1, _ = simular(12_000)
    r2, _ = simular(12_000)
    assert r1 == r2


def test_autopista_desde_9977():
    """Desde el paso 9,977 el ciclo de 104 pasos se repite desplazado (2, -2)."""
    det = detectar_autopista(desde_paso=9_977, ciclos=3)
    assert det["verificado"] is True
    assert det["periodo"] == 104
    assert det["desplazamiento"] == [2, -2]


def test_autopista_desde_10000():
    """Desde el paso 10,000 la autopista también verifica."""
    det = detectar_autopista(desde_paso=10_000, ciclos=3)
    assert det["verificado"] is True
    assert det["desplazamiento"] == [2, -2]


def test_antes_de_la_autopista_no_verifica():
    """En pleno caos (paso 9,500) no hay ciclo de 104 pasos."""
    det = detectar_autopista(desde_paso=9_500, ciclos=3)
    assert det["verificado"] is False


def test_un_millon_de_pasos():
    """1,000,000 de pasos: el diseño disperso aguanta sin crecer la rejilla."""
    r, _ = simular(1_000_000)
    assert (r.fila, r.columna) == (19032, -19056)
    assert r.celdas_negras == 114_952
    assert r.hash_estado.startswith("9b6c5b0fe1860c64")


def test_cli_simular_json(capsys):
    """El CLI imprime las métricas canónicas en JSON."""
    assert main(["simular", "--pasos", "100"]) == 0
    metricas = json.loads(capsys.readouterr().out)
    assert metricas["pasos"] == 100
    assert metricas["celdas_negras"] > 0
    assert "hash_estado" in metricas


def test_cli_autopista():
    """El CLI de autopista devuelve 0 cuando verifica y 1 cuando no."""
    assert main(["autopista", "--desde", "10000", "--ciclos", "2"]) == 0
    assert main(["autopista", "--desde", "9500", "--ciclos", "2"]) == 1


def test_render_un_frame(tmp_path):
    """El render escribe un PNG no vacío con la hormiga en vino."""
    from hormiga_langton.render import dibujar_instantanea

    h = Hormiga()
    h.avanzar(5_000)
    filas, columnas = h.coordenadas_negras()
    ruta = dibujar_instantanea(filas, columnas, h.fila, h.columna, h.direccion, tmp_path / "f.png")
    assert ruta.exists() and ruta.stat().st_size > 1_000
