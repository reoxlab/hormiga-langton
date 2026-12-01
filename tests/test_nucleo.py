"""Tests del núcleo de la hormiga de Langton.

Los valores fijados (posición, conteo, hash) salen de corridas verificadas
en Magi; si cambian, es que cambió el motor, no el test.
"""

import json

import pytest

from hormiga_langton.cli import main
from hormiga_langton.nucleo import (
    Hormiga,
    codificar,
    decodificar,
    desplazar_claves,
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


def test_codificar_decodificar_negativos():
    """Codificar/decodificar es ida y vuelta, también con negativos."""
    import numpy as np

    for fila, columna in [(0, 0), (2, -2), (-5, 7), (-2**31, 2**31 - 1), (123, -456)]:
        claves = np.array([codificar(fila, columna)], dtype=np.int64)
        f, c = decodificar(claves)
        assert (int(f[0]), int(c[0])) == (fila, columna)


def test_desplazar_claves_cruzando_cero():
    """Desplazar claves cruza columna 0 sin romper la fila (hallazgo ALTO).

    La suma lineal de claves falla aquí: codificar(0, 0) + ((2 << 32) - 2)
    da fila 1 en vez de 2. desplazar_claves debe dar (2, -2).
    """
    import numpy as np

    desplazadas = desplazar_claves({codificar(0, 0)}, 2, -2)
    assert desplazadas == {codificar(2, -2)}
    f, c = decodificar(np.array(sorted(desplazadas), dtype=np.int64))
    assert (int(f[0]), int(c[0])) == (2, -2)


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


def test_guardar_historial():
    """El historial registra posición y dirección tras cada paso."""
    _, hist = simular(5, guardar_historial=True)
    assert hist is not None
    filas, columnas, direcciones = hist
    assert (int(filas[-1]), int(columnas[-1])) == (0, -1)
    assert int(direcciones[-1]) == 3
    _, sin_hist = simular(5, guardar_historial=False)
    assert sin_hist is None


def test_instantaneas_orden_y_validacion():
    """Las instantáneas salen en orden y validan sus puntos."""
    h = Hormiga()
    fotos = h.instantaneas([0, 10, 100])
    assert [f["paso"] for f in fotos] == [0, 10, 100]
    assert (fotos[-1]["fila"], fotos[-1]["columna"]) == (h.fila, h.columna)
    with pytest.raises(ValueError):
        Hormiga().instantaneas([100, 10])
    with pytest.raises(ValueError):
        Hormiga().instantaneas([-5])
    h2 = Hormiga()
    h2.avanzar(50)
    with pytest.raises(ValueError):
        h2.instantaneas([40])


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


def test_autopista_exige_dos_ciclos():
    """Con menos de 2 ciclos no hay nada con qué comparar: error, no True."""
    with pytest.raises(ValueError):
        detectar_autopista(desde_paso=10_000, ciclos=1)
    with pytest.raises(ValueError):
        detectar_autopista(desde_paso=10_000, ciclos=0)
    with pytest.raises(ValueError):
        detectar_autopista(desde_paso=-1, ciclos=2)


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


def test_cli_simular_valida_argumentos():
    """El CLI rechaza pasos negativos y video-cada no positivo."""
    assert main(["simular", "--pasos", "-1"]) == 2
    assert main(["simular", "--pasos", "100", "--video-cada", "0"]) == 2


def test_cli_autopista():
    """El CLI de autopista devuelve 0 cuando verifica y 1 cuando no."""
    assert main(["autopista", "--desde", "10000", "--ciclos", "2"]) == 0
    assert main(["autopista", "--desde", "9500", "--ciclos", "2"]) == 1
    assert main(["autopista", "--desde", "10000", "--ciclos", "1"]) == 2


def test_render_un_frame(tmp_path):
    """El render escribe un PNG no vacío con la hormiga en vino."""
    from hormiga_langton.render import dibujar_instantanea

    h = Hormiga()
    h.avanzar(5_000)
    filas, columnas = h.coordenadas_negras()
    ruta = dibujar_instantanea(filas, columnas, h.fila, h.columna, h.direccion, tmp_path / "f.png")
    assert ruta.exists() and ruta.stat().st_size > 1_000


def test_generar_frames_y_video(tmp_path):
    """Frames con la plantilla por defecto + vídeo con su patrón: ida y vuelta."""
    from hormiga_langton.render import generar_frames, generar_video

    h = Hormiga()
    fotos = h.instantaneas([0, 100, 200])
    rutas = generar_frames(fotos, tmp_path / "frames", plantilla="tl_{i:05d}.png")
    assert len(rutas) == 3
    video = generar_video(tmp_path / "frames", tmp_path / "prueba.mp4", fps=30)
    assert video.exists() and video.stat().st_size > 1_000
