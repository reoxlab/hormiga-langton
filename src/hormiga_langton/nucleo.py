"""Núcleo de la hormiga de Langton: reglas, motor Numba y métricas.

Representación
-------------
La rejilla es infinita y dispersa: solo se guardan las casillas negras, en un
diccionario Numba ``Dict[int64, boolean]`` con clave ``(fila << 32) | (col &
0xFFFFFFFF)``. Así la simulación no tiene borde ni tamaño máximo: 10,000,000
de pasos caben sin redimensionar nada, y el estado es exactamente el conjunto
de casillas negras (nada más).

Direcciones: 0 = norte (-1, 0), 1 = este (0, +1), 2 = sur (+1, 0),
3 = oeste (0, -1). Girar a la derecha es ``(d + 1) % 4``; a la izquierda,
``(d + 3) % 4``.

Determinismo
------------
Sin aleatoriedad ni tiempo: dos corridas con los mismos pasos dan el mismo
estado bit a bit. El hash del estado (SHA-256 de las claves ordenadas) es la
firma canónica para comparar implementaciones entre lenguajes.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np
from numba import njit
from numba.typed import Dict
from numba.types import boolean, int64

# Vectores de avance por dirección: 0 norte, 1 este, 2 sur, 3 oeste.
DF = np.array([-1, 0, 1, 0], dtype=np.int64)
DC = np.array([0, 1, 0, -1], dtype=np.int64)
NOMBRES_DIRECCION = ("norte", "este", "sur", "oeste")

# Periodo de la autopista (104 pasos) y paso en que ya se la ve formada.
PERIODO_AUTOPISTA = 104
PASO_AUTOPISTA = 10_000


def codificar(fila: int, columna: int) -> int:
    """Codifica una casilla (fila, columna) en una sola clave int64.

    La fila ocupa los 32 bits altos y la columna los 32 bajos (en
    complemento a dos). La codificación es lineal: desplazar una clave por
    (df, dc) es sumarle ``(df << 32) + dc``, lo que permite comprobar que un
    patrón se repite desplazado sin decodificar nada.
    """
    return (int(fila) << 32) | (int(columna) & 0xFFFFFFFF)


def decodificar(claves: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Decodifica un array de claves en (filas, columnas) como int64."""
    filas = claves >> np.int64(32)
    columnas = claves & np.int64(0xFFFFFFFF)
    columnas = np.where(columnas >= np.int64(2**31), columnas - np.int64(2**32), columnas)
    return filas.astype(np.int64), columnas.astype(np.int64)


@njit(cache=True)
def _pasos_kernel(negras, fila, columna, direccion, n, hist_f, hist_c, hist_d, guardar_hist):
    """Avanza la hormiga ``n`` pasos sobre el diccionario de casillas negras.

    Parámetros:
        negras: Dict[int64, boolean] con las casillas negras (se modifica).
        fila, columna: posición actual de la hormiga.
        direccion: 0 norte, 1 este, 2 sur, 3 oeste.
        n: número de pasos a dar.
        hist_f, hist_c, hist_d: buffers de longitud ``n`` para el historial
            de posición/dirección tras cada paso (se ignoran si
            ``guardar_hist`` es falso).
        guardar_hist: si es verdadero, rellena los buffers de historial.

    Devuelve:
        (fila, columna, direccion) tras los ``n`` pasos.
    """
    for _ in range(n):
        clave = (fila << np.int64(32)) | (columna & np.int64(0xFFFFFFFF))
        if clave in negras:
            # Casilla negra: gira a la izquierda y la vuelve blanca.
            direccion = (direccion + 3) % 4
            del negras[clave]
        else:
            # Casilla blanca: gira a la derecha y la vuelve negra.
            direccion = (direccion + 1) % 4
            negras[clave] = True
        fila += DF[direccion]
        columna += DC[direccion]
        if guardar_hist:
            hist_f[_] = fila
            hist_c[_] = columna
            hist_d[_] = direccion
    return fila, columna, direccion


@dataclass(frozen=True)
class Resultado:
    """Resultado inmutable de una simulación."""

    pasos: int
    fila: int
    columna: int
    direccion: int
    celdas_negras: int
    # Caja envolvente de las casillas negras: (min_fila, max_fila, min_col, max_col).
    caja: tuple[int, int, int, int]
    # SHA-256 hexadecimal de las claves de casillas negras, ordenadas.
    hash_estado: str

    @property
    def nombre_direccion(self) -> str:
        """Nombre en español de la dirección final (norte/este/sur/oeste)."""
        return NOMBRES_DIRECCION[self.direccion]

    def como_diccionario(self) -> dict:
        """Representación JSON del resultado (métricas canónicas)."""
        return {
            "pasos": self.pasos,
            "posicion_final": [self.fila, self.columna],
            "direccion_final": self.nombre_direccion,
            "celdas_negras": self.celdas_negras,
            "caja": list(self.caja),
            "hash_estado": self.hash_estado,
        }


class Hormiga:
    """Una hormiga de Langton sobre una rejilla infinita, inicialmente blanca.

    La hormiga nace en (0, 0) mirando al norte. El estado completo es el
    conjunto de casillas negras más la posición y dirección de la hormiga.
    """

    def __init__(self) -> None:
        """Crea la hormiga en (0, 0) mirando al norte, rejilla en blanco."""
        self.negras = Dict.empty(key_type=int64, value_type=boolean)
        self.fila = 0
        self.columna = 0
        self.direccion = 0
        self.pasos = 0

    def claves(self) -> np.ndarray:
        """Claves int64 de las casillas negras, sin ordenar."""
        return np.array(list(self.negras.keys()), dtype=np.int64)

    def coordenadas_negras(self) -> tuple[np.ndarray, np.ndarray]:
        """Coordenadas (filas, columnas) de las casillas negras."""
        return decodificar(self.claves())

    def avanzar(self, n: int, guardar_historial: bool = False):
        """Avanza ``n`` pasos.

        Si ``guardar_historial`` es verdadero, devuelve el historial de
        (filas, columnas, direcciones) tras cada paso como tres arrays de
        longitud ``n``; si no, devuelve ``None``.
        """
        hist_f = np.empty(n, dtype=np.int64)
        hist_c = np.empty(n, dtype=np.int64)
        hist_d = np.empty(n, dtype=np.int64)
        self.fila, self.columna, self.direccion = _pasos_kernel(
            self.negras,
            np.int64(self.fila),
            np.int64(self.columna),
            np.int64(self.direccion),
            np.int64(n),
            hist_f,
            hist_c,
            hist_d,
            guardar_historial,
        )
        self.pasos += n
        if guardar_historial:
            return hist_f, hist_c, hist_d
        return None

    def resultado(self) -> Resultado:
        """Foto del estado actual: posición, conteo, caja y hash."""
        claves = self.claves()
        claves.sort()
        if claves.size == 0:
            caja = (0, 0, 0, 0)
        else:
            filas, columnas = decodificar(claves)
            caja = (
                int(filas.min()),
                int(filas.max()),
                int(columnas.min()),
                int(columnas.max()),
            )
        hash_estado = hashlib.sha256(claves.tobytes()).hexdigest()
        return Resultado(
            pasos=self.pasos,
            fila=int(self.fila),
            columna=int(self.columna),
            direccion=int(self.direccion),
            celdas_negras=int(claves.size),
            caja=caja,
            hash_estado=hash_estado,
        )

    def instantaneas(self, puntos: list[int]) -> list[dict]:
        """Avanza hasta cada punto de ``puntos`` (orden creciente) y toma una foto.

        Cada foto trae el paso, la posición y dirección de la hormiga y las
        coordenadas de las casillas negras en ese momento. Sirve para
        renderizar la evolución sin re-simular desde cero en cada foto.
        """
        fotos = []
        anterior = 0
        for punto in sorted(puntos):
            if punto < anterior:
                raise ValueError("los puntos de instantánea deben ir en orden creciente")
            self.avanzar(punto - anterior)
            anterior = punto
            filas, columnas = self.coordenadas_negras()
            fotos.append(
                {
                    "paso": punto,
                    "fila": int(self.fila),
                    "columna": int(self.columna),
                    "direccion": int(self.direccion),
                    "filas_negras": filas,
                    "columnas_negras": columnas,
                }
            )
        return fotos


def simular(pasos: int, guardar_historial: bool = False):
    """Simula ``pasos`` pasos desde la rejilla en blanco.

    Devuelve (Resultado, historial): el historial es la tupla
    (filas, columnas, direcciones) tras cada paso si ``guardar_historial``
    es verdadero, o ``None`` si no.
    """
    hormiga = Hormiga()
    historial = hormiga.avanzar(pasos, guardar_historial=guardar_historial)
    return hormiga.resultado(), historial


def detectar_autopista(
    desde_paso: int = PASO_AUTOPISTA,
    periodo: int = PERIODO_AUTOPISTA,
    ciclos: int = 6,
) -> dict:
    """Comprueba que, desde ``desde_paso``, la hormiga repite un ciclo de ``periodo`` pasos.

    Verificación en dos niveles por cada ciclo:
    1. La hormiga se desplaza siempre el mismo vector (df, dc) y termina
       mirando en la misma dirección.
    2. El conjunto de casillas que cambian durante el ciclo es el mismo del
       ciclo anterior, desplazado por ese vector (el patrón se repite).

    Devuelve un diccionario con ``verificado`` (bool), ``desde_paso``,
    ``periodo``, ``desplazamiento`` [df, dc], ``ciclos_comprobados`` y
    ``detalle`` (texto con lo que falló, si algo falló).
    """
    hormiga = Hormiga()
    hormiga.avanzar(desde_paso)
    anterior = set(int(k) for k in hormiga.claves())
    fila_ant, col_ant = hormiga.fila, hormiga.columna
    direccion_ant = hormiga.direccion
    desplazamiento = None
    for ciclo in range(ciclos):
        hormiga.avanzar(periodo)
        df = hormiga.fila - fila_ant
        dc = hormiga.columna - col_ant
        fila_ant, col_ant = hormiga.fila, hormiga.columna
        if desplazamiento is None:
            desplazamiento = (df, dc)
        elif (df, dc) != desplazamiento:
            return {
                "verificado": False,
                "desde_paso": desde_paso,
                "periodo": periodo,
                "desplazamiento": list(desplazamiento),
                "ciclos_comprobados": ciclo,
                "detalle": f"ciclo {ciclo}: desplazamiento ({df}, {dc}) distinto de {desplazamiento}",
            }
        if hormiga.direccion != direccion_ant:
            return {
                "verificado": False,
                "desde_paso": desde_paso,
                "periodo": periodo,
                "desplazamiento": list(desplazamiento),
                "ciclos_comprobados": ciclo,
                "detalle": f"ciclo {ciclo}: dirección final {hormiga.direccion}, esperada {direccion_ant}",
            }
        actual = set(int(k) for k in hormiga.claves())
        cambiadas_ahora = actual.symmetric_difference(anterior)
        # Las casillas que cambiaron en el ciclo anterior, desplazadas.
        turno = (desplazamiento[0] << 32) + desplazamiento[1]
        if ciclo > 0:
            esperadas = {k + turno for k in cambiadas_antes}
            if cambiadas_ahora != esperadas:
                return {
                    "verificado": False,
                    "desde_paso": desde_paso,
                    "periodo": periodo,
                    "desplazamiento": list(desplazamiento),
                    "ciclos_comprobados": ciclo,
                    "detalle": (
                        f"ciclo {ciclo}: el patrón de casillas cambiadas no es "
                        f"el anterior desplazado ({len(cambiadas_ahora)} vs "
                        f"{len(esperadas)} casillas)"
                    ),
                }
        cambiadas_antes = cambiadas_ahora
        anterior = actual
    return {
        "verificado": True,
        "desde_paso": desde_paso,
        "periodo": periodo,
        "desplazamiento": list(desplazamiento),
        "ciclos_comprobados": ciclos,
        "detalle": f"{ciclos} ciclos de {periodo} pasos con desplazamiento {desplazamiento}",
    }
