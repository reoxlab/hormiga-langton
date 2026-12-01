"""Hormiga de Langton: autómata celular con dos reglas.

Una hormiga camina sobre una rejilla infinita, inicialmente blanca:

- Casilla blanca: gira a la derecha, la vuelve negra y avanza.
- Casilla negra: gira a la izquierda, la vuelve blanca y avanza.

Sin aleatoriedad, sin memoria global. Tras ~10,000 pasos de caos aparente,
la hormiga construye una autopista: el mismo patrón de 104 pasos, repetido
para siempre en diagonal.

El simulador es determinista y autocontenido: es también candidato a
problema de referencia para la serie de comparación de lenguajes de Reox Lab
(ver docs/problema-referencia.md).
"""

from hormiga_langton.nucleo import (
    NOMBRES_DIRECCION,
    Hormiga,
    Resultado,
    codificar,
    decodificar,
    desplazar_claves,
    detectar_autopista,
    simular,
)

__all__ = [
    "Hormiga",
    "NOMBRES_DIRECCION",
    "Resultado",
    "codificar",
    "decodificar",
    "desplazar_claves",
    "detectar_autopista",
    "simular",
]
