# La hormiga de Langton como problema de referencia (serie de lenguajes)

Problema autocontenido, determinista y con verificación exacta, para medir
rendimiento (o ergonomía) entre lenguajes con la misma lógica.

## Especificación exacta

- **Rejilla:** infinita, inicialmente toda blanca. Coordenadas enteras
  `(fila, columna)`; la fila crece hacia el sur y la columna hacia el este.
- **Estado inicial:** hormiga en `(0, 0)` mirando al **norte**.
- **Direcciones:** 0 = norte `(-1, 0)`, 1 = este `(0, +1)`, 2 = sur `(+1, 0)`,
  3 = oeste `(0, -1)`.
- **Regla por paso:** si la casilla es blanca, girar a la derecha
  (`(d + 1) % 4`), volverla negra y avanzar una casilla; si es negra, girar
  a la izquierda (`(d + 3) % 4`), volverla blanca y avanzar una casilla.
- **Sin aleatoriedad, sin entrada, sin tiempo:** el resultado depende solo
  del número de pasos.

## Salida canónica (JSON)

Tras `N` pasos, la implementación debe imprimir:

```json
{
  "pasos": 12000,
  "posicion_final": [32, -56],
  "direccion_final": "norte",
  "celdas_negras": 952,
  "caja": [-22, 34, -57, 29],
  "hash_estado": "68e39d32..."
}
```

- `posicion_final`: `[fila, columna]` de la hormiga.
- `direccion_final`: `"norte"`, `"este"`, `"sur"` u `"oeste"`.
- `celdas_negras`: número de casillas negras.
- `caja`: `[min_fila, max_fila, min_columna, max_columna]` de las casillas negras.
  Si no hay casillas negras, la caja es `[0, 0, 0, 0]` (idéntica a una única
  casilla negra en `(0, 0)`; el conteo las distingue).
- Rango de coordenadas de la codificación 32+32 bits: cada coordenada debe
  estar en `[-2**31, 2**31 - 1]`; fuera de ese rango la clave deja de ser
  única.
- `hash_estado`: SHA-256 hexadecimal (64 caracteres) de las claves de las
  casillas negras ordenadas, donde cada clave es `(fila << 32) | (columna &
  0xFFFFFFFF)` como entero de 64 bits con signo, serializada en little-endian
  (8 bytes por clave, claves en orden ascendente).

## Valores canónicos (referencia Python + Numba, Magi)

| Pasos | Posición final | Dirección | Negras | Caja | Hash (primeros 16) |
| --- | --- | --- | --- | --- | --- |
| 12,000 | (32, -56) | norte | 952 | (-22, 34, -57, 29) | `68e39d322899bc5b` |
| 100,000 | (1726, -1748) | norte | 11,108 | (-22, 1727, -1749, 29) | `f1b3808221fa8bd3` |
| 1,000,000 | (19032, -19056) | norte | 114,952 | (-22, 19034, -19057, 29) | `9b6c5b0fe1860c64` |
| 10,000,000 | (192108, -192130) | norte | 1,153,412 | (-22, 192112, -192133, 29) | `093220e980731227` |

Hashes completos en `docs/metricas-*.json` de este repo. Si una
implementación no reproduce estos valores exactos, tiene un error (no es
cuestión de redondeo: todo es entero y determinista).

## Verificación de la autopista

Desde el paso 9,977, cada bloque de 104 pasos desplaza a la hormiga
exactamente `(2, -2)` (fila +2, columna -2), termina mirando en la misma
dirección, y el conjunto de casillas que cambian es el del ciclo anterior
desplazado por ese vector. En el paso 9,500 esto todavía NO se cumple
(sigue el caos). Una implementación correcta debe reproducir ambos hechos.

## Métricas de rendimiento a reportar

- Tiempo de pared (caliente, sin contar compilación) para 100,000,
  1,000,000 y 10,000,000 de pasos, en la misma máquina.
- Referencia (Magi, Intel i7-7700 @ 3.60 GHz, 30 GB RAM, Python 3.11 +
  Numba 0.68.1, rejilla dispersa): 0.06 s / 0.82 s / 5.42 s
  (~1.2–1.8 M pasos/s); memoria máxima ~289 MB a 10 M pasos.
