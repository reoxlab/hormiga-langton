# Hormiga de Langton

Autómata celular con dos reglas, sin aleatoriedad, que genera orden complejo
a partir de lo trivial. Proyecto de matemáticas visuales de Reox Lab
(independiente de la serie de neuroevolución).

## Las dos reglas

Sobre una rejilla infinita, inicialmente en blanco:

- **Casilla blanca:** la hormiga gira a la derecha, la vuelve negra y avanza.
- **Casilla negra:** la hormiga gira a la izquierda, la vuelve blanca y avanza.

## Las tres fases (tablero inicial en blanco)

1. **Simetría** (primeros cientos de pasos): patrones ordenados y casi
   simétricos alrededor del origen.
2. **Caos** (~10,000 pasos): movimiento de apariencia aleatoria, una nube
   irregular difícil de predecir a simple vista.
3. **Autopista** (alrededor del paso 10,000): la hormiga construye
   espontáneamente una estructura diagonal repetitiva: **el mismo patrón de
   104 pasos repetido para siempre**, con desplazamiento (2, -2) por ciclo.

Dato matemático: está **probado** que la hormiga nunca queda encerrada (su
trayectoria no queda acotada ni atrapada en un ciclo cerrado finito). Sigue
**sin probar** (conjetura abierta) si siempre termina construyendo la
autopista desde cualquier configuración inicial finita.

## Verificado

- **Autopista:** el ciclo de 104 pasos se verifica desde el paso **9,977**
  (6 ciclos comprobados: mismo desplazamiento (2, -2), misma dirección
  final, y el patrón de casillas que cambia es el anterior desplazado).
  En el paso 9,500 todavía no hay ciclo: sigue el caos.
- **Determinismo:** dos corridas de 12,000 pasos dan el mismo estado bit a bit.
- **Rendimiento** (Magi, Intel i7-7700, Python + Numba, rejilla dispersa):
  100,000 pasos en 0.06 s; 1,000,000 en 0.82 s; 10,000,000 en 5.42 s.

## Uso

```bash
# Entorno (Magi): venv con Numba
~/venvs/hormiga-langton/bin/python -m hormiga_langton simular --pasos 12000

# Métricas canónicas en JSON + frames del reel + vídeo timelapse
~/venvs/hormiga-langton/bin/python -m hormiga_langton simular --pasos 12000 \
    --metricas docs/metricas-12000.json --frames-dir frames --video timelapse.mp4

# Verificar la autopista
~/venvs/hormiga-langton/bin/python -m hormiga_langton autopista --desde 9977 --ciclos 6
```

El comando `hormiga` queda instalado con `pip install -e .` (ver
`pyproject.toml`).

## Estructura

- `src/hormiga_langton/nucleo.py`: reglas, motor Numba (rejilla dispersa),
  métricas y detección de la autopista.
- `src/hormiga_langton/render.py`: frames estilo papel (fondo blanco,
  casillas negras, hormiga en vino #80001E) y vídeo con ffmpeg.
- `src/hormiga_langton/cli.py`: línea de comandos (`simular`, `autopista`).
- `tests/`: 10 tests (primeros pasos a mano, valores fijados, determinismo,
  autopista, 1,000,000 de pasos, CLI, render).
- `docs/problema-referencia.md`: especificación exacta para implementar el
  mismo problema en otros lenguajes (serie de comparación de lenguajes).
- `docs/metricas-*.json`: métricas canónicas con hash del estado.

## Reel

38–45 s, 4 actos (ver el brief en Obsidian `Proyectos/hormiga-langton`):
gancho y reglas (0–8 s), simetría y caos (8–20 s), la autopista (20–32 s),
probado vs. abierto (32–43 s). Frames de hitos en `frames/` y timelapse en
`timelapse.mp4` (generados, no versionados).

## Licencia

MIT. Autor: Francisco Peña Gallardo (Reox Lab).
