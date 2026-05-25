# NBA Tanking: detección con grafos/GNN + diseño de mecanismo de draft con RL

Proyecto de dos partes que se conectan:

- **Parte 2 (grafos / GNN):** aprende, a partir de los **quintetos en cancha**,
  qué equipos son **genuinamente malos** y cuáles **tankean** (sientan a su
  núcleo al final de temporada). Construye un grafo de co-minutos por
  equipo/temporada y aplica una GNN (Simplified Graph Convolution).
- **Parte 1 (RL):** un agente Q-learning decide *competir vs. tankear* y mide
  **cuánto tanking incentiva cada mecanismo de draft**: lotería pre-2019,
  reforma 2019 vigente, propuesta **3-2-1 con relegación (2026-27)** y la
  *Draft Wheel*.

**La conexión:** la Parte 2 estima la fuerza *real* de cada equipo (APM, cuando
sí compite), limpia de tanking; esa estimación calibra el simulador de la
Parte 1. Sin la Parte 2, el RL aprendería sobre datos contaminados.

## Cómo correr (rápido, datos sintéticos realistas)

```bash
pip install -r requirements.txt
python run_all.py
```

Genera todas las figuras y tablas en `outputs/`. Funciona sin internet.

## Cómo usar DATOS REALES de la NBA

En tu máquina (con internet), antes de `run_all.py`:

```bash
python src/data/ingest_real.py     # ~10-20 min, descarga vía nba_api
python run_all.py                  # mismo pipeline, ahora con datos reales
```

`ingest_real.py` baja quintetos (`leaguedashlineups`), standings y rosters de
las temporadas en `config.py`, en dos ventanas (antes / después del 1-mar), y
los guarda con **el mismo esquema** que el generador sintético: el resto del
código no cambia.

## Estructura

```
config.py                 parámetros globales
run_all.py                corre Parte 2 y Parte 1
src/data/
  synthetic.py            generador con tanking inyectado (ground truth)
  ingest_real.py          ingesta real vía nba_api  (córrelo tú, con internet)
  loader.py               loader unificado (real si existe, si no sintético)
src/common/utils.py       APM ridge + métricas talento/tanking
src/part2_graph/
  build_graph.py          grafo de co-minutos + features de nodo
  gnn.py                  GNN (Simplified Graph Convolution) + embeddings
  run_part2.py            entrena, evalúa (CV por temporada), figuras/tablas
src/part1_rl/
  mechanisms.py           4 mecanismos -> valor esperado de pick
  q_agent.py              simulador + Q-learning tank/compete
  run_part1.py            comparación multi-semilla, figuras/tablas
outputs/figures, outputs/tables
```

## Salidas

- `outputs/tables/part2_model_comparison.csv` — GNN vs baseline vs ablación.
- `outputs/tables/part2_classification.csv` — cada equipo: fuerza real,
  señal de tanking y categoría (genuinamente malo / tankea / competitivo).
- `outputs/tables/part1_mechanism_comparison.csv` — tanking incentivado y
  paridad por mecanismo.
- `outputs/figures/*.png` — ROC, vista de dos ejes, tanking por mecanismo,
  trade-off anti-tanking vs paridad.

## Nota metodológica honesta

En datos sintéticos el detector interpretable es casi perfecto **porque el
mecanismo de tanking está inyectado**: ese no es el resultado científico. El
valor está en (1) que la GNN recupera el patrón desde la estructura del grafo
**sin** codificar la regla a mano (generaliza a datos reales ruidosos), y
(2) que el pipeline corre idéntico sobre datos reales de la NBA. La validación
fuerte es ejecutar `ingest_real.py` y revisar temporadas de tanking
documentadas (76ers 2014-15, Suns 2017-18, carrera por Wembanyama 2022-23).
```
