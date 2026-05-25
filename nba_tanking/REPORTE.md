# Detección de *tanking* en la NBA con grafos/GNN y diseño de mecanismos de draft con aprendizaje por refuerzo

**Proyecto de materia — análisis de datos deportivos con grafos y RL**

---

## 1. Problema y motivación

El *tanking* —perder partidos a propósito al final de temporada para mejorar la
posición en el draft— erosiona la integridad competitiva de la NBA. El
problema tiene dos caras que este proyecto aborda por separado y luego conecta:

1. **Medición (¿quién tankea?).** Un equipo con mal récord puede ser
   *genuinamente malo* (poco talento) o estar *tankeando* (tiene talento pero
   sienta a su núcleo). El récord por sí solo no los distingue.
2. **Diseño (¿qué reglas reducen el tanking?).** La liga puede cambiar cómo se
   asignan los picks. ¿Qué mecanismo reduce el incentivo a perder sin destruir
   la paridad (la capacidad de los malos de reconstruir vía draft)?

Esto no es hipotético: la NBA aplanó las probabilidades de lotería en 2019 y,
para **2026-27**, evalúa una reforma con **zona de relegación** (los tres
peores equipos reciben *menos* balines que los siguientes) y prohibición de
ganar el pick #1 en años consecutivos. El proyecto reproduce ese debate con
datos y modelos.

## 2. Datos

Se usan tres tablas por temporada (2014-15 a 2023-24): **quintetos** (5-man
lineups: jugadores en cancha, minutos, plus/minus), **standings** finales y
**rosters**. La ingesta real se hace con `nba_api`
(`leaguedashlineups`, `leaguestandingsv3`, `commonteamroster`) dividiendo la
temporada en dos ventanas (antes / después del 1 de marzo, cuando arranca el
tanking post trade-deadline).

Por restricciones de entorno y de tiempo, se incluye además un **generador
sintético realista** que produce el **mismo esquema** y *inyecta* tanking como
*ground truth* (algunos equipos no-playoff reducen los minutos de su núcleo con
intensidad variable; se añaden equipos honestos con un titular lesionado como
confusor). Todo el pipeline corre idéntico con datos reales o sintéticos: el
camino real solo requiere ejecutar `ingest_real.py`.

## 3. Parte 2 — Detección con grafos y GNN

**Grafo de co-minutos.** Por cada equipo/temporada/ventana se construye un
grafo no dirigido: nodos = jugadores; peso de arista = minutos compartidos en
cancha; features de nodo = cuota de minutos, diversidad de quintetos,
plus/minus medio, valor APM estimado y centralidad ponderada. *Ninguna* feature
usa la habilidad latente, por lo que el método es válido en datos reales.

**Estimación de fuerza real (APM ridge).** Un modelo ridge ponderado por
minutos atribuye el plus/minus de cada quinteto a sus jugadores, estimando el
valor individual *cuando el equipo sí compite* (ventana early). El top-5 da la
**fuerza real** del equipo, limpia de tanking. En sintético correlaciona
**0.987** con la habilidad latente verdadera: la estimación es fiable y no
depende de etiquetas.

**GNN (Simplified Graph Convolution).** Se propagan las features *K=2* veces
sobre la adyacencia normalizada y se agrupan (mean+max) los grafos *late* y
*early*; el embedding final concatena ambos y su diferencia (el término *delta*
captura el cambio estructural: el núcleo pierde minutos y centralidad al final).
Un clasificador logístico se entrena con **validación cruzada agrupada por
temporada** (las temporadas de prueba nunca se ven en entrenamiento: sin fuga).

**Resultados.**

| Modelo | Accuracy | Precisión | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| GNN (SGC) sobre el grafo | 0.953 | 0.848 | 0.933 | 0.889 | **0.986** |
| Baseline interpretable (minutos del núcleo) | 0.997 | 0.984 | 1.000 | 0.992 | 1.000 |
| GNN sin término *delta* (ablación) | 0.940 | 0.800 | 0.933 | 0.862 | 0.980 |

El baseline interpretable es casi perfecto **porque en datos sintéticos el
mecanismo de tanking es, por construcción, justo esa regla**: no es el
resultado científico. Lo relevante es que **la GNN recupera el patrón desde la
estructura del grafo sin que se le codifique la regla**, lo que es lo que
generaliza a datos reales ruidosos; y la ablación confirma que el cambio
estructural early→late aporta señal (AUC 0.986 → 0.980).

La salida operativa (`part2_classification.csv`) clasifica cada equipo en
*competitivo*, *genuinamente malo (récord confiable)* o *tankea (no usar su
récord)*, combinando la fuerza real (APM) con la probabilidad de tanking
predicha por la GNN. Esa estimación de fuerza real es la que alimenta la
Parte 1.

## 4. Parte 1 — Diseño de mecanismo con aprendizaje por refuerzo

**Mecanismos.** Para cuatro sistemas se calcula, vía Monte Carlo de la
lotería, el valor esperado de pick por posición de peor-récord: lotería
**pre-2019** (empinada), **reforma 2019** vigente, **propuesta 3-2-1** con
relegación (2026-27) y **Draft Wheel** determinista. Gradiente
valor(peor)−valor(10º peor): pre-2019 **+0.53**, 2019 **+0.38**, 3-2-1
**+0.15**, wheel **0.00**.

**Agente.** Un equipo con boleto a lotería decide, en cada bloque de la recta
final, *competir* o *tankear* (baja su probabilidad de ganar). Estado =
(bloque, posición provisional en lotería). Recompensa = utilidad por victorias
+ valor del pick terminal según el mecanismo. Se entrena por **Q-learning
tabular** con ε decreciente, en **6 semillas** por mecanismo (robustez).

**Resultados (media ± sd sobre 6 semillas).**

| Mecanismo | % tanking | Victorias sacrificadas | Paridad (pick del peor) |
|---|---|---|---|
| Lotería pre-2019 (empinada) | **0.542 ± 0.066** | 3.11 | 0.720 |
| Reforma 2019 (vigente) | 0.433 ± 0.024 | 2.49 | 0.616 |
| Propuesta 3-2-1 (relegación) | **0.268 ± 0.022** | 1.54 | 0.532 |
| Draft Wheel (determinista) | 0.157 ± 0.039 | 0.91 | 0.301 |

**Lectura.** Existe un trade-off de diseño claro. La lotería pre-2019
maximizaba el tanking; la reforma de 2019 lo redujo parcialmente; la **Draft
Wheel lo casi elimina pero hunde la paridad** (el peor equipo recibe muy poco
valor de pick: no puede reconstruir vía draft); la **propuesta 3-2-1 con
relegación es el mejor compromiso**: corta el tanking ~38 % respecto al sistema
vigente conservando una paridad razonable. El modelo reproduce el argumento
real detrás de la reforma 2026-27.

## 5. Conexión entre las dos partes

La Parte 2 estima la fuerza real de cada equipo (APM, jugando a competir),
*limpia de tanking*. Esa distribución de fuerzas calibra el simulador de la
Parte 1: sin ella, el RL aprendería sobre récords contaminados por el propio
fenómeno que se quiere estudiar. Medición y diseño se retroalimentan.

## 6. Limitaciones y trabajo futuro

- En sintético la separación es casi perfecta porque el mecanismo está
  inyectado; la validación fuerte es ejecutar `ingest_real.py` y contrastar con
  temporadas de tanking documentadas (76ers 2014-15, Suns 2017-18, carrera por
  Wembanyama 2022-23, Jazz/Wizards 2024-25).
- La GNN es una SGC (lineal); una GraphSAGE/GAT entrenada extremo a extremo
  podría capturar interacciones más finas.
- El agente RL es de un equipo en campo medio; un escenario multi-agente
  (todos los equipos aprenden simultáneamente) modelaría el equilibrio de forma
  más realista.
- La prohibición de #1 consecutivos (regla 2026-27) requiere un modelo
  multi-temporada; aquí se modela solo la relegación.

## 7. Cómo reproducir

```bash
pip install -r requirements.txt
python run_all.py                       # datos sintéticos, sin internet
# Datos reales:
python src/data/ingest_real.py          # en tu máquina, con internet (~15 min)
python run_all.py                       # mismo pipeline, datos reales
```

Salidas en `outputs/figures/` y `outputs/tables/`.
