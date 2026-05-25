"""
Configuracion global del proyecto.

Detección de tanking en la NBA y diseño de mecanismos de draft.
- Parte 2 (grafos/GNN): separar equipos genuinamente malos de equipos que tankean.
- Parte 1 (RL): comparar mecanismos de asignación de pick por su incentivo a tankear.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_RAW = ROOT / "data" / "raw"
DATA_PROC = ROOT / "data" / "processed"
OUT_FIG = ROOT / "outputs" / "figures"
OUT_TAB = ROOT / "outputs" / "tables"
for _p in (DATA_RAW, DATA_PROC, OUT_FIG, OUT_TAB):
    _p.mkdir(parents=True, exist_ok=True)

# --- Datos ---
N_TEAMS = 30
GAMES_PER_TEAM = 82
SEASONS = [f"{y}-{str(y + 1)[-2:]}" for y in range(2014, 2026)]  # 2014-15 ... 2025-26
SPLIT_GAME = 60          # frontera early / late (post trade-deadline aprox.)
ROSTER_SIZE = 12
SEED = 42

# Fraccion de equipos-temporada que tankean (entre los que no llegan a playoffs)
TANK_FRACTION = 0.45

# --- Parte 1 (RL) ---
RL_EPISODES = 4000
RL_GAMMA = 0.97
RL_ALPHA = 0.15
RL_EPS_START = 1.0
RL_EPS_END = 0.05

# Valor economico-deportivo relativo de ganar un partido frente al valor del pick.
# Calibra el trade-off del agente: subirlo => menos incentivo a tankear.
WIN_VALUE = 1.0
PICK_VALUE_SCALE = 25.0
