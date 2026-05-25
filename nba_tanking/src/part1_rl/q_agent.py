"""
Parte 1 — Simulador de fin de temporada + agente Q-learning.

Un equipo con boleto a lotería decide, en cada bloque de partidos de la recta
final, COMPETIR o TANKEAR. Tankear baja su probabilidad de ganar -> peor
récord -> (según el mecanismo) mejor pick esperado. El agente aprende la
política óptima por Q-learning tabular y leemos cuánto tanking INCENTIVA cada
mecanismo en equilibrio.

Estado:  (bloque_t, posición_provisional_en_lotería 1..14)
Acción:  0 = competir, 1 = tankear
Recompensa: por bloque  WIN_VALUE * victorias
            terminal    PICK_VALUE_SCALE * ev[posición_final]

Las otras 13 franquicias de lotería son un campo medio (prob. de victoria
fija por episodio). La posición = 1 + (#rivales con menos victorias) -> pos 1
es el peor récord.
"""
import sys
from pathlib import Path
import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[2]))
import config as C
from src.part1_rl.mechanisms import expected_pick_values, N_LOTTERY

T_BLOCKS = 8          # bloques en la recta final
G_PER_BLOCK = 3       # partidos por bloque (~24 juegos finales)
P_COMPETE = 0.42      # prob. de ganar compitiendo (equipo flojo de lotería)
P_TANK = 0.18         # prob. de ganar tankeando


def _position(my_w, opp_w):
    return 1 + int(np.sum(opp_w < my_w))      # 1 = menos victorias = peor


def train(system: str, episodes: int = C.RL_EPISODES, seed: int = 0):
    rng = np.random.default_rng(seed)
    ev = expected_pick_values(system, seed=seed)
    Q = np.zeros((T_BLOCKS + 1, N_LOTTERY + 1, 2))
    eps = C.RL_EPS_START
    decay = (C.RL_EPS_END / C.RL_EPS_START) ** (1.0 / episodes)

    for _ in range(episodes):
        opp_p = rng.uniform(0.30, 0.48, N_LOTTERY - 1)   # campo medio
        my_w = 0.0
        opp_w = np.zeros(N_LOTTERY - 1)
        pos = _position(my_w, opp_w)
        traj = []
        for t in range(T_BLOCKS):
            a = (rng.integers(0, 2) if rng.random() < eps
                 else int(np.argmax(Q[t, pos])))
            p = P_TANK if a == 1 else P_COMPETE
            wins = rng.binomial(G_PER_BLOCK, p)
            my_w += wins
            opp_w += rng.binomial(G_PER_BLOCK, opp_p)
            r = C.WIN_VALUE * wins
            npos = _position(my_w, opp_w)
            traj.append((t, pos, a, r, npos))
            pos = npos
        # recompensa terminal por el pick obtenido
        term = C.PICK_VALUE_SCALE * ev[pos - 1]
        for i, (t, s, a, r, ns) in enumerate(reversed(traj)):
            if i == 0:
                target = r + term
            else:
                target = r + C.RL_GAMMA * np.max(Q[t + 1, ns])
            Q[t, s, a] += C.RL_ALPHA * (target - Q[t, s, a])
        eps *= decay
    return Q, ev


def evaluate(Q, system: str, episodes: int = 3000, seed: int = 123,
             tie_eps: float = 0.25):
    """Política greedy con sesgo de statu quo: si el draft es ~indiferente
    (Q de tankear no supera a competir por `tie_eps`), el equipo COMPITE
    (juega por taquilla/afición). Mide propensión a tankear y resultados."""
    rng = np.random.default_rng(seed)
    ev = expected_pick_values(system, seed=seed)
    tank_blocks, total_blocks, wins_list, pos_list = 0, 0, [], []
    for _ in range(episodes):
        opp_p = rng.uniform(0.30, 0.48, N_LOTTERY - 1)
        my_w = 0.0
        opp_w = np.zeros(N_LOTTERY - 1)
        pos = _position(my_w, opp_w)
        for t in range(T_BLOCKS):
            a = 1 if Q[t, pos, 1] > Q[t, pos, 0] + tie_eps else 0
            tank_blocks += a
            total_blocks += 1
            p = P_TANK if a == 1 else P_COMPETE
            my_w += rng.binomial(G_PER_BLOCK, p)
            opp_w += rng.binomial(G_PER_BLOCK, opp_p)
            pos = _position(my_w, opp_w)
        wins_list.append(my_w)
        pos_list.append(pos)
    full_compete_w = P_COMPETE * G_PER_BLOCK * T_BLOCKS
    return dict(
        system=system,
        tank_rate=tank_blocks / total_blocks,
        avg_wins=float(np.mean(wins_list)),
        wins_lost_to_tank=float(full_compete_w - np.mean(wins_list)),
        worst_team_pick_value=float(ev[0]),         # proxy de paridad
    )


if __name__ == "__main__":
    from src.part1_rl.mechanisms import SYSTEMS
    for s in SYSTEMS:
        Q, _ = train(s, seed=1)
        print(evaluate(Q, s))
