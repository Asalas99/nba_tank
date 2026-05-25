"""
Parte 1 — Mecanismos de asignación del pick de draft.

Para cada sistema calculamos, vía simulación Monte Carlo de la lotería, el
VALOR ESPERADO de pick que recibe el equipo que termina en la posición de
peor-récord `pos` (1 = peor récord ... 14). Ese vector ev[pos] es la
recompensa terminal que ve el agente de RL: si el sistema premia mucho perder
(ev cae fuerte con mejor récord), el agente aprenderá a tankear.

Sistemas:
  - pre2019   : lotería empinada (25/19.9/15.6...), incentivo fuerte a tankear.
  - flat2019  : reforma 2019 vigente (3 peores 14% c/u, baja gradual).
  - reform321 : propuesta "3-2-1" 2026-27 con RELEGACIÓN: los 3 peores reciben
                MENOS balines que los 7 siguientes (penaliza tocar fondo).
  - wheel     : "Draft Wheel" determinista: el pick NO depende del récord
                -> incentivo a tankear = 0 (referencia).
Curva de valor de pick: decae con el número de pick (v(1)=1, convexa).
"""
import numpy as np

N_LOTTERY = 14


def pick_value(pick: int) -> float:
    return float(np.exp(-0.20 * (pick - 1)))           # v(1)=1, v(14)~0.07


# distribución de balines (probabilidad de #1) por posición de peor récord
_ODDS = {
    "pre2019":  np.array([250,199,156,119,88,63,43,28,17,11,8,7,6,5]) / 1000,
    "flat2019": np.array([140,140,140,125,105,90,75,60,45,30,20,15,10,5]) / 1000,
    # 3-2-1: relegación -> los 3 peores (pos 1-3) reciben MENOS que pos 4-10
    "reform321": np.array([54,54,54,81,81,81,81,81,81,81,40,30,20,10]) / 1000.,
}


def _simulate_ev(odds: np.ndarray, n: int = 40000, seed: int = 0) -> np.ndarray:
    """Sortea las primeras 4 selecciones por balines; resto en orden inverso.
    Devuelve ev[pos] = valor esperado de pick para cada posición (0-indexed)."""
    rng = np.random.default_rng(seed)
    odds = odds / odds.sum()
    m = len(odds)
    acc = np.zeros(m)
    for _ in range(n):
        remaining = list(range(m))
        p = odds.copy()
        winners = []
        for _pick in range(4):
            pr = p[remaining] / p[remaining].sum()
            w = rng.choice(remaining, p=pr)
            winners.append(w)
            remaining.remove(w)
        order = winners + sorted(remaining)            # picks 1..14
        for pick_no, pos in enumerate(order, start=1):
            acc[pos] += pick_value(pick_no)
    return acc / n


def expected_pick_values(system: str, seed: int = 0) -> np.ndarray:
    if system == "wheel":
        # determinista: todos reciben el MISMO valor esperado (sin incentivo)
        return np.full(N_LOTTERY, pick_value(7))
    return _simulate_ev(_ODDS[system], seed=seed)


SYSTEMS = ["pre2019", "flat2019", "reform321", "wheel"]


if __name__ == "__main__":
    for s in SYSTEMS:
        ev = expected_pick_values(s)
        print(f"{s:10s} ev[peor]={ev[0]:.3f}  ev[10º peor]={ev[9]:.3f} "
              f" gradiente(peor-10º)={ev[0]-ev[9]:+.3f}")
