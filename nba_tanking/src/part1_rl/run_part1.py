"""
Parte 1 — Comparación de mecanismos con RL (robusta: múltiples semillas).

Entrena un agente Q-learning bajo cada mecanismo, en N_SEEDS semillas, y mide
en equilibrio:
  - tank_rate            : % de bloques que el agente decide tankear
  - wins_lost_to_tank    : victorias sacrificadas por tankear (integridad)
  - worst_team_pick_value: valor de pick del peor equipo (proxy de PARIDAD:
                           ¿pueden los malos reconstruir vía draft?)

El mecanismo ideal minimiza el tanking SIN destruir la paridad. Salidas:
tabla comparativa + figuras en outputs/.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.append(str(Path(__file__).resolve().parents[2]))
import config as C
from src.part1_rl.mechanisms import SYSTEMS
from src.part1_rl.q_agent import train, evaluate

N_SEEDS = 6
LABELS = {"pre2019": "Lotería pre-2019\n(empinada)",
          "flat2019": "Reforma 2019\n(vigente)",
          "reform321": "Propuesta 3-2-1\n(relegación, 2026-27)",
          "wheel": "Draft Wheel\n(determinista)"}


def main():
    rows = []
    for s in SYSTEMS:
        for seed in range(N_SEEDS):
            Q, _ = train(s, seed=seed)
            m = evaluate(Q, s, seed=1000 + seed)
            rows.append(m)
    df = pd.DataFrame(rows)
    agg = df.groupby("system").agg(
        tank_rate_m=("tank_rate", "mean"), tank_rate_s=("tank_rate", "std"),
        wins_lost_m=("wins_lost_to_tank", "mean"),
        wins_lost_s=("wins_lost_to_tank", "std"),
        parity=("worst_team_pick_value", "mean")).reindex(SYSTEMS)

    tab = agg.copy()
    tab.columns = ["tank_rate", "tank_rate_sd", "wins_lost",
                   "wins_lost_sd", "parity_worst_pick"]
    tab = tab.round(3)
    tab.to_csv(C.OUT_TAB / "part1_mechanism_comparison.csv")
    print("=== Tanking incentivado por mecanismo (RL, "
          f"{N_SEEDS} semillas) ===")
    print(tab.to_string())

    # ---- Figura 1: tank_rate por mecanismo (con error) ----
    plt.figure(figsize=(7.5, 4.5))
    x = np.arange(len(SYSTEMS))
    plt.bar(x, agg["tank_rate_m"] * 100, yerr=agg["tank_rate_s"] * 100,
            capsize=4, color=["#d7301f", "#fc8d59", "#fee08b", "#91cf60"])
    plt.xticks(x, [LABELS[s] for s in SYSTEMS], fontsize=8)
    plt.ylabel("% de partidos con tanking (equilibrio RL)")
    plt.title("Cuánto tanking INCENTIVA cada mecanismo de draft")
    for i, v in enumerate(agg["tank_rate_m"] * 100):
        plt.text(i, v + 1.5, f"{v:.0f}%", ha="center", fontsize=9)
    plt.tight_layout()
    plt.savefig(C.OUT_FIG / "part1_tank_rate.png", dpi=130); plt.close()

    # ---- Figura 2: trade-off tanking vs paridad (la decisión de diseño) ----
    plt.figure(figsize=(7, 5.2))
    for s in SYSTEMS:
        plt.scatter(agg.loc[s, "tank_rate_m"] * 100,
                    agg.loc[s, "parity"], s=120)
        plt.annotate(s, (agg.loc[s, "tank_rate_m"] * 100 + 0.7,
                         agg.loc[s, "parity"]), fontsize=9)
    plt.xlabel("Tanking incentivado (%)  →  peor")
    plt.ylabel("Valor de pick del peor equipo (paridad)  →  mejor")
    plt.title("Trade-off de diseño: anti-tanking vs poder reconstruir")
    plt.grid(alpha=.3); plt.tight_layout()
    plt.savefig(C.OUT_FIG / "part1_tradeoff.png", dpi=130); plt.close()

    print("\nLectura: pre-2019 maximiza el tanking; la Draft Wheel lo elimina")
    print("pero hunde la paridad (los malos no pueden reconstruir vía draft);")
    print("la propuesta 3-2-1 con relegación es el mejor compromiso.")
    print("Figuras -> outputs/figures/  Tablas -> outputs/tables/")
    return tab


if __name__ == "__main__":
    main()
