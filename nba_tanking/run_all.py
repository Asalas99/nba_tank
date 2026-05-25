"""
Orquestador. Corre todo el proyecto de punta a punta.

    python run_all.py

Usa datos reales si antes corriste `python src/data/ingest_real.py`
(en tu máquina, con internet); si no, genera datos sintéticos realistas.
Ambos caminos ejecutan EXACTAMENTE el mismo pipeline.
"""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent))
from src.data.loader import load
from src.part2_graph.run_part2 import main as run_part2
from src.part1_rl.run_part1 import main as run_part1


if __name__ == "__main__":
    d = load()
    print("=" * 64)
    print(f" FUENTE DE DATOS: {d['source'].upper()}")
    if d["source"] == "synthetic":
        print(" (para datos reales: python src/data/ingest_real.py y reintenta)")
    print("=" * 64)

    print("\n##### PARTE 2 — Detección de tanking con grafos/GNN #####")
    run_part2()

    print("\n##### PARTE 1 — Diseño de mecanismo de draft con RL #####")
    run_part1()

    print("\nTODO LISTO. Revisa outputs/figures y outputs/tables.")
