"""
Loader unificado. Si existen los CSV en data/processed/ (reales o sintéticos)
los usa; si no, genera sintéticos. El resto del proyecto SOLO llama a load().

Para datos REALES: las columnas `lottery` y `tanking` no existen en la NBA
real (no hay ground truth del tanking). Las agregamos aquí:
  - lottery = 1 para los 14 equipos con peor récord de cada temporada
  - tanking = 1 si el (equipo, temporada) figura en KNOWN_TANKING (casos
    ampliamente documentados por analistas)
"""
import sys
from pathlib import Path
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[2]))
import config as C
from src.data import synthetic
from src.data.known_tanking import KNOWN_TANKING, TEAM_ABBR


def _attach_labels(standings: pd.DataFrame) -> pd.DataFrame:
    """Agrega columnas `lottery` y `tanking` a datos reales."""
    if "lottery" not in standings.columns:
        standings["lottery"] = (
            standings.groupby("season")["wins"]
            .rank(method="first", ascending=True)
            .le(14).astype(int)
        )
    if "tanking" not in standings.columns:
        def _is_tank(r):
            season_tanks = KNOWN_TANKING.get(r["season"], set())
            abbr = TEAM_ABBR.get(int(r["team"]), None)
            return int(abbr in season_tanks)
        standings["tanking"] = standings.apply(_is_tank, axis=1)
    return standings


def load(force_synthetic: bool = False) -> dict:
    need = ["players", "lineups", "standings"]
    have = all((C.DATA_PROC / f"{n}.csv").exists() for n in need)
    if force_synthetic or not have:
        synthetic.save()
        source = "synthetic"
    else:
        source = ("real" if (C.DATA_PROC / "SOURCE_REAL.flag").exists()
                  else "synthetic")
    d = {n: pd.read_csv(C.DATA_PROC / f"{n}.csv") for n in need}
    if source == "real":
        d["standings"] = _attach_labels(d["standings"])
    d["source"] = source
    return d


if __name__ == "__main__":
    d = load()
    print("fuente de datos:", d["source"])
    for n in ("players", "lineups", "standings"):
        print(f"{n:10s} {d[n].shape}  cols={list(d[n].columns)}")
    if d["source"] == "real":
        st = d["standings"]
        print(f"\nEquipos-temporada con tanking documentado: {int(st['tanking'].sum())}")
        print(st[st.tanking == 1].to_string(index=False))