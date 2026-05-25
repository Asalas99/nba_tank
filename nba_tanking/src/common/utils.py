"""
Utilidades compartidas.

Núcleo: un estimador APM (Adjusted Plus-Minus) tipo ridge que, a partir de los
quintetos (jugadores en cancha, minutos, plus/minus), estima el VALOR de cada
jugador. Funciona igual con datos reales o sintéticos y NO usa la habilidad
latente -> es la base para medir "talento disponible" vs "talento desplegado".
"""
import numpy as np
import pandas as pd


def _parse_ids(s):
    return [int(x) for x in str(s).split("-") if x != ""]


def ridge_apm(lineups_tw: pd.DataFrame, ridge: float = 4.0) -> dict:
    """APM ridge ponderado por minutos para UN equipo/temporada/ventana.

    Minimiza  sum_l min_l * (pm_l/min_l - sum_i x_li b_i)^2 + ridge*||b||^2
    Devuelve {player_id: valor estimado}.
    """
    rows = lineups_tw.to_dict("records")
    pids = sorted({p for r in rows for p in _parse_ids(r["player_ids"])})
    if not pids:
        return {}
    idx = {p: i for i, p in enumerate(pids)}
    n = len(pids)
    X = np.zeros((len(rows), n))
    y = np.zeros(len(rows))
    w = np.zeros(len(rows))
    for j, r in enumerate(rows):
        for p in _parse_ids(r["player_ids"]):
            X[j, idx[p]] = 1.0
        m = max(float(r["min"]), 1e-6)
        y[j] = float(r["plus_minus"]) / m       # plus/minus por minuto
        w[j] = m
    W = np.diag(w)
    A = X.T @ W @ X + ridge * np.eye(n)
    b = np.linalg.solve(A, X.T @ W @ y)
    return {p: float(b[idx[p]]) for p in pids}


def player_minutes(lineups_tw: pd.DataFrame) -> dict:
    """Minutos aproximados por jugador en la ventana (peso de despliegue)."""
    mins = {}
    for r in lineups_tw.to_dict("records"):
        for p in _parse_ids(r["player_ids"]):
            mins[p] = mins.get(p, 0.0) + float(r["min"])
    return mins


def talent_metrics(lineups: pd.DataFrame, core_k: int = 4) -> pd.DataFrame:
    """Por (season, team) calcula:

    - available : top-5 valor APM estimado en la ventana EARLY = fuerza "real"
                  del equipo cuando SÍ compite (sirve para saber qué equipos
                  son genuinamente malos, sin contaminar por tanking).
    - tank_signal : caída de la cuota de minutos del NÚCLEO (los `core_k`
                  jugadores con más minutos en early) al pasar a late.
                  Tankear = sentar al núcleo => señal positiva y grande.
                  Equipo malo honesto = sigue jugando su núcleo => ~0.
    """
    out = []
    for (season, team), g in lineups.groupby(["season", "team"]):
        e = g[g.window == "early"]
        l = g[g.window == "late"]
        if e.empty or l.empty:
            continue
        me, ml = player_minutes(e), player_minutes(l)
        if not me or not ml:
            continue
        # núcleo = jugadores con más minutos cuando el equipo sí compite
        core = [p for p, _ in sorted(me.items(), key=lambda x: -x[1])[:core_k]]
        tot_e = sum(me.values()) or 1.0
        tot_l = sum(ml.values()) or 1.0
        cs_e = sum(me.get(p, 0.0) for p in core) / tot_e
        cs_l = sum(ml.get(p, 0.0) for p in core) / tot_l

        val = ridge_apm(e)
        available = float(np.mean(sorted(val.values(), reverse=True)[:5])) \
            if val else 0.0

        def dep(mins):
            tot = sum(mins.values()) or 1.0
            return sum(val.get(p, 0.0) * m for p, m in mins.items()) / tot

        out.append(dict(
            season=season, team=team,
            available=available,
            core_share_early=cs_e, core_share_late=cs_l,
            deployed_early=dep(me), deployed_late=dep(ml),
            tank_signal=cs_e - cs_l,
        ))
    return pd.DataFrame(out)
