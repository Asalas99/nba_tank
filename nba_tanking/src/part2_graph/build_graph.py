"""
Parte 2 — Construcción del grafo de quintetos.

Para cada (temporada, equipo, ventana) se construye un grafo:
  - nodos  = jugadores del equipo en esa temporada
  - aristas = minutos compartidos en cancha entre dos jugadores (peso)
  - features de nodo (sin usar la habilidad latente, válido en datos reales):
      [cuota_minutos, n_quintetos, plusminus_medio, valor_APM, grado_pond]

La intuición: cuando un equipo tankea, su núcleo (jugadores de alto valor APM
y antes muy conectados) queda con minutos y grado bajos en la ventana LATE.
La GNN aprende ese patrón estructural.
"""
import sys
from pathlib import Path
import numpy as np
import networkx as nx

sys.path.append(str(Path(__file__).resolve().parents[2]))
from src.common.utils import ridge_apm, player_minutes, _parse_ids


def build_team_graph(g_window, apm_val: dict) -> nx.Graph:
    """Grafo de co-minutos para un equipo/temporada/ventana."""
    rows = g_window.to_dict("records")
    mins = player_minutes(g_window)
    n_lu, pm_sum = {}, {}
    G = nx.Graph()
    for r in rows:
        ps = _parse_ids(r["player_ids"])
        m = float(r["min"])
        for p in ps:
            n_lu[p] = n_lu.get(p, 0) + 1
            pm_sum[p] = pm_sum.get(p, 0.0) + float(r["plus_minus"])
        for i in range(len(ps)):
            for j in range(i + 1, len(ps)):
                a, b = ps[i], ps[j]
                if G.has_edge(a, b):
                    G[a][b]["weight"] += m
                else:
                    G.add_edge(a, b, weight=m)
    tot_m = sum(mins.values()) or 1.0
    for p in list(mins):
        G.add_node(p)
        deg = sum(d["weight"] for _, _, d in G.edges(p, data=True))
        G.nodes[p]["feat"] = np.array([
            mins.get(p, 0.0) / tot_m,                 # cuota de minutos
            n_lu.get(p, 0) / 50.0,                     # diversidad de quintetos
            pm_sum.get(p, 0.0) / max(n_lu.get(p, 1), 1) / 10.0,
            apm_val.get(p, 0.0),                       # valor estimado
            deg / (tot_m + 1e-9),                      # centralidad ponderada
        ], dtype=float)
    return G


def all_graphs(lineups):
    """Devuelve dict[(season,team)] = {'early':G, 'late':G}."""
    out = {}
    for (season, team), g in lineups.groupby(["season", "team"]):
        e = g[g.window == "early"]
        l = g[g.window == "late"]
        if e.empty or l.empty:
            continue
        apm = ridge_apm(e)                              # valor con ventana early
        out[(season, team)] = {
            "early": build_team_graph(e, apm),
            "late": build_team_graph(l, apm),
        }
    return out


if __name__ == "__main__":
    from src.data.loader import load
    d = load()
    G = all_graphs(d["lineups"])
    k = next(iter(G))
    gl = G[k]["late"]
    print("ejemplo", k, "| nodos:", gl.number_of_nodes(),
          "aristas:", gl.number_of_edges())
    print("feat de un nodo:", next(iter(gl.nodes(data=True)))[1]["feat"])
    print("total de grafos:", len(G))
