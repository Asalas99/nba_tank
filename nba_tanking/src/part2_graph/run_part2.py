"""
Parte 2 — Pipeline completo.

1. Construye grafos de quintetos y embeddings GNN (SGC).
2. Clasifica tanking con validación cruzada agrupada por TEMPORADA
   (sin fuga de datos: temporadas de test nunca vistas en entrenamiento).
3. Compara GNN vs baseline interpretable y hace una ablación.
4. Estima qué equipos son GENUINAMENTE malos (APM, fuerza al competir)
   y separa "equipo malo honesto" de "equipo que tankea".
5. Guarda figuras y tabla final en outputs/.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold
from sklearn.metrics import (roc_auc_score, precision_score, recall_score,
                             f1_score, accuracy_score, confusion_matrix,
                             roc_curve)

sys.path.append(str(Path(__file__).resolve().parents[2]))
import config as C
from src.data.loader import load
from src.common.utils import talent_metrics
from src.part2_graph.build_graph import all_graphs
from src.part2_graph.gnn import build_dataset
from src.data.known_tanking import TEAM_ABBR, TEAM_NAME


def _cv_eval(X, y, groups, name):
    gkf = GroupKFold(n_splits=5)
    yp = np.zeros(len(y))
    ys = np.zeros(len(y))
    for tr, te in gkf.split(X, y, groups):
        clf = make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=2000, class_weight="balanced"))
        clf.fit(X[tr], y[tr])
        yp[te] = clf.predict(X[te])
        ys[te] = clf.predict_proba(X[te])[:, 1]
    m = dict(model=name,
             accuracy=accuracy_score(y, yp),
             precision=precision_score(y, yp, zero_division=0),
             recall=recall_score(y, yp, zero_division=0),
             f1=f1_score(y, yp, zero_division=0),
             roc_auc=roc_auc_score(y, ys))
    return m, ys, yp


def main():
    d = load()
    print(f"Fuente de datos: {d['source']}")
    st = d["standings"]
    tm = talent_metrics(d["lineups"])
    base = st.merge(tm, on=["season", "team"], suffixes=("_oracle", ""))

    graphs = all_graphs(d["lineups"])
    Xg, y, keys = build_dataset(graphs, st)
    groups = np.array([k[0] for k in keys])               # agrupa por temporada

    # alinear baseline interpretable con las mismas keys
    bmap = {(r.season, r.team): r for r in base.itertuples()}
    Xb = np.array([[bmap[k].tank_signal, bmap[k].core_share_early,
                    bmap[k].core_share_late, bmap[k].available]
                   for k in keys])

    results = []
    m_gnn, s_gnn, p_gnn = _cv_eval(Xg, y, groups, "GNN (SGC) sobre grafo de quintetos")
    m_bas, s_bas, _ = _cv_eval(Xb, y, groups, "Baseline interpretable (minutos núcleo)")
    # ablación: GNN sin el término delta (solo grafo late+early)
    m_abl, _, _ = _cv_eval(Xg[:, :20], y, groups, "GNN sin delta early->late (ablación)")
    results = [m_gnn, m_bas, m_abl]
    res_df = pd.DataFrame(results)[["model", "accuracy", "precision",
                                    "recall", "f1", "roc_auc"]].round(3)
    res_df.to_csv(C.OUT_TAB / "part2_model_comparison.csv", index=False)
    print("\n=== Detección de tanking (CV agrupada por temporada) ===")
    print(res_df.to_string(index=False))

    cm = confusion_matrix(y, p_gnn)
    print(f"\nMatriz de confusión GNN [fila=real, col=pred]:\n{cm}")

    # ---- Figura 1: ROC ----
    plt.figure(figsize=(5.5, 5))
    for s, nm in ((s_gnn, m_gnn["model"]), (s_bas, m_bas["model"])):
        fpr, tpr, _ = roc_curve(y, s)
        plt.plot(fpr, tpr, label=f"{nm.split('(')[0].strip()} "
                                 f"(AUC={roc_auc_score(y, s):.3f})")
    plt.plot([0, 1], [0, 1], "k--", alpha=.4)
    plt.xlabel("Falsos positivos"); plt.ylabel("Verdaderos positivos")
    plt.title("Detección de tanking — GNN vs baseline")
    plt.legend(loc="lower right", fontsize=8); plt.tight_layout()
    plt.savefig(C.OUT_FIG / "part2_roc.png", dpi=130); plt.close()

    # ---- Tabla final: ¿quién es malo de verdad vs quién tankea? ----
    pred = {k: int(p) for k, p in zip(keys, p_gnn)}
    sc = {k: float(s) for k, s in zip(keys, s_gnn)}
    rows = []
    for k in keys:
        season, team = k
        r = bmap[k]
        rows.append(dict(season=season, team=team, wins=r.wins,
                         true_strength=round(r.available, 3),
                         tank_signal=round(r.tank_signal, 3),
                         tank_prob=round(sc[k], 3),
                         tank_pred=pred[k], tank_real=int(r.tanking),
                         lottery=int(r.lottery)))
    fin = pd.DataFrame(rows)
    # >>> nombres de equipos <<<
    fin["team_abbr"] = fin["team"].map(TEAM_ABBR)
    fin["team_name"] = fin["team_abbr"].map(TEAM_NAME)
    # ranking de fuerza real por temporada (1 = mejor)
    fin["strength_rank"] = (fin.groupby("season")["true_strength"]
                            .rank(ascending=False).astype(int))

    def categoria(x):
        if x.lottery == 0:
            return "Competitivo (playoffs)"
        return "TANKEA (no usar su récord)" if x.tank_pred == 1 \
            else "Genuinamente malo (récord confiable)"
    fin["categoria"] = fin.apply(categoria, axis=1)
    # reordena columnas para que abbr/name salgan al inicio
    cols = ["season", "team", "team_abbr", "team_name", "wins",
            "true_strength", "strength_rank", "tank_signal", "tank_prob",
            "tank_pred", "tank_real", "lottery", "categoria"]
    fin = fin[cols].sort_values(["season", "strength_rank"])
    fin.to_csv(C.OUT_TAB / "part2_classification.csv", index=False)

    # ---- Figura 2: vista de dos ejes (la respuesta visual) ----
    plt.figure(figsize=(7, 5))
    col = {0: "#2c7fb8", 1: "#d95f0e"}
    for lab, name in ((0, "No tankea (real)"), (1, "Tankea (real)")):
        sub = fin[fin.tank_real == lab]
        plt.scatter(sub.true_strength, sub.tank_signal, s=22,
                    c=col[lab], label=name, alpha=.65,
                    edgecolors="k", linewidths=.3)
    plt.axhline(0.10, ls="--", c="gray", alpha=.6)
    plt.xlabel("Fuerza real estimada (APM, jugando a competir)")
    plt.ylabel("Señal de tanking (caída de minutos del núcleo)")
    plt.title("Equipo genuinamente malo vs equipo que tankea")
    plt.legend(fontsize=8); plt.tight_layout()
    plt.savefig(C.OUT_FIG / "part2_two_axis.png", dpi=130); plt.close()

    print("\nFiguras -> outputs/figures/  | Tablas -> outputs/tables/")
    print("Equipos lottery clasificados como TANKING:",
          int(((fin.lottery == 1) & (fin.tank_pred == 1)).sum()),
          "de", int((fin.lottery == 1).sum()), "equipos lottery")
    return fin, res_df


if __name__ == "__main__":
    main()