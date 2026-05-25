"""
Parte 2 — GNN: Simplified Graph Convolution (Wu et al., 2019).

Una GNN estándar: propaga las features de nodo K veces sobre la adyacencia
normalizada  S = D^-1/2 (A+I) D^-1/2,  y luego un clasificador lineal.
Aquí la usamos como extractor de embeddings de grafo (pooling) y un
LogisticRegression como cabeza entrenable.

Construimos el embedding de cada (temporada, equipo) concatenando:
  pool(SGC del grafo LATE)  ++  pool(SGC del grafo EARLY)  ++  (LATE - EARLY)
El término delta captura el cambio estructural típico del tanking:
el núcleo pierde minutos/centralidad al final de la temporada.
"""
import numpy as np
import networkx as nx


def _sgc_propagate(G: nx.Graph, K: int = 2) -> np.ndarray:
    nodes = list(G.nodes())
    if not nodes:
        return np.zeros((0, 5))
    idx = {n: i for i, n in enumerate(nodes)}
    n = len(nodes)
    A = np.eye(n)
    for u, v, d in G.edges(data=True):
        w = float(d.get("weight", 1.0))
        A[idx[u], idx[v]] += w
        A[idx[v], idx[u]] += w
    deg = A.sum(1)
    Dinv = np.diag(1.0 / np.sqrt(np.clip(deg, 1e-9, None)))
    S = Dinv @ A @ Dinv
    X = np.array([G.nodes[m]["feat"] for m in nodes], dtype=float)
    for _ in range(K):
        X = S @ X
    return X


def _pool(X: np.ndarray) -> np.ndarray:
    if X.shape[0] == 0:
        return np.zeros(10)
    return np.concatenate([X.mean(0), X.max(0)])


def graph_embedding(pair: dict, K: int = 2) -> np.ndarray:
    """pair = {'early':G,'late':G} -> vector de embedding del equipo-temporada."""
    el = _pool(_sgc_propagate(pair["late"], K))
    ee = _pool(_sgc_propagate(pair["early"], K))
    return np.concatenate([el, ee, el - ee])


def build_dataset(graphs: dict, standings):
    """Devuelve X, y, keys alineados con etiquetas de tanking."""
    lab = {(r.season, r.team): int(r.tanking)
           for r in standings.itertuples()}
    keys, X, y = [], [], []
    for k, pair in graphs.items():
        if k not in lab:
            continue
        keys.append(k)
        X.append(graph_embedding(pair))
        y.append(lab[k])
    return np.array(X), np.array(y), keys
