"""
Generador de datos sintéticos REALISTA con tanking inyectado (ground truth).

Por qué existe: el deadline y las restricciones de red no garantizan acceso a
stats.nba.com. Este generador produce exactamente el MISMO esquema que el script
de ingesta real (`ingest_real.py`), por lo que TODO el código aguas abajo
(grafos, GNN, RL) funciona idéntico con datos reales o sintéticos.

Modelo:
- Cada jugador tiene una habilidad latente. La fuerza "disponible" de un equipo
  es la media de sus mejores jugadores (lo que PODRÍA poner en cancha).
- Algunos equipos fuera de playoffs TANKEAN: tras el corte de temporada reducen
  los minutos de su núcleo y se los dan a la banca -> su talento DESPLEGADO cae
  aunque el talento DISPONIBLE no cambia. Los equipos malos honestos siguen
  poniendo su mejor quinteto y pierden igual por falta de talento.
- Generamos quintetos (5-man lineups) por equipo/temporada/ventana, imitando el
  endpoint `leaguedashlineups` de nba_api: minutos y plus/minus por unidad.
"""
import numpy as np
import pandas as pd
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2]))
import config as C


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def generate(seed: int = C.SEED) -> dict:
    rng = np.random.default_rng(seed)
    players, lineups, standings = [], [], []
    pid = 0

    for season in C.SEASONS:
        # --- 1. fuerza de cada franquicia y rosters ---
        team_mu = rng.normal(0, 0.9, C.N_TEAMS)
        team_rows = []
        for t in range(C.N_TEAMS):
            # habilidad latente de cada jugador del roster
            skills = rng.normal(team_mu[t], 0.42, C.ROSTER_SIZE)
            skills = np.sort(skills)[::-1]                 # estrella -> banca
            ages = rng.integers(19, 36, C.ROSTER_SIZE)
            sal = np.clip(skills - skills.min() + rng.normal(0, .2, C.ROSTER_SIZE), 0, None)
            roster = []
            for k in range(C.ROSTER_SIZE):
                roster.append(dict(player_id=pid, season=season, team=t,
                                   skill=float(skills[k]), age=int(ages[k]),
                                   salary_tier=float(sal[k])))
                pid += 1
            available = float(np.mean(skills[:5]))         # mejor quinteto posible
            team_rows.append(dict(team=t, skills=skills, roster=roster,
                                  available=available))
            players.extend(roster)

        # --- 2. ranking y elegibilidad de tanking ---
        avail = np.array([r["available"] for r in team_rows])
        order = np.argsort(-avail)                          # mejores primero
        rank = np.empty(C.N_TEAMS, dtype=int)
        rank[order] = np.arange(C.N_TEAMS)
        # equipos del ranking 16..29 (no-playoffs) son elegibles a tankear
        eligible = np.where(rank >= 16)[0]
        n_tank = int(round(len(eligible) * C.TANK_FRACTION))
        tankers = set(rng.choice(eligible, size=n_tank, replace=False).tolist())
        # intensidad de tanking variable (tanking parcial = caso difícil)
        intensity = {t: float(rng.uniform(0.45, 1.0)) for t in tankers}
        # confusor: equipos HONESTOS con un titular lesionado / load management
        injured = set(rng.choice(C.N_TEAMS,
                                 size=int(0.20 * C.N_TEAMS),
                                 replace=False).tolist()) - tankers

        # --- 3. temporada: ventana early / late ---
        for t in range(C.N_TEAMS):
            tr = team_rows[t]
            is_tank = t in tankers
            # prob de ganar un partido segun talento relativo
            rel = (tr["available"] - avail.mean()) / (avail.std() + 1e-9)
            p_early = float(np.clip(_sigmoid(0.9 * rel) , .05, .95))
            # tanking: cae el rendimiento late proporcional a la intensidad
            k = intensity.get(t, 0.0) if is_tank else 0.0
            p_late = p_early * (1.0 - 0.65 * k)
            g_early, g_late = C.SPLIT_GAME, C.GAMES_PER_TEAM - C.SPLIT_GAME
            w_early = rng.binomial(g_early, p_early)
            w_late = rng.binomial(g_late, np.clip(p_late, .03, .95))
            wins = int(w_early + w_late)
            standings.append(dict(season=season, team=t, wins=wins,
                                  wins_early=int(w_early), wins_late=int(w_late),
                                  available=tr["available"],
                                  tanking=int(is_tank),
                                  lottery=int(rank[t] >= 16)))

            # --- 4. quintetos por ventana ---
            for window, base_min in (("early", 1.0), ("late", 1.0)):
                tanking_now = is_tank and window == "late"
                # reparto de minutos sobre el roster
                w = np.array([5., 5., 4.5, 4., 3.5, 3., 2., 1.5, 1., .8, .6, .4])
                w = w[:C.ROSTER_SIZE].copy()
                if tanking_now:
                    k = intensity[t]                         # 0.45..1.0
                    w[:3] *= (1.0 - 0.75 * k)                # sienta al núcleo
                    w[7:] *= (1.0 + 5.0 * k)                 # mete banca
                elif window == "late" and t in injured:
                    # confusor honesto: 1 titular con minutos reducidos
                    w[rng.integers(0, 3)] *= 0.45
                w = w / w.sum()
                rotation = np.argsort(-w)[:9]               # 9 hombres de rotación
                skills = tr["skills"]
                # genera ~45 quintetos; CLAVE: los minutos del quinteto dependen
                # del peso de rotación de sus miembros -> los minutos codifican
                # el despliegue (a quién sí pone el coach).
                for _ in range(45):
                    five = rng.choice(rotation, size=5, replace=False,
                                      p=(w[rotation] / w[rotation].sum()))
                    deploy = float(w[five].mean())           # qué tan titular
                    mins = float(np.clip(rng.gamma(3.0, 8.0) * deploy * C.ROSTER_SIZE,
                                         1, None))
                    lin_skill = float(skills[five].mean())
                    pm = (lin_skill - avail.mean()) * 10.0 * (mins / 48.0)
                    pm += rng.normal(0, 1.2)
                    lineups.append(dict(
                        season=season, team=t, window=window,
                        player_ids="-".join(str(tr["roster"][i]["player_id"])
                                            for i in sorted(five)),
                        min=round(mins, 1), plus_minus=round(pm, 1)))

    return dict(
        players=pd.DataFrame(players),
        lineups=pd.DataFrame(lineups),
        standings=pd.DataFrame(standings),
    )


def save(out_dir: Path = C.DATA_PROC, seed: int = C.SEED):
    d = generate(seed)
    for name, df in d.items():
        df.to_csv(out_dir / f"{name}.csv", index=False)
    return d


if __name__ == "__main__":
    d = save()
    for k, v in d.items():
        print(f"{k:10s} {v.shape}")
    st = d["standings"]
    print("\nResumen tanking por temporada (equipos que tankean / lottery):")
    g = st.groupby("season").agg(tank=("tanking", "sum"),
                                 lottery=("lottery", "sum"))
    print(g.to_string())
