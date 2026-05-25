"""
Ingesta de DATOS REALES de la NBA con nba_api.

  >>> EJECUTA ESTO EN TU MÁQUINA (necesita internet, no en el sandbox) <<<
      python src/data/ingest_real.py

Descarga, por cada temporada de config.SEASONS:
  - quintetos (5-man lineups) en dos ventanas: antes / después del 1-mar
    (post trade-deadline, cuando arranca el tanking)  -> endpoint leaguedashlineups
  - standings finales (victorias)                      -> leaguestandingsv3
  - rosters con edad                                   -> commonteamroster

Guarda en data/processed/{players,lineups,standings}.csv con EXACTAMENTE el
mismo esquema que el generador sintético, de modo que el resto del pipeline
(Parte 2 grafos, Parte 1 RL) no cambia ni una línea.

Es educado con la API (sleep entre llamadas, reintentos). Tarda ~10-20 min.
"""
import time
import sys
from pathlib import Path
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[2]))
import config as C

SPLIT_MONTHDAY = (3, 1)   # 1 de marzo: frontera early/late


def _retry(fn, tries=4, pause=2.0):
    for i in range(tries):
        try:
            return fn()
        except Exception as e:                       # noqa: BLE001
            if i == tries - 1:
                raise
            print(f"   reintento {i + 1} ({e.__class__.__name__})...")
            time.sleep(pause * (i + 1))


def fetch(skip_seasons=None):
    from nba_api.stats.endpoints import (
        leaguedashlineups, leaguestandingsv3, commonteamroster)
    from nba_api.stats.static import teams as nba_teams

    skip_seasons = set(skip_seasons or [])
    team_list = sorted(nba_teams.get_teams(), key=lambda x: x["abbreviation"])
    abbr2idx = {t["abbreviation"]: i for i, t in enumerate(team_list)}
    id2idx = {t["id"]: i for i, t in enumerate(team_list)}

    players, lineups, standings = [], [], []

    for season in C.SEASONS:
        if season in skip_seasons:
            print(f"=== Temporada {season}: ya descargada, omito ===")
            continue
        end_year = int(season[:4]) + 1
        split = f"{SPLIT_MONTHDAY[0]:02d}/{SPLIT_MONTHDAY[1]:02d}/{end_year}"
        print(f"\n=== Temporada {season} ===")

        # ---- standings finales ----
        st = _retry(lambda: leaguestandingsv3.LeagueStandingsV3(
            season=season, season_type="Regular Season",
            timeout=60).get_data_frames()[0])
        st.columns = [c.upper() for c in st.columns]
        for _, r in st.iterrows():
            tid = int(r["TEAMID"])
            if tid not in id2idx:
                continue
            standings.append(dict(season=season, team=id2idx[tid],
                                  wins=int(r["WINS"])))
        time.sleep(1.0)

        # ---- rosters (jugadores + edad) ----
        for t in team_list:
            cr = _retry(lambda t=t: commonteamroster.CommonTeamRoster(
                team_id=t["id"], season=season,
                timeout=60).get_data_frames()[0])
            cr.columns = [c.upper() for c in cr.columns]
            for _, r in cr.iterrows():
                try:
                    age = int(float(r.get("AGE", 25) or 25))
                except (ValueError, TypeError):
                    age = 25
                players.append(dict(player_id=int(r["PLAYER_ID"]),
                                    season=season, team=id2idx[t["id"]],
                                    skill=float("nan"), age=age,
                                    salary_tier=0.0))
            time.sleep(0.6)

        # ---- quintetos por ventana ----
        for window, dfrom, dto in (("early", "", split),
                                   ("late", split, "")):
            ld = _retry(lambda dfrom=dfrom, dto=dto:
                        leaguedashlineups.LeagueDashLineups(
                            season=season,
                            season_type_all_star="Regular Season",
                            group_quantity=5,
                            measure_type_detailed_defense="Base",
                            per_mode_detailed="Totals",
                            date_from_nullable=dfrom,
                            date_to_nullable=dto,
                            timeout=90).get_data_frames()[0])
            ld.columns = [c.upper() for c in ld.columns]
            for _, r in ld.iterrows():
                tid = int(r["TEAM_ID"])
                if tid not in id2idx:
                    continue
                # GROUP_ID viene como '-pid-pid-pid-pid-pid-'
                pids = [p for p in str(r["GROUP_ID"]).split("-") if p]
                lineups.append(dict(
                    season=season, team=id2idx[tid], window=window,
                    player_ids="-".join(pids),
                    min=float(r["MIN"]), plus_minus=float(r["PLUS_MINUS"])))
            print(f"   {window}: {len(ld)} quintetos")
            time.sleep(1.0)

    return (pd.DataFrame(players).drop_duplicates(["player_id", "season"]),
            pd.DataFrame(lineups), pd.DataFrame(standings))


if __name__ == "__main__":
    # ---- Carga lo que ya esté descargado y detecta qué falta ----
    paths = {n: C.DATA_PROC / f"{n}.csv" for n in ("players", "lineups", "standings")}
    existing = {n: (pd.read_csv(p) if p.exists() else pd.DataFrame())
                for n, p in paths.items()}
    done = set()
    if not existing["standings"].empty and "season" in existing["standings"].columns:
        done = set(existing["standings"]["season"].astype(str).unique())
    missing = [s for s in C.SEASONS if s not in done]

    if not missing:
        print("Todas las temporadas de config.SEASONS ya están en data/processed/.")
        print("Nada que descargar. Si quieres re-bajar todo, borra los CSV primero.")
        sys.exit(0)

    print(f"Ya en disco ({len(done)}): {sorted(done)}")
    print(f"Por descargar ({len(missing)}): {missing}")
    pl_new, li_new, st_new = fetch(skip_seasons=done)

    # ---- Mezcla con lo que había ----
    pl = (pd.concat([existing["players"], pl_new], ignore_index=True)
            .drop_duplicates(["player_id", "season"]))
    li = pd.concat([existing["lineups"], li_new], ignore_index=True)
    st = (pd.concat([existing["standings"], st_new], ignore_index=True)
            .drop_duplicates(["season", "team"]))

    pl.to_csv(paths["players"], index=False)
    li.to_csv(paths["lineups"], index=False)
    st.to_csv(paths["standings"], index=False)
    (C.DATA_PROC / "SOURCE_REAL.flag").write_text("real nba_api data")
    print(f"\nLISTO. players={pl.shape} lineups={li.shape} standings={st.shape}")
    print("Datos reales guardados en data/processed/. Ahora corre run_all.py")