"""
Casos de TANKING ampliamente documentados por analistas y prensa especializada.
"""

KNOWN_TANKING = {
    "2014-15": {"PHI", "NYK"},
    "2015-16": {"PHI", "LAL"},
    "2016-17": {"BKN", "PHI"},
    "2017-18": {"PHX"},
    "2018-19": {"NYK", "CLE", "PHX"},
    "2019-20": set(),
    "2020-21": {"HOU", "DET"},
    "2021-22": {"HOU", "OKC", "ORL"},
    "2022-23": {"SAS", "HOU", "DET", "CHA"},
    "2023-24": {"WAS", "DET", "POR"},
    "2024-25": {"UTA", "WAS", "CHA", "BKN", "TOR"},
    "2025-26": {"WAS", "UTA", "CHI", "BKN", "SAC", "MEM"},
}

TEAM_ABBR = {
    0: "ATL",  1: "BKN",  2: "BOS",  3: "CHA",  4: "CHI",
    5: "CLE",  6: "DAL",  7: "DEN",  8: "DET",  9: "GSW",
    10: "HOU", 11: "IND", 12: "LAC", 13: "LAL", 14: "MEM",
    15: "MIA", 16: "MIL", 17: "MIN", 18: "NOP", 19: "NYK",
    20: "OKC", 21: "ORL", 22: "PHI", 23: "PHX", 24: "POR",
    25: "SAC", 26: "SAS", 27: "TOR", 28: "UTA", 29: "WAS",
}

TEAM_NAME = {
    "ATL": "Atlanta Hawks", "BKN": "Brooklyn Nets", "BOS": "Boston Celtics",
    "CHA": "Charlotte Hornets", "CHI": "Chicago Bulls", "CLE": "Cleveland Cavaliers",
    "DAL": "Dallas Mavericks", "DEN": "Denver Nuggets", "DET": "Detroit Pistons",
    "GSW": "Golden State Warriors", "HOU": "Houston Rockets", "IND": "Indiana Pacers",
    "LAC": "LA Clippers", "LAL": "LA Lakers", "MEM": "Memphis Grizzlies",
    "MIA": "Miami Heat", "MIL": "Milwaukee Bucks", "MIN": "Minnesota Timberwolves",
    "NOP": "New Orleans Pelicans", "NYK": "New York Knicks", "OKC": "Oklahoma City Thunder",
    "ORL": "Orlando Magic", "PHI": "Philadelphia 76ers", "PHX": "Phoenix Suns",
    "POR": "Portland Trail Blazers", "SAC": "Sacramento Kings", "SAS": "San Antonio Spurs",
    "TOR": "Toronto Raptors", "UTA": "Utah Jazz", "WAS": "Washington Wizards",
}