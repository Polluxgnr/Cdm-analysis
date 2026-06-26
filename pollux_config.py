"""PolluxBot CDM — configuration intégrée (pas de YAML)."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parent
PROJECT_NAME = "PolluxBot CDM"

__all__ = [
    "PROJECT_NAME",
    "ROOT",
    "STADIUMS",
    "CITY_TIMEZONES",
    "COUNTRY_CAPITALS",
    "ODDS_SOURCES",
    "UI_THEME",
    "YOUTUBE_HIGHLIGHT_CHANNELS",
    "NEWS_CONFIG",
    "TEAM_ISO",
    "ENGINE_CONFIG",
    "LEAGUE_PLAYER_AVERAGES",
    "Settings",
    "get_settings",
    "team_iso_code",
    "venue_timezone",
]

# ---------------------------------------------------------------------------
# Config embarquée
# ---------------------------------------------------------------------------

STADIUMS: dict[str, dict[str, float | str]] = {
    "Stade de France": {"lat": 48.9245, "lon": 2.3602, "city": "Saint-Denis"},
    "Parc des Princes": {"lat": 48.8414, "lon": 2.2530, "city": "Paris"},
    "Lusail Stadium": {"lat": 25.4207, "lon": 51.4908, "city": "Lusail"},
    "MetLife Stadium": {"lat": 40.8128, "lon": -74.0742, "city": "East Rutherford"},
    "Wembley Stadium": {"lat": 51.5560, "lon": -0.2796, "city": "London"},
    "Lincoln Financial Field": {"lat": 39.9008, "lon": -75.1675, "city": "Philadelphia"},
    "Reliant Stadium": {"lat": 29.6847, "lon": -95.4107, "city": "Houston"},
    "NRG Stadium": {"lat": 29.6847, "lon": -95.4107, "city": "Houston"},
    "SoFi Stadium": {"lat": 33.9535, "lon": -118.3392, "city": "Los Angeles"},
    "Gillette Stadium": {"lat": 42.0909, "lon": -71.2643, "city": "Foxborough"},
    "Levi's Stadium": {"lat": 37.4030, "lon": -121.9694, "city": "Santa Clara"},
    "Hard Rock Stadium": {"lat": 25.9580, "lon": -80.2389, "city": "Miami"},
    "Mercedes-Benz Stadium": {"lat": 33.7553, "lon": -84.4006, "city": "Atlanta"},
    "AT&T Stadium": {"lat": 32.7473, "lon": -97.0945, "city": "Arlington"},
    "Arrowhead Stadium": {"lat": 39.0489, "lon": -94.4839, "city": "Kansas City"},
    "Lumen Field": {"lat": 47.5952, "lon": -122.3316, "city": "Seattle"},
    "BC Place Stadium": {"lat": 49.2768, "lon": -123.1120, "city": "Vancouver"},
    "BMO Field": {"lat": 43.6332, "lon": -79.4186, "city": "Toronto"},
    "Estadio Akron": {"lat": 20.6811, "lon": -103.3496, "city": "Guadalajara"},
    "Estadio Banorte": {"lat": 25.6866, "lon": -100.3161, "city": "Monterrey"},
}

# Fuseaux stades CDM 2026 (heure locale affichée + conversion ingest)
CITY_TIMEZONES: dict[str, str] = {
    "Seattle": "America/Los_Angeles",
    "Los Angeles": "America/Los_Angeles",
    "Santa Clara": "America/Los_Angeles",
    "Vancouver": "America/Vancouver",
    "Foxborough": "America/New_York",
    "East Rutherford": "America/New_York",
    "Philadelphia": "America/New_York",
    "Miami": "America/New_York",
    "Atlanta": "America/New_York",
    "Arlington": "America/Chicago",
    "Houston": "America/Chicago",
    "Kansas City": "America/Chicago",
    "Toronto": "America/Toronto",
    "Guadalajara": "America/Mexico_City",
    "Monterrey": "America/Mexico_City",
    "London": "Europe/London",
    "Paris": "Europe/Paris",
    "Saint-Denis": "Europe/Paris",
}


def venue_timezone(venue: str | None) -> str | None:
    """IANA timezone for a stadium / venue label."""
    clean = str(venue or "").strip()
    if not clean:
        return None
    low = clean.lower()
    for name, meta in STADIUMS.items():
        if name.lower() in low or low in name.lower():
            city = str(meta.get("city", ""))
            return CITY_TIMEZONES.get(city)
    for city, tz_name in CITY_TIMEZONES.items():
        if city.lower() in low:
            return tz_name
    return None

COUNTRY_CAPITALS: dict[str, dict[str, float]] = {
    "France": {"lat": 48.8566, "lon": 2.3522},
    "Argentina": {"lat": -34.6037, "lon": -58.3816},
    "England": {"lat": 51.5074, "lon": -0.1278},
    "default": {"lat": 48.8566, "lon": 2.3522},
}

ODDS_SOURCES: dict[str, Any] = {
    "providers": {
        "oddsapi": {
            "enabled": True,
            "base_url": "https://api.the-odds-api.com",
            "regions": "eu",
            "markets": "h2h",
            "odds_format": "decimal",
            # Clés OddsAPI réelles (pas "betclic" / "winamax" seuls)
            "bookmakers": ["betclic_fr", "winamax_fr"],
        },
        "polymarket": {
            "enabled": True,
            "base_url": "https://gamma-api.polymarket.com",
            "markets_endpoint": "/markets",
            "events_endpoint": "/events",
        },
        "betclic": {
            "enabled": False,
            "base_url": "https://www.betclic.fr",
            "match_odds_json": "/api/v1/match/{match_id}/odds/1x2",
            "goalscorer_json": "/api/v1/match/{match_id}/odds/goalscorers",
            "asian_handicap_json": "/api/v1/match/{match_id}/odds/asian_handicap",
            "headers": {
                "User-Agent": "PolluxBotCDM/1.0",
                "Accept": "application/json",
            },
        },
        "winamax": {
            "enabled": False,
            "base_url": "https://www.winamax.fr",
            "match_odds_json": "/api/matches/{match_id}/markets/1x2",
            "goalscorer_json": "/api/matches/{match_id}/markets/goalscorers",
            "asian_handicap_json": "/api/matches/{match_id}/markets/asian_handicap",
            "headers": {
                "User-Agent": "PolluxBotCDM/1.0",
                "Accept": "application/json",
            },
        },
    },
    "devig_1x2": "multiplicative",
    "devig_goalscorer": "shin",
    "dropping_odds_threshold": 0.05,
}

UI_THEME: dict[str, str] = {
    "bg": "#0b0f19",
    "card": "#141b2d",
    "accent": "#3b82f6",
    "green": "#22c55e",
    "red": "#ef4444",
    "gold": "#f59e0b",
    "pitch": "#1a5c38",
    "text": "#e2e8f0",
    "muted": "#94a3b8",
}

# Chaînes YouTube officielles pour highlights post-match (channel_id YouTube Data API v3)
YOUTUBE_HIGHLIGHT_CHANNELS: list[dict[str, str]] = [
    {"name": "FIFA", "channel_id": "UCpcTrCXblqFhZWFM7uAavg"},
    {"name": "beIN SPORTS", "channel_id": "UCakdSIPsJqiOLqylgoYmwKg"},
    {"name": "TF1", "channel_id": "UC8f7-tQ-3-lBaggueoAD02A"},
    {"name": "France tv sport", "channel_id": "UCMj1J9fbConRcxX2om5q5yA"},
    {"name": "L'Équipe", "channel_id": "UCk8GzjMOrta8yxDcKfylJYw"},
]

NEWS_CONFIG: dict[str, Any] = {
    "google_rss_template": "https://news.google.com/rss/search?q={q}&hl=fr&gl=FR&ceid=FR:fr",
    "default_keywords": ["Coupe du Monde 2026", "World Cup 2026", "CDM 2026"],
    "cooldown_minutes": 45,
}

# ISO 3166-1 alpha-2 — drapeaux (flagcdn + emoji fallback)
TEAM_ISO: dict[str, str] = {
    "Algeria": "DZ", "Argentina": "AR", "Australia": "AU", "Austria": "AT",
    "Belgium": "BE", "Bolivia": "BO", "Bosnia & Herz.": "BA", "Brazil": "BR",
    "Canada": "CA", "Chile": "CL", "China PR": "CN", "Colombia": "CO",
    "Congo DR": "CD", "Costa Rica": "CR", "Croatia": "HR", "Czechia": "CZ",
    "Curaçao": "CW", "Cape Verde": "CV",
    "Denmark": "DK", "Ecuador": "EC", "Egypt": "EG", "England": "GB",
    "France": "FR", "Germany": "DE", "Ghana": "GH", "Greece": "GR",
    "Haiti": "HT", "Honduras": "HN", "Iran": "IR", "IR Iran": "IR", "Iraq": "IQ",
    "Italy": "IT", "Ivory Coast": "CI", "Jamaica": "JM", "Japan": "JP",
    "Jordan": "JO", "Korea Republic": "KR", "Mexico": "MX", "Morocco": "MA",
    "Netherlands": "NL", "New Zealand": "NZ", "Nigeria": "NG", "Norway": "NO",
    "Panama": "PA", "Paraguay": "PY", "Peru": "PE", "Poland": "PL",
    "Portugal": "PT", "Qatar": "QA", "Romania": "RO", "Saudi Arabia": "SA",
    "Scotland": "GB", "Senegal": "SN", "Serbia": "RS", "Slovakia": "SK",
    "Slovenia": "SI", "South Africa": "ZA", "Spain": "ES", "Sweden": "SE",
    "Switzerland": "CH", "Tunisia": "TN", "Türkiye": "TR", "Ukraine": "UA",
    "United States": "US", "Uruguay": "UY", "Uzbekistan": "UZ", "Venezuela": "VE",
    "Wales": "GB", "Zambia": "ZM",
}


def team_iso_code(team: str) -> str:
    return TEAM_ISO.get(str(team).strip(), "")


# Formations tactiques habituelles (sélections nationales CDM 2026 — projection)
TEAM_DEFAULT_FORMATION: dict[str, str] = {
    "France": "4-3-3", "Brazil": "4-2-3-1", "Argentina": "4-3-3", "England": "4-2-3-1",
    "Spain": "4-3-3", "Germany": "4-2-3-1", "Portugal": "4-3-3", "Netherlands": "4-3-3",
    "Belgium": "3-4-2-1", "Italy": "4-3-3", "Croatia": "4-3-3", "Morocco": "4-3-3",
    "United States": "4-3-3", "Mexico": "4-3-3", "Canada": "4-4-2", "Japan": "4-2-3-1",
    "Korea Republic": "4-2-3-1", "Australia": "4-2-3-1", "Senegal": "4-3-3", "Nigeria": "4-3-3",
    "Uruguay": "4-4-2", "Colombia": "4-2-3-1", "Ecuador": "4-3-3", "Switzerland": "4-2-3-1",
    "Austria": "4-2-3-1", "Denmark": "4-3-3", "Poland": "3-5-2", "Serbia": "4-2-3-1",
    "Türkiye": "4-2-3-1", "Ukraine": "4-3-3", "Scotland": "4-2-3-1", "Wales": "3-5-2",
    "Norway": "4-3-3", "Sweden": "4-4-2", "Czechia": "4-2-3-1", "Romania": "4-2-3-1",
    "Slovakia": "4-3-3", "Slovenia": "4-4-2", "Algeria": "4-3-3", "Egypt": "4-2-3-1",
    "Ghana": "4-2-3-1", "Ivory Coast": "4-3-3", "Tunisia": "4-3-3", "South Africa": "4-2-3-1",
    "Iran": "4-1-4-1", "IR Iran": "4-1-4-1", "Saudi Arabia": "4-2-3-1", "Qatar": "4-3-3",
    "Iraq": "4-2-3-1", "Jordan": "4-2-3-1", "Uzbekistan": "4-4-2", "China PR": "4-4-2",
    "Paraguay": "4-4-2", "Chile": "4-3-3", "Peru": "4-2-3-1", "Bolivia": "4-4-2",
    "Venezuela": "4-4-2", "Panama": "5-4-1", "Costa Rica": "5-4-1", "Honduras": "4-4-2",
    "Haiti": "4-4-2", "Jamaica": "4-4-2", "New Zealand": "4-4-2", "Zambia": "4-4-2",
    "Congo DR": "4-2-3-1", "Bosnia & Herz.": "4-3-3",
}


def default_formation_for_team(team: str) -> str:
    return TEAM_DEFAULT_FORMATION.get(str(team).strip(), "4-3-3")


ENGINE_CONFIG: dict[str, Any] = {
    "fbref_request_delay_seconds": 3,
    "open_meteo_base": "https://api.open-meteo.com/v1/forecast",
    "knockout_competitions": ["FIFA World Cup", "UEFA Euro", "UEFA Champions League"],
    "fbref_leagues": ["ENG-Premier League", "ESP-La Liga", "FRA-Ligue 1", "INT-World Cup"],
    "fbref_field_map": {
        "Referee": "referee",
    },
    "data_sources": {
        "international_matches_csv": "data/raw/matchs_entrainement.csv",
        "player_logs_table": "player_match_logs",
        "note": "Full player roster built incrementally via soccerdata FBref read_player_match_stats",
    },
    "league_format": {
        "default": {"qualification_slots": 2, "relegation_slots": 3, "points_per_win": 3, "points_per_draw": 1},
    },
    "modeling": {
        "poisson_alpha": 0.75,
        "max_goals_matrix": 8,
        "random_state": 42,
        "backtest_cutoff": "2018-01-01",
        "team_classifier": "sklearn",
        "xgboost": {"n_estimators": 150, "max_depth": 4, "learning_rate": 0.08},
    },
    "elo": {"initial_rating": 1500, "k_factor": 40, "home_advantage": 100},
}

# League-average imputation for missing player history (not zero)
LEAGUE_PLAYER_AVERAGES: dict[str, float] = {
    "xg_per_90": 0.12,
    "xa_per_90": 0.09,
    "sca_per_90": 1.8,
    "goals_per_90": 0.10,
    "minutes_played_rolling": 65.0,
    "opp_elo": 1500.0,
    "estimated_minutes": 70.0,
}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(ROOT / ".env"),
        env_file_encoding="utf-8",
        env_prefix="POLLUX_",
        extra="ignore",
    )

    data_dir: Path = Field(default=ROOT / "data")
    duckdb_path: Path = Field(default=ROOT / "data" / "polluxbot.duckdb")
    models_dir: Path = Field(default=ROOT / "models")

    openrouter_api_key: str = Field(default="", validation_alias="OPENROUTER_API_KEY")
    openrouter_model: str = Field(default="google/gemini-2.5-flash", validation_alias="OPENROUTER_MODEL")
    oddsapi_key: str = Field(default="", validation_alias="ODDSAPI_KEY")
    youtube_api_key: str = Field(default="", validation_alias="YOUTUBE_API_KEY")
    newsapi_key: str = Field(default="", validation_alias="NEWSAPI_KEY")
    app_password: str = Field(default="cdm", validation_alias="APP_PASSWORD")

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def processed_dir(self) -> Path:
        return self.data_dir / "processed"

    def engine(self) -> dict[str, Any]:
        return ENGINE_CONFIG

    def fbref_delay(self) -> float:
        return float(ENGINE_CONFIG["fbref_request_delay_seconds"])

    def ensure_dirs(self) -> None:
        for d in (self.data_dir, self.raw_dir, self.processed_dir, self.models_dir):
            d.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    return Settings()
