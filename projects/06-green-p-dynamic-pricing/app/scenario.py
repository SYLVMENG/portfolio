"""Scenario engine: take a real base day and overwrite features for the toggles.

Lag features (occ_rate_lag_1d / lag_7d / same_slot_4wk_mean) are always kept from the real base day.
Weather magnitudes come from real Toronto rows in the data (see `weather_profiles`), not invented numbers.
"""
import numpy as np
import pandas as pd

TARGET = "occupancy_rate"
LEAGUE_CODES = {"none": 0, "MLB": 1, "MLB_playoff": 2, "NHL": 3, "NHL_playoff": 4}
LOT_TYPE_CODES = {"commuter": 0, "mixed": 1, "retail_leisure": 2}

# Same feature list and engineered columns as Role3A_Model_Selection_Notebook.ipynb
FEATS = ["capacity", "lat", "lng", "dist_core_km", "rate_half_hour", "hour_float", "slot_index", "day_of_week",
         "is_weekend", "month", "week_of_year", "is_holiday", "is_day_before_holiday", "temp_c", "precip_mm",
         "snow_cm", "snow_day_cm", "is_rain", "is_snow", "event_nearby", "hours_to_event", "event_venue_dist_km",
         "league_code", "lot_type_code", "garage", "occ_rate_lag_1d", "occ_rate_lag_7d",
         "occ_rate_same_slot_4wk_mean", "lag_gap_1d_7d", "lag7_minus_4wk"]

EVENT_RADIUS_KM = 1.5
EVENT_WINDOW_H = 4.0
WEATHER_OPTIONS = ["Clear", "Rain", "Heavy rain", "Snow"]
EVENT_OPTIONS = {  # label -> (league code string, venue distance column in lots.csv)
    "None": (None, None),
    "Blue Jays home game (Rogers Centre)": ("MLB", "dist_rogers_km"),
    "Blue Jays playoff game": ("MLB_playoff", "dist_rogers_km"),
    "Maple Leafs home game (Scotiabank Arena)": ("NHL", "dist_scotiabank_km"),
    "Maple Leafs playoff game": ("NHL_playoff", "dist_scotiabank_km"),
}
DAY_NAMES = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def add_engineered(df: pd.DataFrame) -> pd.DataFrame:
    """Add the 3A engineered columns (in place-safe copy)."""
    df = df.copy()
    df["league_code"] = df["event_league"].astype(str).map(LEAGUE_CODES).fillna(0).astype(int)
    df["lot_type_code"] = df["lot_type"].map(LOT_TYPE_CODES).astype(int)
    df["garage"] = (df["carpark_type"] == "garage").astype(int)
    df["lag_gap_1d_7d"] = df["occ_rate_lag_1d"] - df["occ_rate_lag_7d"]
    df["lag7_minus_4wk"] = df["occ_rate_lag_7d"] - df["occ_rate_same_slot_4wk_mean"]
    df["hour_float"] = df["hour"] + (df["slot_index"] % 2) * 0.5
    return df


def weather_profiles(df: pd.DataFrame) -> dict:
    """Typical real values for each weather toggle, measured from the data itself."""
    rain = df[df["is_rain"] == 1]
    snow = df[df["is_snow"] == 1]
    return {
        "Clear": dict(precip_mm=0.0, is_rain=0, snow_cm=0.0, snow_day_cm=0.0, is_snow=0),
        "Rain": dict(precip_mm=float(rain["precip_mm"].median()), is_rain=1, snow_cm=0.0, snow_day_cm=0.0, is_snow=0),
        "Heavy rain": dict(precip_mm=float(rain["precip_mm"].quantile(0.9)), is_rain=1, snow_cm=0.0,
                           snow_day_cm=0.0, is_snow=0),
        "Snow": dict(precip_mm=float(snow["precip_mm"].median()), is_rain=0, snow_cm=float(snow["snow_cm"].median()),
                     snow_day_cm=float(snow["snow_day_cm"].median()), is_snow=1,
                     temp_c=float(snow["temp_c"].median())),
    }


def base_day(df: pd.DataFrame, date, lot_ids=None) -> pd.DataFrame:
    """Real feature rows for every lot (or the given lots) and slot on `date`."""
    d = df[df["date"] == pd.Timestamp(date)]
    if lot_ids is not None:
        d = d[d["lot_id"].isin(lot_ids)]
    return d.sort_values(["lot_id", "slot_ts"]).copy()


def apply_scenario(rows: pd.DataFrame, lots: pd.DataFrame, profiles: dict, weather=None, event="None",
                   event_start_h=19.0, holiday=None, day_of_week=None) -> pd.DataFrame:
    """Overwrite scenario features. `None` for weather/holiday/day_of_week means "keep the real value".

    event_start_h is a float hour, e.g. 19.1167 for 7:07 pm.
    """
    x = rows.copy()
    if weather is not None:
        for col, val in profiles[weather].items():
            x[col] = val
    if holiday is not None:
        x["is_holiday"] = int(holiday)
    if day_of_week is not None:
        x["day_of_week"] = int(day_of_week)
        x["is_weekend"] = int(day_of_week >= 5)

    if event is not None:
        # Clear any real event first, then place the chosen one.
        x["event_nearby"] = 0
        x["event_league"] = "none"
        x["hours_to_event"] = np.nan
        x["event_venue_dist_km"] = np.nan
        league, dist_col = EVENT_OPTIONS[event]
        if league is not None:
            dist = x["lot_id"].map(lots.set_index("lot_id")[dist_col])
            slot_h = x["hour"] + (x["slot_index"] % 2) * 0.5
            h_to = event_start_h - slot_h
            hit = (dist <= EVENT_RADIUS_KM) & (h_to.abs() <= EVENT_WINDOW_H)
            x.loc[hit, "event_nearby"] = 1
            x.loc[hit, "event_league"] = league
            x.loc[hit, "hours_to_event"] = h_to[hit].round(2)
            x.loc[hit, "event_venue_dist_km"] = dist[hit]
    return add_engineered(x)


def normal_day(rows: pd.DataFrame, lots: pd.DataFrame, profiles: dict) -> pd.DataFrame:
    """Same date and lots with no rain, no event and no holiday."""
    return apply_scenario(rows, lots, profiles, weather="Clear", event="None", holiday=False)


def walk_minutes(lat1, lng1, lat2, lng2):
    """Haversine km x 1.3 street factor / 4.8 km/h, in minutes."""
    r = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi = p2 - p1
    dl = np.radians(np.asarray(lng2) - lng1)
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    km = 2 * r * np.arcsin(np.sqrt(a))
    return km, km * 1.3 / 4.8 * 60
