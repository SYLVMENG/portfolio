"""
Toronto Parking Dynamic Pricing
Role 2 (Data): clean the raw sensor feed and build the model-ready table.

Input  (data/): occupancy_raw.csv.gz, lots.csv, calendar.csv, weather_hourly.csv, events.csv
Output (data/): model_ready.parquet  (+ model_ready.csv.gz, and a 1-week CSV sample)
                preprocessing_log.csv

One row = one Green P lot x one half-hour slot (07:00-22:30), 2024-01-01 to 2025-12-31.
Target: occupancy_rate (occupied / capacity). Run:  python preprocess.py
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
SLOTS_PER_DAY = 32
MAX_GAP_SLOTS = 2          # interpolate gaps up to 1 hour; longer gaps stay missing
STUCK_RUN = 12             # >= 12 identical readings in a row (6 hours) = stuck sensor
OVER_CAP_TOLERANCE = 1.05  # counts up to 5% over capacity are clipped, above that set missing
EVENT_RADIUS_KM = 1.5
SPLITS = {"train": ("2024-01-01", "2025-06-30"), "valid": ("2025-07-01", "2025-09-30"),
          "test": ("2025-10-01", "2025-12-31")}

log = {}


def clean_occupancy():
    raw = pd.read_csv(DATA / "occupancy_raw.csv.gz", parse_dates=["reading_ts"])
    log["01_raw_readings"] = len(raw)

    # 1. snap readings to the half-hour slot (sensor clocks drift by a few minutes)
    raw["slot_ts"] = raw["reading_ts"].dt.round("30min")
    # 2. duplicates: keep the latest reading per lot and slot
    raw = raw.sort_values("reading_ts").drop_duplicates(["lot_id", "slot_ts"], keep="last")
    log["02_after_dedup"] = len(raw)

    # 3. impossible counts
    neg = raw["occupied"] < 0
    over = raw["occupied"] > raw["capacity"]
    far_over = raw["occupied"] > raw["capacity"] * OVER_CAP_TOLERANCE
    log["03_negative_set_missing"] = int(neg.sum())
    log["04_over_capacity_clipped"] = int((over & ~far_over).sum())
    log["05_over_capacity_set_missing"] = int(far_over.sum())
    raw["occupied"] = raw["occupied"].astype(float)
    raw.loc[neg | far_over, "occupied"] = np.nan
    raw["occupied"] = raw["occupied"].clip(upper=raw["capacity"])

    # 4. full grid: every lot x every slot, so missing readings become visible
    days = pd.date_range(raw["slot_ts"].min().normalize(), raw["slot_ts"].max().normalize(), freq="D")
    slots = pd.timedelta_range("07:00:00", periods=SLOTS_PER_DAY, freq="30min")
    grid_ts = (days.values[:, None] + slots.values[None, :]).ravel()
    lots = raw[["lot_id", "capacity"]].drop_duplicates("lot_id")
    grid = lots.merge(pd.DataFrame({"slot_ts": grid_ts}), how="cross")
    df = grid.merge(raw[["lot_id", "slot_ts", "occupied"]], on=["lot_id", "slot_ts"], how="left")
    df = df.sort_values(["lot_id", "slot_ts"]).reset_index(drop=True)
    df["date"] = df["slot_ts"].dt.normalize()
    log["06_grid_rows"] = len(df)
    log["07_missing_before_fill"] = int(df["occupied"].isna().sum())

    # 5. stuck sensors: the same count repeated for 4+ hours within a day
    grp = df.groupby(["lot_id", "date"])["occupied"]
    run_id = (df["occupied"] != grp.shift()).cumsum()
    run_len = df.groupby(run_id)["occupied"].transform("size")
    # a full lot (count = capacity) or an empty lot can legitimately stay flat for hours
    stuck = (run_len >= STUCK_RUN) & (df["occupied"] > 0) & (df["occupied"] < df["capacity"])
    first_of_run = ~run_id.duplicated()
    stuck &= ~first_of_run            # keep the first reading of the run, it was real
    log["08_stuck_set_missing"] = int(stuck.sum())
    df.loc[stuck, "occupied"] = np.nan

    # 6. short gaps: linear interpolation within the same lot and day (never across days)
    df["was_imputed"] = df["occupied"].isna()
    df["occupied"] = (df.groupby(["lot_id", "date"])["occupied"]
                        .transform(lambda s: s.interpolate(limit=MAX_GAP_SLOTS, limit_area="inside")))
    df["was_imputed"] &= df["occupied"].notna()
    log["09_imputed_short_gaps"] = int(df["was_imputed"].sum())
    log["10_still_missing_dropped"] = int(df["occupied"].isna().sum())
    df = df.dropna(subset=["occupied"])
    df["occupancy_rate"] = (df["occupied"] / df["capacity"]).round(4)
    return df


def add_features(df):
    lots = pd.read_csv(DATA / "lots.csv")
    cal = pd.read_csv(DATA / "calendar.csv", parse_dates=["date"])
    wx = pd.read_csv(DATA / "weather_hourly.csv", parse_dates=["hour_ts"])
    ev = pd.read_csv(DATA / "events.csv", parse_dates=["start_local"])

    # lot attributes (static)
    df = df.merge(lots[["lot_id", "lot_type", "carpark_type", "lat", "lng", "rate_half_hour",
                        "dist_core_km", "dist_rogers_km", "dist_scotiabank_km"]], on="lot_id")

    # calendar
    ts = df["slot_ts"]
    df["hour"] = ts.dt.hour
    df["slot_index"] = (ts.dt.hour - 7) * 2 + ts.dt.minute // 30
    df["time_of_day"] = ts.dt.strftime("%H:%M")
    df["day_of_week"] = ts.dt.dayofweek               # 0 = Monday
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    df["month"] = ts.dt.month
    df["week_of_year"] = ts.dt.isocalendar().week.astype(int)
    df = df.merge(cal[["date", "is_holiday"]], on="date", how="left")
    hol = set(cal.loc[cal["is_holiday"] == 1, "date"])
    df["is_day_before_holiday"] = (df["date"] + pd.Timedelta(days=1)).isin(hol).astype(int)

    # weather for the hour the slot starts in (in production: the forecast for that hour)
    wx["hour_ts"] = wx["hour_ts"].dt.floor("h")
    df["hour_ts"] = ts.dt.floor("h")
    df = df.merge(wx[["hour_ts", "temp_c", "precip_mm", "snow_cm"]], on="hour_ts", how="left")
    day_snow = wx.groupby(wx["hour_ts"].dt.normalize())["snow_cm"].sum().rename("snow_day_cm")
    df = df.merge(day_snow, left_on="date", right_index=True, how="left")
    df["is_rain"] = ((df["precip_mm"] >= 0.5) & (df["snow_cm"] == 0)).astype(int)
    df["is_snow"] = (df["snow_cm"] >= 0.3).astype(int)

    # events: is a game at a venue within 1.5 km, and how many hours to its start
    df["event_nearby"] = 0
    df["event_league"] = "none"
    df["hours_to_event"] = np.nan
    df["event_venue_dist_km"] = np.nan
    ev["date"] = ev["start_local"].dt.normalize()
    for venue, col in [("Rogers Centre", "dist_rogers_km"), ("Scotiabank Arena", "dist_scotiabank_km")]:
        e = ev[ev["venue"] == venue][["date", "start_local", "league", "playoff"]]
        m = df[["date", "slot_ts", col]].reset_index().merge(e, on="date")
        m = m[m[col] <= EVENT_RADIUS_KM]
        m["h"] = (m["start_local"] - m["slot_ts"]).dt.total_seconds() / 3600
        m = m[m["h"].between(-4, 4)]          # 4 hours before to 4 hours after the start
        df.loc[m["index"], "event_nearby"] = 1
        df.loc[m["index"], "event_league"] = m["league"].values + np.where(m["playoff"] == 1, "_playoff", "")
        df.loc[m["index"], "hours_to_event"] = m["h"].round(2).values
        df.loc[m["index"], "event_venue_dist_km"] = m[col].round(3).values

    # lag features: same slot 1 day and 7 days earlier (known at a day-ahead forecast)
    df = df.sort_values(["lot_id", "slot_ts"]).reset_index(drop=True)
    key = df.set_index(["lot_id", "slot_ts"])["occupancy_rate"]
    for days, name in [(1, "occ_rate_lag_1d"), (7, "occ_rate_lag_7d")]:
        idx = pd.MultiIndex.from_arrays([df["lot_id"], df["slot_ts"] - pd.Timedelta(days=days)])
        df[name] = key.reindex(idx).values
    # mean of the same slot over the previous 4 weeks, same weekday
    lags = []
    for w in range(1, 5):
        idx = pd.MultiIndex.from_arrays([df["lot_id"], df["slot_ts"] - pd.Timedelta(weeks=w)])
        lags.append(key.reindex(idx).values)
    df["occ_rate_same_slot_4wk_mean"] = np.nanmean(np.vstack(lags), axis=0).round(4)

    # time-based split
    df["split"] = "train"
    for s, (a, b) in SPLITS.items():
        df.loc[df["date"].between(a, b), "split"] = s

    cols = ["lot_id", "slot_ts", "date", "time_of_day", "split",
            "occupied", "capacity", "occupancy_rate", "was_imputed",
            "lot_type", "carpark_type", "lat", "lng", "dist_core_km", "rate_half_hour",
            "hour", "slot_index", "day_of_week", "is_weekend", "month", "week_of_year",
            "is_holiday", "is_day_before_holiday",
            "temp_c", "precip_mm", "snow_cm", "snow_day_cm", "is_rain", "is_snow",
            "event_nearby", "event_league", "hours_to_event", "event_venue_dist_km",
            "occ_rate_lag_1d", "occ_rate_lag_7d", "occ_rate_same_slot_4wk_mean"]
    return df[cols]


def check_against_truth(df):
    """Only possible because the data is simulated: how close is the cleaned data to the truth?"""
    t = pd.read_parquet(DATA / "simulation_truth.parquet")
    m = df.merge(t[["lot_id", "slot_ts", "occupied_true"]], on=["lot_id", "slot_ts"])
    err = (m["occupied"] - m["occupied_true"]).abs() / m["capacity"]
    log["11_rows_matching_truth_pct"] = round(100 * (err == 0).mean(), 2)
    log["12_imputed_MAE_pct_points"] = round(100 * err[m["was_imputed"]].mean(), 2)
    log["13_coverage_of_truth_pct"] = round(100 * len(m) / len(t), 2)


def main():
    df = clean_occupancy()
    df = add_features(df)
    check_against_truth(df)
    log["14_model_ready_rows"] = len(df)
    df.to_parquet(DATA / "model_ready.parquet", index=False)
    df.to_csv(DATA / "model_ready.csv.gz", index=False)
    df[df["date"].between("2025-10-06", "2025-10-12")].to_csv(DATA / "model_ready_sample_1week.csv", index=False)
    pd.Series(log).to_csv(DATA / "preprocessing_log.csv", header=["value"])
    for k, v in log.items():
        print(f"{k:34s} {v:,}" if isinstance(v, int) else f"{k:34s} {v}")
    print(df.groupby("split")["date"].agg(["min", "max", "size"]))


if __name__ == "__main__":
    main()
