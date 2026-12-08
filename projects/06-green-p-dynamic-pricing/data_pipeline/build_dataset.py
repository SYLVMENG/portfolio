"""
Toronto Parking Dynamic Pricing
Role 2 (Data): build the simulated Toronto parking occupancy dataset.

There is no public parking occupancy feed for Toronto, so we:
  1. LEARN real occupancy patterns from UCI Parking Birmingham (30 car parks,
     every 30 min, 08:00-16:30, Oct-Dec 2016).
  2. GROUP the Birmingham car parks into 3 pattern types with K-Means
     (commuter, mixed, retail/leisure).
  3. PLACE those patterns on 30 real Green P car parks (City of Toronto Open
     Data: real location, capacity and half-hour rate).
  4. ADD real Toronto context for 2024-2025: hourly weather (Open-Meteo ERA5),
     Ontario holidays, and real Blue Jays / Maple Leafs home games.
  5. WRITE a "raw sensor feed" with realistic data problems (missing readings,
     stuck sensors, over-capacity counts, duplicates, timestamp jitter), so the
     preprocessing step (preprocess.py) can be shown end to end.

Every number that is an assumption (not learned from data) is in ASSUMPTIONS
below, so the team can see and change it. Run:  python build_dataset.py
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

SEED = 6120
ROOT = Path(__file__).resolve().parent
RAW = ROOT / "raw"
OUT = ROOT / "data"
OUT.mkdir(exist_ok=True)
rng = np.random.default_rng(SEED)

START, END = "2024-01-01", "2025-12-31"
SLOTS = np.arange(7.0, 23.0, 0.5)          # 32 half-hour slots, 07:00 ... 22:30
UCI_SLOTS = np.arange(8.0, 17.0, 0.5)      # 18 slots learned from UCI, 08:00 ... 16:30
UCI_IDX = np.searchsorted(SLOTS, UCI_SLOTS)
LOTS_PER_TYPE = 10
MIN_CAPACITY = 40

CORE = (43.6487, -79.3817)                 # King & Bay (financial district)
VENUES = {"Rogers Centre": (43.6414, -79.3894), "Scotiabank Arena": (43.6435, -79.3791)}
HUBS = {                                    # shopping / dining / entertainment strips
    "Yorkville": (43.6708, -79.3933), "Kensington-Chinatown": (43.6545, -79.4005),
    "Queen West": (43.6475, -79.4040), "Distillery": (43.6503, -79.3596),
    "Danforth": (43.6787, -79.3497), "Little Italy": (43.6555, -79.4146),
    "Leslieville": (43.6629, -79.3330), "Bloor West Village": (43.6500, -79.4810),
    "The Beaches": (43.6680, -79.2970), "Yonge-Eglinton": (43.7064, -79.3986),
    "Roncesvalles": (43.6490, -79.4500), "St Lawrence Market": (43.6487, -79.3716),
}

# ---------------------------------------------------------------- ASSUMPTIONS
# Not learned from data: illustrative values, documented in the report (2.2).
ASSUMPTIONS = {
    # Early morning (07:00, 07:30) as a share of the 08:00 level, weekday / weekend
    "morning_share": {"commuter": ((0.45, 0.70), (0.85, 0.92)),
                      "mixed": ((0.70, 0.85), (0.85, 0.92)),
                      "retail_leisure": ((0.80, 0.90), (0.85, 0.92))},
    # Evening: level = floor + (L_16:30 - floor) * exp(-decay * h) + bump * exp(-((t - 19)/1)^2)
    "evening": {"commuter": {"wd": (0.08, 0.90, 0.00), "we": (0.10, 0.50, 0.03)},
                "mixed": {"wd": (0.18, 0.50, 0.05), "we": (0.18, 0.50, 0.05)},
                "retail_leisure": {"wd": (0.15, 0.35, 0.10), "we": (0.15, 0.35, 0.08)}},
    # Month multipliers (Oct-Nov = 1.0 because that is what UCI covers; Dec is learned)
    "month": {"commuter": [.95, .97, 1, 1, 1, .97, .88, .87, 1.02, 1, 1, None],
              "mixed": [.95, .96, .98, 1, 1.01, 1.02, 1, 1, 1, 1, 1, None],
              "retail_leisure": [.90, .92, .96, .98, 1.02, 1.04, 1.05, 1.05, 1, 1, 1.02, None]},
    "xmas_week_factor": {"commuter": 0.60, "mixed": 0.85, "retail_leisure": 1.0},  # Dec 24 - Jan 2
    "holiday_extra_factor": {"commuter": 0.90, "mixed": 1.0, "retail_leisure": 1.0},
    "boxing_day_retail_boost": 0.08,
    # Big-bank 4-day return-to-office from Sept 2025: commuter weekdays x 1.06
    "rto_2025": {"start": "2025-09-08", "factor": 1.06},
    "year_2025_factor": 1.02,
    # Weather, additive change in occupancy rate
    "rain": {"commuter": +0.02, "mixed": -0.01, "retail_leisure": -0.04},   # >= 0.5 mm/h
    "snow": {"commuter": -0.03, "mixed": -0.04, "retail_leisure": -0.06},   # >= 0.3 cm/h
    "snowstorm_day": -0.05,                                                 # >= 10 cm in the day
    "cold": -0.02, "heat_retail": -0.02,                                    # < -15 C / > 30 C
    # Events: boost = amp * exp(-dist_km / 0.7), lots within 1.5 km of the venue
    "event_amp": {"MLB": 0.45, "NHL": 0.35}, "playoff_mult": 1.25,
    "event_radius_km": 1.5, "event_decay_km": 0.7,
    # Lot-level scaling (Toronto lots assumed somewhat busier than Birmingham) and evening noise
    "level_factor": (0.95, 1.20), "resid_ar": 0.85, "resid_sd": 0.02,
}
# Data-quality problems injected into the raw feed (rates are shares of readings)
ISSUES = {"missing": 0.015, "outage_lots": 3, "outage_days": (2, 5), "stuck_lots": 2,
          "stuck_slots": (12, 20), "over_capacity": 0.002, "negative": 0.0005,
          "duplicates": 0.003, "jitter_sec": 180}

ONTARIO_HOLIDAYS = {
    "2024-01-01": "New Year's Day", "2024-02-19": "Family Day", "2024-03-29": "Good Friday",
    "2024-05-20": "Victoria Day", "2024-07-01": "Canada Day", "2024-08-05": "Civic Holiday",
    "2024-09-02": "Labour Day", "2024-10-14": "Thanksgiving", "2024-12-25": "Christmas Day",
    "2024-12-26": "Boxing Day",
    "2025-01-01": "New Year's Day", "2025-02-17": "Family Day", "2025-04-18": "Good Friday",
    "2025-05-19": "Victoria Day", "2025-07-01": "Canada Day", "2025-08-04": "Civic Holiday",
    "2025-09-01": "Labour Day", "2025-10-13": "Thanksgiving", "2025-12-25": "Christmas Day",
    "2025-12-26": "Boxing Day",
}


def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(a))


# ------------------------------------------------------------ 1. UCI patterns
def load_uci():
    d = pd.read_csv(RAW / "uci" / "dataset.csv", parse_dates=["LastUpdated"])
    n0 = len(d)
    d = d.rename(columns={"SystemCodeNumber": "lot", "LastUpdated": "ts"})
    d["ts"] = d["ts"].dt.round("30min")
    d["t"] = d["ts"].dt.hour + d["ts"].dt.minute / 60
    d = d[d["t"].between(8, 16.5)]
    d = d.drop_duplicates(["lot", "ts"], keep="last")
    d["rate"] = (d["Occupancy"] / d["Capacity"]).clip(0, 1)
    days = d.groupby("lot")["ts"].apply(lambda s: s.dt.date.nunique())
    d = d[d["lot"].isin(days[days >= 30].index)]           # drops 2 lots with < 10 days
    d["date"] = d["ts"].dt.normalize()
    d["dow"] = d["ts"].dt.dayofweek
    d["slot"] = np.searchsorted(UCI_SLOTS, d["t"])
    print(f"UCI: {n0:,} readings -> {len(d):,} clean, {d['lot'].nunique()} lots, "
          f"{d['date'].nunique()} days")
    return d


def learn_patterns(d):
    d = d.assign(we=d["dow"] >= 5)
    prof = d.groupby(["lot", "we", "slot"])["rate"].mean().unstack(["we", "slot"])
    shape = prof.div(prof.mean(axis=1), axis=0)
    km = KMeans(3, n_init=20, random_state=0).fit(shape.values)
    lab = pd.Series(km.labels_, prof.index)
    # name clusters by weekday / weekend ratio
    ratio = {c: prof[lab == c][False].values.mean() / prof[lab == c][True].values.mean() for c in range(3)}
    order = sorted(ratio, key=ratio.get, reverse=True)
    names = dict(zip(order, ["commuter", "mixed", "retail_leisure"]))
    lot_type = lab.map(names)
    print("UCI pattern types:", lot_type.value_counts().to_dict())

    # per-lot day-of-week profile (7 x 18), shrunk toward the lot's weekday/weekend profile
    dow_prof, resid = {}, {}
    for lot, g in d.groupby("lot"):
        dt = g.assign(we=g["dow"] >= 5).groupby(["we", "slot"])["rate"].mean().unstack().reindex(columns=range(18))
        dt = dt.interpolate(axis=1, limit_direction="both")
        p = np.zeros((7, 18))
        for dow in range(7):
            gd = g[g["dow"] == dow]
            m = gd.groupby("slot")["rate"].mean().reindex(range(18)).interpolate(limit_direction="both").values
            n = gd["date"].nunique()
            base = dt.loc[dow >= 5].values
            p[dow] = np.where(np.isnan(m), base, (n * m + 5 * base) / (n + 5))
        dow_prof[lot] = p
        # residual days (actual - profile) keep the real noise and within-day autocorrelation
        piv = g.pivot_table(index="date", columns="slot", values="rate").reindex(columns=range(18))
        piv = piv.interpolate(axis=1, limit_direction="both")
        r = piv.values - p[piv.index.dayofweek]
        we = piv.index.dayofweek >= 5
        resid[lot] = {"wd": r[~we], "we": r[we]}

    # December uplift (learned): Dec 1-19 vs Oct-Nov, per pattern type, same weekday mix
    d2 = d.assign(type=d["lot"].map(lot_type), dec=d["ts"].dt.month == 12, we=d["dow"] >= 5)
    m = d2.groupby(["type", "we", "dec"])["rate"].mean().unstack("dec")
    dec = (m[True] / m[False]).groupby("type").mean().clip(0.90, 1.12).to_dict()   # capped: Birmingham has a large Christmas market
    print("Learned December factor:", {k: round(v, 3) for k, v in dec.items()})
    return lot_type, prof, dow_prof, resid, dec


# ------------------------------------------------------------ 2. Toronto lots
def toronto_lots(lot_type_uci):
    c = pd.DataFrame(json.load(open(RAW / "toronto" / "green-p-parking-2019.json", encoding="utf-8"))["carparks"])
    c["capacity"] = pd.to_numeric(c["capacity"], errors="coerce")
    c["lat"], c["lng"] = c["lat"].astype(float), c["lng"].astype(float)
    c["rate_half_hour"] = pd.to_numeric(c["rate_half_hour"], errors="coerce")
    c = c[~c["is_ttc"] & ~c["is_under_construction"] & (c["capacity"] >= MIN_CAPACITY)
          & (c["rate_half_hour"] > 0)
          & ~c["address"].str.contains("construction|closure|closed", case=False)].copy()
    c["dist_core_km"] = haversine_km(c["lat"], c["lng"], *CORE)
    hub_d = pd.DataFrame({h: haversine_km(c["lat"], c["lng"], *xy) for h, xy in HUBS.items()})
    c["nearest_hub"], c["dist_hub_km"] = hub_d.idxmin(axis=1).values, hub_d.min(axis=1).values
    for v, xy in VENUES.items():
        c[f"dist_{v.split()[0].lower()}_km"] = haversine_km(c["lat"], c["lng"], *xy)
    c["lot_type"] = np.select([c["dist_core_km"] <= 1.5, c["dist_hub_km"] <= 0.8],
                              ["commuter", "retail_leisure"], "mixed")
    print("Eligible Green P lots by type:", c["lot_type"].value_counts().to_dict())
    pick = (c.groupby("lot_type", group_keys=False)
             .apply(lambda g: g.sample(min(LOTS_PER_TYPE, len(g)), random_state=SEED)))
    pick = pick.sort_values(["lot_type", "id"]).reset_index(drop=True)
    pick["lot_id"] = ["TOR" + str(i).zfill(4) for i in pick["id"].astype(int)]
    # simulation metadata: which Birmingham lot lends its pattern, and a level factor
    pick["uci_template_lot"] = [rng.choice(lot_type_uci[lot_type_uci == t].index) for t in pick["lot_type"]]
    pick["level_factor"] = rng.uniform(*ASSUMPTIONS["level_factor"], len(pick)).round(3)
    pick["day_max_text"] = pick["rate_details"].apply(_day_max)
    return pick


def _day_max(rd):
    for p in (rd or {}).get("periods", []):
        for r in p.get("rates", []):
            if "Day Maximum" in r.get("when", ""):
                return r.get("rate")
    return None


# -------------------------------------------------------- 3. Toronto context
def calendar():
    dates = pd.date_range(START, END, freq="D")
    cal = pd.DataFrame({"date": dates})
    cal["holiday_name"] = cal["date"].dt.strftime("%Y-%m-%d").map(ONTARIO_HOLIDAYS)
    cal["is_holiday"] = cal["holiday_name"].notna().astype(int)
    return cal


def weather():
    w = json.load(open(RAW / "weather" / "toronto_hourly_2024_2025.json", encoding="utf-8"))["hourly"]
    w = pd.DataFrame(w).rename(columns={"time": "hour_ts", "temperature_2m": "temp_c",
                                        "precipitation": "precip_mm", "rain": "rain_mm",
                                        "snowfall": "snow_cm"})
    w["hour_ts"] = pd.to_datetime(w["hour_ts"])
    return w


def events():
    rows = []
    for y in (2024, 2025):
        m = json.load(open(RAW / "events" / f"mlb_bluejays_{y}.json", encoding="utf-8"))
        for d in m["dates"]:
            for g in d["games"]:
                if g["venue"]["name"] == "Rogers Centre" and g["status"]["detailedState"] == "Final":
                    rows.append({"league": "MLB", "venue": "Rogers Centre", "start_utc": g["gameDate"],
                                 "playoff": int(g["gameType"] != "R"), "game_type": g["gameType"]})
    for s in ("20232024", "20242025", "20252026"):
        h = json.load(open(RAW / "events" / f"nhl_leafs_{s}.json", encoding="utf-8"))
        for g in h["games"]:
            if g["homeTeam"]["abbrev"] == "TOR" and g["venue"]["default"] == "Scotiabank Arena" \
                    and g["gameType"] in (2, 3):
                rows.append({"league": "NHL", "venue": "Scotiabank Arena", "start_utc": g["startTimeUTC"],
                             "playoff": int(g["gameType"] == 3), "game_type": str(g["gameType"])})
    e = pd.DataFrame(rows)
    e["start_local"] = (pd.to_datetime(e["start_utc"], utc=True).dt.tz_convert("America/Toronto")
                        .dt.tz_localize(None))
    e = e[(e["start_local"] >= START) & (e["start_local"] < pd.Timestamp(END) + pd.Timedelta(days=1))]
    e = e.sort_values("start_local").drop(columns="start_utc").reset_index(drop=True)
    e.insert(0, "event_id", ["EV" + str(i + 1).zfill(4) for i in range(len(e))])
    print("Events:", e.groupby(["league", "playoff"]).size().to_dict())
    return e


# ------------------------------------------------------------ 4. Simulation
def extend_day(day18, ltype, weekend, r18):
    """Fill 07:00-07:30 and 17:00-22:30 around the 18 learned daytime slots."""
    out = np.zeros(len(SLOTS))
    out[UCI_IDX] = day18
    a0, a1 = ASSUMPTIONS["morning_share"][ltype][int(weekend)]
    out[0], out[1] = day18[0] * a0, day18[0] * a1
    floor, decay, bump = ASSUMPTIONS["evening"][ltype]["we" if weekend else "wd"]
    last, res = day18[-1] - r18[-1], r18[-1]
    for i in range(UCI_IDX[-1] + 1, len(SLOTS)):
        t = SLOTS[i]
        res = ASSUMPTIONS["resid_ar"] * res + rng.normal(0, ASSUMPTIONS["resid_sd"])
        out[i] = floor + (last - floor) * np.exp(-decay * (t - 16.5)) + bump * np.exp(-((t - 19) / 1.0) ** 2) + res
    return out


def simulate(lots, dow_prof, resid, dec, cal, wx, ev):
    A = ASSUMPTIONS
    dates = cal["date"]
    hol = cal.set_index("date")["holiday_name"]
    wx = wx.set_index("hour_ts")
    slot_ts = (dates.values[:, None] + (SLOTS * 3600e9).astype("timedelta64[ns]")[None, :])
    hour_ts = pd.DatetimeIndex(slot_ts.ravel()).floor("h")
    W = {k: wx[k].reindex(hour_ts).values.reshape(slot_ts.shape) for k in ["precip_mm", "snow_cm", "temp_c"]}
    daily_snow = wx["snow_cm"].groupby(wx.index.normalize()).sum().reindex(dates).values
    rain = (W["precip_mm"] >= 0.5) & (W["snow_cm"] == 0)
    snow = W["snow_cm"] >= 0.3
    slot_hours = (slot_ts - dates.values[:, None]) / np.timedelta64(1, "h")
    out = []
    for _, L in lots.iterrows():
        t, tmpl = L["lot_type"], L["uci_template_lot"]
        P, R = dow_prof[tmpl], resid[tmpl]
        M = np.zeros(slot_ts.shape)
        for i, day in enumerate(dates):
            is_hol = day.strftime("%Y-%m-%d") in ONTARIO_HOLIDAYS
            dow = 6 if is_hol else day.dayofweek
            we = dow >= 5
            pool = R["we" if we else "wd"]
            r = pool[rng.integers(len(pool))]
            base = P[dow]
            day18 = base + r
            row = extend_day(day18, t, we, r)
            # seasonality (month), learned December uplift, Christmas week
            mf = A["month"][t][day.month - 1]
            mf = dec[t] if mf is None else mf
            if (day.month == 12 and day.day >= 24) or (day.month == 1 and day.day <= 2):
                mf *= A["xmas_week_factor"][t] if not we else 1.0
            if is_hol:
                mf *= A["holiday_extra_factor"][t]
            if day.year == 2025:
                mf *= A["year_2025_factor"]
            if t == "commuter" and not we and day >= pd.Timestamp(A["rto_2025"]["start"]):
                mf *= A["rto_2025"]["factor"]
            row = row * mf * L["level_factor"]
            if t == "retail_leisure" and hol.get(day) == "Boxing Day":
                row = row + A["boxing_day_retail_boost"]
            M[i] = row
        # weather
        M += np.where(rain[: len(dates)], A["rain"][t], 0)
        M += np.where(snow, A["snow"][t], 0)
        M += np.where(daily_snow[:, None] >= 10, A["snowstorm_day"], 0)
        if t != "commuter":
            M += np.where(W["temp_c"] < -15, A["cold"], 0)
        if t == "retail_leisure":
            M += np.where(W["temp_c"] > 30, A["heat_retail"], 0)
        # events near this lot
        for _, e in ev.iterrows():
            dist = L[f"dist_{e['venue'].split()[0].lower()}_km"]
            if dist > A["event_radius_km"]:
                continue
            di = (e["start_local"].normalize() - dates.iloc[0]).days
            if not 0 <= di < len(dates):
                continue
            t0 = e["start_local"].hour + e["start_local"].minute / 60
            h = slot_hours[di]
            shape = np.interp(h, [t0 - 2.5, t0 - 0.5, t0 + 2.5, t0 + 3.5], [0, 1, 1, 0], left=0, right=0)
            amp = A["event_amp"][e["league"]] * (A["playoff_mult"] if e["playoff"] else 1)
            M[di] += amp * np.exp(-dist / A["event_decay_km"]) * shape
        M = np.clip(M, 0, 1)
        occ = np.rint(M * L["capacity"]).astype(int)
        out.append(pd.DataFrame({"lot_id": L["lot_id"], "slot_ts": slot_ts.ravel(),
                                 "capacity": int(L["capacity"]), "occupied_true": occ.ravel()}))
    return pd.concat(out, ignore_index=True)


# ---------------------------------------------- 5. Raw feed with data issues
def make_raw(truth):
    I = ISSUES
    raw = truth.rename(columns={"occupied_true": "occupied"}).copy()
    raw["issue"] = "none"
    lots = raw["lot_id"].unique()
    # sensor outages: whole days missing
    drop = np.zeros(len(raw), bool)
    for lot in rng.choice(lots, I["outage_lots"], replace=False):
        days = rng.integers(*I["outage_days"], endpoint=True)
        start = pd.Timestamp(START) + pd.Timedelta(days=int(rng.integers(30, 700)))
        drop |= (raw["lot_id"] == lot).values & raw["slot_ts"].between(start, start + pd.Timedelta(days=int(days))).values
    # random missing readings
    drop |= rng.random(len(raw)) < I["missing"]
    # stuck sensor: repeats the same value for several hours
    for lot in rng.choice(lots, I["stuck_lots"], replace=False):
        idx = np.flatnonzero(raw["lot_id"].values == lot)
        s = rng.integers(len(idx) - 40)
        n = rng.integers(*I["stuck_slots"], endpoint=True)
        seg = idx[s: s + n]
        raw.loc[seg, "occupied"] = raw.loc[seg[0], "occupied"]
        raw.loc[seg[1:], "issue"] = "stuck"
    # over-capacity and negative counts
    oc = rng.random(len(raw)) < I["over_capacity"]
    raw.loc[oc, "occupied"] = raw.loc[oc, "capacity"] + rng.integers(1, 30, oc.sum())
    raw.loc[oc, "issue"] = "over_capacity"
    ng = rng.random(len(raw)) < I["negative"]
    raw.loc[ng, "occupied"] = -rng.integers(1, 5, ng.sum())
    raw.loc[ng, "issue"] = "negative"
    raw.loc[drop, "issue"] = "missing"
    issues_log = raw["issue"].value_counts().to_dict()
    raw = raw[~drop]
    # duplicates (same reading sent twice) and timestamp jitter
    dup = raw.sample(frac=I["duplicates"], random_state=SEED)
    raw = pd.concat([raw, dup]).sort_values(["lot_id", "slot_ts"], kind="stable")
    jitter = rng.integers(-I["jitter_sec"], I["jitter_sec"] + 1, len(raw))
    raw["reading_ts"] = (raw["slot_ts"] + pd.to_timedelta(jitter, unit="s")).dt.floor("s")
    issues_log["duplicates"] = len(dup)
    return raw[["lot_id", "reading_ts", "capacity", "occupied"]].reset_index(drop=True), issues_log


def main():
    d = load_uci()
    lot_type_uci, prof, dow_prof, resid, dec = learn_patterns(d)
    lots = toronto_lots(lot_type_uci)
    cal, wx, ev = calendar(), weather(), events()
    truth = simulate(lots, dow_prof, resid, dec, cal, wx, ev)
    raw, log = make_raw(truth)

    lot_cols = ["lot_id", "address", "lat", "lng", "carpark_type", "capacity", "rate_half_hour",
                "day_max_text", "lot_type", "dist_core_km", "nearest_hub", "dist_hub_km",
                "dist_rogers_km", "dist_scotiabank_km"]
    lots[lot_cols].round(4).to_csv(OUT / "lots.csv", index=False)
    lots[["lot_id", "uci_template_lot", "level_factor"]].to_csv(OUT / "simulation_metadata.csv", index=False)
    cal.to_csv(OUT / "calendar.csv", index=False)
    wx.to_csv(OUT / "weather_hourly.csv", index=False)
    ev.to_csv(OUT / "events.csv", index=False)
    raw.to_csv(OUT / "occupancy_raw.csv.gz", index=False)
    truth.to_parquet(OUT / "simulation_truth.parquet", index=False)
    pd.Series({**{k: v for k, v in log.items()}, "raw_rows": len(raw), "truth_rows": len(truth)}) \
        .to_csv(OUT / "injected_issues_log.csv", header=["count"])
    # UCI clean data + pattern types, used for the report figures
    d.assign(lot_type=d["lot"].map(lot_type_uci))[["lot", "ts", "rate", "lot_type"]] \
        .to_csv(OUT / "uci_birmingham_clean.csv", index=False)
    print(f"Truth rows: {len(truth):,}  Raw rows: {len(raw):,}")
    print("Injected issues:", log)


if __name__ == "__main__":
    main()
