"""Predict the Peak: Green P day-ahead dynamic pricing, a concept site (team project).

Run:  streamlit run app.py
One scrolling page styled like a consumer parking website: hero with a phone preview,
scenario presets, "Where should I park?", one lot's day, how it works, results.
"""
from datetime import date as Date, time as Time
from html import escape
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import pydeck as pdk
import streamlit as st

from pricing import CONGESTED, CONGESTION_TRIGGER, ELASTICITIES, recommend_price, respond
from scenario import (DAY_NAMES, EVENT_OPTIONS, FEATS, WEATHER_OPTIONS, apply_scenario, base_day, normal_day,
                      walk_minutes, weather_profiles)

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
NOTE = "Occupancy is simulated for a proof of concept; prices are illustrative."
BRAND, BRAND_DARK, INK, MUTED, BG = "#006F51", "#004D38", "#25284A", "#6B7280", "#F4F6F9"
COLORS = {"discount": "#2E9E5B", "hold": "#9AA0A6", "raise": "#F08C00"}
RGB = {"discount": [46, 158, 91], "hold": [154, 160, 166], "raise": [240, 140, 0]}
ACTION_WORD = {"discount": "Discount", "hold": "Standard", "raise": "Busy"}
DESTINATIONS = {  # approximate coordinates
    "Eaton Centre": (43.6544, -79.3807),
    "Financial core (King & Bay)": (43.6487, -79.3815),
    "Rogers Centre": (43.6414, -79.3894),
    "Scotiabank Arena": (43.6435, -79.3791),
    "St. Lawrence Market": (43.6487, -79.3716),
    "Distillery District": (43.6503, -79.3596),
    "Yorkville": (43.6709, -79.3933),
}
SLOTS = [Time(7 + i // 2, 30 * (i % 2)) for i in range(32)]  # 07:00 .. 22:30
ACTUAL = "Actual (that day)"

st.set_page_config(page_title="Predict the Peak · Green P concept", page_icon="🅿️", layout="wide",
                   initial_sidebar_state="collapsed" if st.query_params.get("clean") == "1" else "expanded")

# ---------------------------------------------------------------- site styling
CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Raleway:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], .stApp, .stMarkdown, button, input, select, textarea {{
  font-family: Raleway, 'Segoe UI', Helvetica, Arial, sans-serif !important; }}
.stApp {{ background: #fff; color: {INK}; }}
.stApp, [data-testid="stMain"], [data-testid="stAppViewContainer"] {{ overflow-x: hidden !important; }}
#MainMenu, footer, [data-testid="stToolbarActions"], [data-testid="stMainMenu"], [data-testid="stDecoration"], [data-testid="stAppDeployButton"], [data-testid="stStatusWidget"]
  {{ display: none !important; }}
header[data-testid="stHeader"] {{ background: transparent !important; pointer-events: none; }}
header[data-testid="stHeader"] button, [data-testid="stSidebarCollapseButton"] button {{
  pointer-events: auto; background: #F5B841 !important; color: #1F2133 !important; border-radius: 10px !important;
  width: 36px !important; height: 36px !important; box-shadow: 0 2px 10px rgba(0,0,0,.35); opacity: 1 !important; }}
header[data-testid="stHeader"] button *, [data-testid="stSidebarCollapseButton"] button * {{
  color: #1F2133 !important; fill: #1F2133 !important; }}
header[data-testid="stHeader"] button:hover, [data-testid="stSidebarCollapseButton"] button:hover {{
  background: #FFD27A !important; }}
[data-testid="stSidebarCollapseButton"] {{ visibility: visible !important; }}
[data-testid="stSidebar"] {{ background: #1F2133 !important; }}
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p,
[data-testid="stSidebar"] [data-testid="stCaptionContainer"],
[data-testid="stSidebar"] [data-testid="stCheckbox"] label p,
[data-testid="stSidebar"] [role="radiogroup"] label p {{ color: #D5D8E3 !important; }}
.st-key-presets button * {{ color: inherit !important; }}
.presenter {{ font-weight: 800; letter-spacing: 2px; font-size: 13px; color: #F5B841 !important; }}
.presenter-sub {{ font-size: 12.5px; color: #9EA3B5 !important; margin: 4px 0 10px; line-height: 1.5; }}
.chips {{ margin-top: 20px; display: flex; flex-wrap: wrap; gap: 8px; }}
.chips span {{ background: #fff; border: 1px solid #DDE5E1; border-radius: 99px; padding: 7px 14px;
  font-size: 13.5px; font-weight: 700; color: {INK}; }}
.block-container {{ max-width: 1180px; padding-top: 0 !important; padding-bottom: 0; }}
a {{ color: {BRAND}; }}
/* full-bleed bands */
[data-testid="stMain"] {{ container-type: inline-size; }}
.band {{ width: 100cqw; margin-left: calc(50% - 50cqw); }}
.topstrip {{ background: {BRAND}; color: #fff; font-size: 13px; font-weight: 700; padding: 7px 0; }}
.topstrip .in, .nav .in, .hero .in, .foot .in {{ max-width: 1180px; margin: 0 auto; padding: 0 1.5rem;
  display: flex; align-items: center; justify-content: space-between; gap: 1rem; }}
.nav {{ background: {BG}; padding: 18px 0; }}
.brand {{ display: flex; align-items: center; gap: 12px; font-weight: 700; color: {BRAND}; font-size: 15px; }}
.pmark {{ width: 46px; height: 46px; border-radius: 50%; background: {BRAND}; color: #fff; display: flex;
  align-items: center; justify-content: center; font-weight: 800; font-size: 24px;
  box-shadow: inset 0 0 0 3px #fff, 0 0 0 2px {BRAND}; }}
.links a {{ color: {BRAND}; font-weight: 700; font-size: 14px; margin-left: 30px; text-decoration: none; }}
.links a.cta {{ background: {BRAND}; color: #fff; padding: 12px 18px; border-radius: 6px; }}
.hero {{ background: {BG}; padding: 34px 0 70px; overflow: hidden; position: relative; }}
.hero:after {{ content: ""; position: absolute; width: 760px; height: 760px; border-radius: 50%;
  background: #E4ECE9; right: -120px; top: -180px; z-index: 0; }}
.hero .in {{ position: relative; z-index: 1; align-items: center; }}
.hero h1 {{ font-size: 64px; line-height: 1.02; font-weight: 800; color: {INK}; margin: 0 0 18px;
  letter-spacing: -1px; padding: 0; }}
.hero .lead {{ font-size: 22px; color: {INK}; margin-bottom: 18px; }}
.hero .sub {{ font-size: 15px; color: {MUTED}; max-width: 520px; line-height: 1.6; }}
.btns a {{ display: inline-block; margin: 22px 12px 0 0; padding: 14px 22px; border-radius: 6px; font-weight: 800;
  font-size: 14px; text-decoration: none; letter-spacing: .3px; text-transform: uppercase; }}
.btn1 {{ background: {BRAND}; color: #fff !important; }}
.btn2 {{ background: #fff; color: {BRAND} !important; border: 2px solid {BRAND}; }}
.quote {{ margin-top: 30px; color: {INK}; font-size: 15px; }}
.quote b {{ color: #2E9E5B; letter-spacing: 2px; }}
/* phone */
.phone {{ width: 300px; min-width: 300px; background: #fff; border: 11px solid #1F2133; border-radius: 44px;
  box-shadow: 0 30px 60px rgba(20,30,40,.25); padding: 22px 18px 18px; position: relative; }}
.phone:before {{ content: ""; position: absolute; top: -1px; left: 50%; transform: translateX(-50%); width: 120px;
  height: 24px; background: #1F2133; border-radius: 0 0 16px 16px; }}
.ph-top {{ text-align: center; font-size: 12px; color: {MUTED}; margin-top: 10px; }}
.ph-lot {{ text-align: center; font-weight: 700; font-size: 16px; color: {INK}; margin: 4px 0 14px; }}
.ph-price {{ text-align: center; font-size: 44px; font-weight: 800; color: {INK}; line-height: 1; }}
.ph-price small {{ font-size: 14px; color: {MUTED}; font-weight: 600; }}
.pill {{ display: inline-block; padding: 3px 10px; border-radius: 99px; font-size: 12px; font-weight: 700;
  color: #fff; }}
.ph-meta {{ text-align: center; font-size: 12.5px; color: {MUTED}; margin: 10px 0 12px; }}
.ph-row {{ display: flex; justify-content: space-between; align-items: center; padding: 8px 4px;
  border-top: 1px solid #EEF0F3; font-size: 13.5px; color: {INK}; }}
.ph-row.on {{ background: #F1F7F4; border-radius: 8px; font-weight: 700; }}
.ph-alt {{ margin-top: 12px; background: #F1F7F4; border-radius: 10px; padding: 10px 12px; font-size: 12.5px;
  color: {BRAND_DARK}; }}
.ph-btn {{ margin-top: 12px; background: {BRAND}; color: #fff; border-radius: 8px; text-align: center;
  padding: 11px; font-weight: 700; font-size: 14px; }}
/* sections */
.sec {{ padding: 54px 0 10px; }}
.kicker {{ color: {BRAND}; font-weight: 800; letter-spacing: 2px; font-size: 13px; text-transform: uppercase; }}
.sec h2 {{ font-size: 40px; font-weight: 800; color: {INK}; margin: 6px 0 8px; letter-spacing: -.5px; padding: 0; }}
.sec p.d {{ color: {MUTED}; font-size: 16px; max-width: 760px; margin-bottom: 10px; }}
.say {{ background: #F1F7F4; border-left: 5px solid {BRAND}; border-radius: 10px; padding: 16px 20px;
  font-size: 16.5px; line-height: 1.6; color: {INK}; margin: 8px 0 16px; }}
.stats {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 16px; margin: 14px 0 6px; }}
.stat {{ background: #fff; border: 1px solid #E8EBEF; border-radius: 14px; padding: 18px 20px;
  box-shadow: 0 2px 10px rgba(20,30,40,.04); }}
.stat .v {{ font-size: 34px; font-weight: 800; color: {INK}; line-height: 1.1; }}
.stat .l {{ font-size: 13px; color: {MUTED}; font-weight: 600; margin-bottom: 6px; }}
.stat .c {{ font-size: 13px; font-weight: 700; margin-top: 4px; }}
.up {{ color: #C2410C; }} .down {{ color: #2E9E5B; }} .flat {{ color: {MUTED}; }}
.pick {{ border-radius: 16px; padding: 20px 22px; background: #fff; border: 1px solid #E8EBEF;
  box-shadow: 0 4px 18px rgba(20,30,40,.06); height: 100%; }}
.pick .t {{ font-size: 12.5px; font-weight: 800; letter-spacing: 1.5px; text-transform: uppercase; }}
.pick .n {{ font-size: 24px; font-weight: 800; color: {INK}; margin: 6px 0; }}
.pick .p {{ font-size: 30px; font-weight: 800; color: {INK}; }}
.pick .m {{ color: {MUTED}; font-size: 14px; }}
.lotrow {{ display: grid; grid-template-columns: 2.6fr .8fr 1.1fr 1.1fr 1fr 1fr; align-items: center; gap: 10px;
  padding: 12px 16px; border-bottom: 1px solid #EEF0F3; font-size: 14.5px; color: {INK}; }}
.lotrow.h {{ font-size: 12px; color: {MUTED}; font-weight: 700; text-transform: uppercase; letter-spacing: 1px; }}
.lotlist {{ background: #fff; border: 1px solid #E8EBEF; border-radius: 14px; overflow: hidden; margin-top: 16px; }}
.bar {{ height: 8px; background: #EEF0F3; border-radius: 9px; overflow: hidden; }}
.bar span {{ display: block; height: 100%; border-radius: 9px; }}
.steps {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 22px; margin-top: 18px; }}
.step {{ background: {BG}; border-radius: 16px; padding: 26px; }}
.step .num {{ width: 40px; height: 40px; border-radius: 50%; background: {BRAND}; color: #fff; font-weight: 800;
  display: flex; align-items: center; justify-content: center; margin-bottom: 14px; }}
.step h4 {{ font-size: 19px; font-weight: 800; color: {INK}; margin: 0 0 6px; padding: 0; }}
.step p {{ color: {MUTED}; font-size: 14.5px; line-height: 1.6; margin: 0; }}
.legend span {{ margin-right: 16px; font-size: 13.5px; color: {MUTED}; }}
.legend i {{ display: inline-block; width: 11px; height: 11px; border-radius: 50%; margin-right: 6px;
  vertical-align: -1px; }}
.foot {{ background: {BRAND_DARK}; color: #D7E6E0; padding: 34px 0; margin-top: 60px; font-size: 13.5px; }}
.foot b {{ color: #fff; }}
/* streamlit widgets in brand style */
.st-key-scenario {{ background: #fff; border: 1px solid #E8EBEF; border-radius: 16px; padding: 18px 20px 6px;
  box-shadow: 0 4px 18px rgba(20,30,40,.05); }}
.st-key-presets button {{ border-radius: 99px !important; border: 2px solid {BRAND} !important;
  color: {BRAND} !important; font-weight: 700 !important; background: #fff !important; }}
.st-key-presets button:hover, .st-key-presets button[data-testid="stBaseButton-primary"] {{
  background: {BRAND} !important; color: #fff !important; }}
.st-key-presets button p {{ font-weight: 700 !important; color: inherit !important; text-align: left; }}
.st-key-presets button {{ justify-content: flex-start !important; }}
[data-testid="stWidgetLabel"] p {{ font-weight: 700 !important; color: {INK} !important; font-size: 13px !important; }}
[data-testid="stDeckGlJsonChart"] {{ border-radius: 16px; overflow: hidden; }}
details summary p {{ font-weight: 700; color: {BRAND}; }}
</style>
"""
st.html(CSS)


# ---------------------------------------------------------------- loading (cached)
@st.cache_resource(show_spinner="Loading model…")
def load_model():
    path = HERE / "model.joblib"
    if not path.exists():
        st.error("model.joblib not found. Run `python train_model.py` first.")
        st.stop()
    bundle = joblib.load(path)
    m = bundle["meta"]
    print("\n".join([
        "=" * 64,
        f"[demo] Model test MAE: {m['test_mae_pts']:.2f} points (3A reported 5.32; naive {m['naive_mae_pts']:.2f})",
        f"[demo] Action match vs Role 3B: {m['match_3b_pct']:.1f}% of {m['match_slots']:,} test slots",
        f"[demo] All test prices within 90-115% of reference: {m['prices_in_bounds']}",
        "=" * 64]), flush=True)
    return bundle


@st.cache_resource(show_spinner="Loading data…")
def load_data():
    df = pd.read_parquet(DATA / "model_ready.parquet")
    df["date"] = pd.to_datetime(df["date"])
    df["slot_ts"] = pd.to_datetime(df["slot_ts"])
    lots = pd.read_csv(DATA / "lots.csv", encoding="utf-8")
    lots["short"] = lots["address"].str.split(" - ").str[0].str.replace(r"\s+\(", " (", regex=True)
    p3b = pd.read_parquet(DATA / "pricing_3b.parquet")
    p3b["date"] = p3b["slot_ts"].dt.normalize()
    return df, lots, weather_profiles(df), p3b


bundle = load_model()
df, lots, profiles, p3b = load_data()
LOT_INFO = lots.set_index("lot_id")
MIN_D, MAX_D = df["date"].min().date(), df["date"].max().date()


def predict(x: pd.DataFrame, elasticity: float) -> pd.DataFrame:
    """Forecast + pricing rule + driver response for feature rows x."""
    out = x[["lot_id", "slot_ts", "slot_index", "capacity", "rate_half_hour"]].copy()
    out["pred_occ"] = np.clip(bundle["reg"].predict(x[FEATS]), 0, 1)
    out["p_congested"] = bundle["clf"].predict_proba(x[FEATS])[:, 1]
    out["pred_q90"] = np.clip(bundle["q90"].predict(x[FEATS]), 0, 1)
    price, action = recommend_price(out["rate_half_hour"], out["pred_occ"], out["p_congested"])
    out["price"], out["action"] = price, action
    out["post_occ"] = respond(out["pred_occ"], out["price"], out["rate_half_hour"], elasticity)
    return out


# ---------------------------------------------------------------- presets + state
PRESETS = {
    "🏟️ Game night": dict(lot="TOR0052", dest="Rogers Centre", arrive=Time(19, 0), date=Date(2025, 9, 9),
                          weather="Clear", event="Blue Jays home game (Rogers Centre)", start=Time(19, 7),
                          holiday="No", dow=ACTUAL),
    "🌧️ Rain tomorrow": dict(lot="TOR0026", dest="Financial core (King & Bay)", arrive=Time(8, 30),
                             date=Date(2025, 11, 27), weather="Rain", event="None", start=Time(19, 7),
                             holiday="No", dow=ACTUAL),
    "🎉 Holiday": dict(lot="TOR0036", dest="Financial core (King & Bay)", arrive=Time(12, 0),
                      date=Date(2025, 11, 24), weather="Clear", event="None", start=Time(19, 7), holiday="Yes",
                      dow=ACTUAL),
    "🛍️ Eaton Centre, 4:30 pm": dict(lot="TOR0034", dest="Eaton Centre", arrive=Time(16, 30),
                                     date=Date(2025, 11, 11), weather="Clear", event="None", start=Time(19, 7),
                                     holiday="No", dow=ACTUAL),
    "🌙 Quiet Sunday evening": dict(lot="TOR0052", dest="Financial core (King & Bay)", arrive=Time(20, 0),
                                   date=Date(2025, 11, 16), weather="Clear", event="None", start=Time(19, 7),
                                   holiday="No", dow=ACTUAL),
}
DEFAULTS = dict(PRESETS["🏟️ Game night"], replay=False, elas="Base (-0.40)", offline=False,
                preset="🏟️ Game night")
for k, v in DEFAULTS.items():
    st.session_state.setdefault(k, v)


def use_preset(name):
    for k, v in PRESETS[name].items():
        st.session_state[k] = v
    st.session_state["replay"] = False
    st.session_state["preset"] = name


def clear_preset():
    st.session_state["preset"] = None


# ?preset=1..5 opens a preset directly (used by take_screenshots.py); applied once per browser session
_qp = st.query_params.get("preset")
if _qp and _qp.isdigit() and 1 <= int(_qp) <= len(PRESETS) and not st.session_state.get("_qp_done"):
    use_preset(list(PRESETS)[int(_qp) - 1])
    st.session_state["_qp_done"] = True


S = st.session_state


# ---------------------------------------------------------------- helpers
def t12(t: Time) -> str:
    h = t.hour % 12 or 12
    return f"{h}:{t.minute:02d} {'am' if t.hour < 12 else 'pm'}"


def slot_label(i: int) -> str:
    return t12(SLOTS[i])


def slot_end(i: int) -> str:
    return "11:00 pm" if i >= 31 else slot_label(i + 1)


def money(x):
    return f"${x:,.2f}"


def runs(mask):
    """Contiguous True runs in a boolean list -> [(start_idx, end_idx)]."""
    out, s = [], None
    for i, m in enumerate(list(mask) + [False]):
        if m and s is None:
            s = i
        elif not m and s is not None:
            out.append((s, i - 1))
            s = None
    return out


def scenario_kwargs():
    return dict(weather=None if S["weather"] == ACTUAL else S["weather"],
                event=None if S["event"] == ACTUAL else S["event"],
                event_start_h=S["start"].hour + S["start"].minute / 60,
                holiday=None if S["holiday"] == ACTUAL else S["holiday"] == "Yes",
                day_of_week=None if S["dow"] == ACTUAL else DAY_NAMES.index(S["dow"]))


def is_normal_scenario():
    kw = scenario_kwargs()
    return (kw["weather"] in (None, "Clear") and kw["event"] in (None, "None") and not kw["holiday"]
            and kw["day_of_week"] is None)


def describe_scenario(day):
    bits = []
    kw = scenario_kwargs()
    if kw["event"] not in (None, "None"):
        bits.append(f"a {kw['event'].split(' (')[0]} at {t12(S['start'])}")
    if kw["weather"] in ("Rain", "Heavy rain", "Snow"):
        bits.append(kw["weather"].lower())
    if kw["holiday"]:
        bits.append("a holiday")
    if kw["day_of_week"] is not None:
        bits.append(f"treated as a {DAY_NAMES[kw['day_of_week']]}")
    name = pd.Timestamp(day).strftime("%A %b %d, %Y").replace(" 0", " ")
    return name, (", ".join(bits) if bits else "no special scenario")


@st.cache_data(show_spinner=False, max_entries=64)
def run_day(day, kw_items, elasticity):
    """Forecast all lots for one date: scenario vs normal day (+ the same scenario with clear weather)."""
    kw = dict(kw_items)
    base = base_day(df, day)
    if base.empty:
        return None
    scen = predict(apply_scenario(base, lots, profiles, **kw), elasticity)
    norm = predict(normal_day(base, lots, profiles), elasticity)
    clear = predict(apply_scenario(base, lots, profiles, **{**kw, "weather": "Clear"}), elasticity)
    return scen, norm, clear


def pill(action):
    return f"<span class='pill' style='background:{COLORS[action]}'>{ACTION_WORD[action]}</span>"


def stat(label, value, change="", tone="flat"):
    return (f"<div class='stat'><div class='l'>{label}</div><div class='v'>{value}</div>"
            f"<div class='c {tone}'>{change}</div></div>")


def chart_style(c):
    return (c.configure(font="Raleway").configure_view(stroke=None)
            .configure_axis(gridColor="#EEF1F4", domainColor="#D6DAE0", labelColor=MUTED, titleColor=MUTED,
                            labelFont="Raleway", titleFont="Raleway", titleFontWeight=600)
            .configure_legend(labelFont="Raleway", labelColor=INK, titleFont="Raleway"))


# ---------------------------------------------------------------- compute (once per run)
day = pd.Timestamp(S["date"])
ELAS = ELASTICITIES[S["elas"]]
RES = run_day(day, tuple(scenario_kwargs().items()), ELAS)


def nearby_alternative(scen_all, lot_id, si):
    """Cheaper lot within a 20-minute walk of lot_id that is unlikely to be full at slot si."""
    me = LOT_INFO.loc[lot_id]
    at = scen_all[scen_all.slot_index == si].merge(lots[["lot_id", "short", "lat", "lng"]], on="lot_id")
    at["km"], at["walk"] = walk_minutes(me.lat, me.lng, at.lat.values, at.lng.values)
    mine = at[at.lot_id == lot_id].iloc[0]
    c = at[(at.lot_id != lot_id) & (at.walk <= 20) & (at.p_congested < CONGESTION_TRIGGER)
           & (at.pred_occ < CONGESTED) & (at.price < mine.price)]
    return None if c.empty else c.sort_values(["price", "walk"]).iloc[0]


# ================================================================ NAV + HERO
def phone_html():
    if RES is None:
        return "<div class='phone'><div class='ph-lot'>No data for this date</div></div>"
    scen_all = RES[0]
    lot = S["lot"]
    si = SLOTS.index(S["arrive"])
    d = scen_all[scen_all.lot_id == lot].set_index("slot_index")
    r = d.loc[si]
    dname = pd.Timestamp(day).strftime("%a %b %d").replace(" 0", " ")
    rows = ""
    for i in range(max(0, si - 2), min(32, si + 4)):
        x = d.loc[i]
        rows += (f"<div class='ph-row{' on' if i == si else ''}'><span>{slot_label(i)}</span>"
                 f"<span>{pill(x.action)}&nbsp; <b>{money(x.price)}</b></span></div>")
    alt_ = nearby_alternative(scen_all, lot, si)
    alt_html = (f"<div class='ph-alt'>💚 <b>Cheaper nearby:</b> {escape(alt_.short)} · {money(alt_.price)} · "
                f"{alt_.walk:.0f} min walk from here</div>") if alt_ is not None else ""
    return f"""
<div class='phone'>
  <div class='ph-top'>Tomorrow · {dname}</div>
  <div class='ph-lot'>{escape(LOT_INFO.loc[lot, 'short'])}</div>
  <div class='ph-price'>{money(r.price)} <small>/ 30 min</small></div>
  <div style='text-align:center;margin-top:8px'>{pill(r.action)}</div>
  <div class='ph-meta'>at {slot_label(si)} · forecast {r.pred_occ:.0%} full · {r.p_congested:.0%} chance it's full
    <br>standard rate {money(r.rate_half_hour)}</div>
  {rows}
  {alt_html}
  <div class='ph-btn'>Prices posted the day before</div>
</div>"""


def conditions_html():
    """What the app 'knows' about tomorrow, shown to drivers as chips (from the scenario or the real day)."""
    kw = scenario_kwargs()
    real = df[df["date"] == day]
    chips = [f"📅 Tomorrow · {day.strftime('%A %b %d').replace(' 0', ' ')}"]
    w = kw["weather"]
    if w is None:
        w = "Snow" if real["is_snow"].mean() > .15 else "Rain" if real["is_rain"].mean() > .15 else "Clear"
    chips.append({"Clear": "☀️ Clear", "Rain": "🌧️ Rain forecast", "Heavy rain": "⛈️ Heavy rain forecast",
                  "Snow": "🌨️ Snow forecast"}[w])
    if kw["event"] is None:
        lg = set(real["event_league"].astype(str)) - {"none"}
        if lg:
            chips.append("🏟️ " + " & ".join(sorted("Blue Jays game" if x.startswith("MLB") else "Maple Leafs game"
                                                   for x in lg)))
    elif kw["event"] != "None":
        chips.append(f"🏟️ {kw['event'].split(' (')[0]} · {t12(S['start'])}")
    hol = kw["holiday"] if kw["holiday"] is not None else bool(real["is_holiday"].max())
    if hol:
        chips.append("🎉 Holiday")
    return "<div class='chips'>" + "".join(f"<span>{escape(c)}</span>" for c in chips) + "</div>"


st.html(f"""
<div class='band topstrip'><div class='in'><span>Concept prototype by a six-person analytics team</span>
<span>Not an official Green P website · {NOTE}</span></div></div>
<div class='band nav'><div class='in'>
  <div class='brand'><div class='pmark'>P</div><div>Predict the Peak<br><span style='color:{MUTED};font-weight:600;
    font-size:13px'>Day-ahead pricing for Green P lots</span></div></div>
  <div class='links'><a href='#find'>Where to park</a><a href='#lot'>Tomorrow's prices</a>
    <a href='#how'>How it works</a><a class='cta' href='#find'>Find parking</a></div>
</div></div>
<div class='band hero'><div class='in'>
  <div>
    <h1>Park. Plan.<br>Pay fair.</h1>
    <div class='lead'>Know tomorrow's price today.</div>
    <div class='sub'>Every Green P lot, every half hour, priced a day ahead from a forecast of rush hour, weather,
      holidays and Blue Jays and Maple Leafs games. Busy lots cost a little more; quiet lots cost less.
      Everyone finds a spot.</div>
    {conditions_html()}
    <div class='btns'><a class='btn1' href='#find'>Find parking →</a><a class='btn2' href='#lot'>See tomorrow's prices →</a></div>
    <div class='quote'>Prices posted the day before · capped at +15% · never personalised · a cheaper lot always nearby</div>
  </div>
  {phone_html()}
</div></div>
""")


# ================================================================ PRESENTER PANEL (sidebar, not part of the app)
with st.sidebar:
    st.html("<div class='presenter'>🎤 PRESENTER CONTROLS</div><div class='presenter-sub'>Not part of the app. "
            "In real life tomorrow's conditions come from the weather forecast, the holiday calendar and the "
            "Jays / Leafs schedules.</div>")
    with st.container(key="presets"):
        for name in PRESETS:
            st.button(name, on_click=use_preset, args=(name,), width="stretch",
                      type="primary" if S.get("preset") == name else "secondary")
    st.divider()
    st.date_input("Tomorrow is…", key="date", min_value=MIN_D, max_value=MAX_D, on_change=clear_preset,
                  help="Real feature rows for this date are the base. Oct–Dec 2025 is the test period.")
    st.selectbox("Weather", [ACTUAL] + WEATHER_OPTIONS, key="weather", on_change=clear_preset)
    st.selectbox("Game", [ACTUAL] + list(EVENT_OPTIONS), key="event", on_change=clear_preset)
    if S["event"] not in (ACTUAL, "None"):
        st.time_input("Game start", key="start", step=60, on_change=clear_preset)
    c = st.columns(2)
    c[0].selectbox("Holiday", [ACTUAL, "Yes", "No"], key="holiday", on_change=clear_preset)
    c[1].selectbox("Day of week", [ACTUAL] + DAY_NAMES, key="dow", on_change=clear_preset)
    st.radio("Driver price sensitivity (elasticity)", list(ELASTICITIES), key="elas")
    st.divider()
    st.checkbox("Replay a real day (Role 3B rows)", key="replay",
                help="Safe fallback: the lot section shows the actual 3B forecast and prices, no re-prediction.")
    st.checkbox("Offline map", key="offline", help="No street tiles; lots and destination still show.")
    st.caption(NOTE)


# ================================================================ FIND
def section_find():
    st.html("<div class='sec' id='find'><div class='kicker'>Where should I park?</div>"
            "<h2>The closest spot, or the best value</h2><p class='d'>Lots within about 2 km of your destination, "
            "coloured by tomorrow's price. Walking time = straight-line distance × 1.3 at 4.8 km/h.</p></div>")
    c = st.columns([3, 2])
    dest = c[0].selectbox("Where are you going? (approximate location)", list(DESTINATIONS), key="dest")
    c[1].select_slider("Arriving at", options=SLOTS, key="arrive", format_func=t12)
    if RES is None:
        st.warning("No data for this date.")
        return
    scen_all = RES[0]
    si = SLOTS.index(S["arrive"])
    lat0, lng0 = DESTINATIONS[dest]
    at = scen_all[scen_all.slot_index == si].merge(lots[["lot_id", "short", "lat", "lng"]], on="lot_id")
    at["km"], at["walk"] = walk_minutes(lat0, lng0, at.lat.values, at.lng.values)
    near = at[at.km <= 2.0].sort_values("walk").reset_index(drop=True)
    if near.empty:
        st.warning("No Green P lots in our 30-lot sample within 2 km of this destination.")
        return
    closest = near.iloc[0]
    cand = near.iloc[1:]
    cand = cand[(cand.p_congested < CONGESTION_TRIGGER) & (cand.pred_occ < CONGESTED) & (cand.walk <= 20)]
    cheaper = cand[cand.price < closest.price]
    pool = cheaper if not cheaper.empty else cand
    best = pool.sort_values(["price", "walk"]).iloc[0] if not pool.empty else None

    dname, sdesc = describe_scenario(day)
    st.html(f"<p class='d'><b>{dname}</b> ({sdesc}) · arriving at <b>{t12(S['arrive'])}</b> near "
            f"<b>{escape(dest)}</b></p>")
    k1, k2 = st.columns(2)
    k1.html(pick_card("📍 Closest", closest, closest, "#25284A"))
    if best is not None:
        k2.html(pick_card("💚 Best value: short walk, cheaper, free spot likely", best, closest, BRAND))
    else:
        k2.html("<div class='pick'><div class='t' style='color:#6B7280'>💚 Best value</div><div class='m' "
                "style='margin-top:10px'>No nearby lot is clearly better than the closest one at this time: "
                "the whole area is busy.</div></div>")

    near["color"] = near.action.map(RGB)
    near["radius"] = 22 + np.sqrt(near.capacity) * 2.4
    near["tip"] = near.apply(lambda r: f"{r.short}<br>{r.walk:.0f} min walk · forecast {r.pred_occ:.0%} full<br>"
                                       f"chance full {r.p_congested:.0%} · {money(r.price)}", axis=1)
    dest_df = pd.DataFrame({"lat": [lat0], "lng": [lng0], "tip": [f"{dest} (approximate)"], "label": [dest]})
    layers = [
        pdk.Layer("ScatterplotLayer", near, get_position="[lng, lat]", get_fill_color="color", get_radius="radius",
                  opacity=0.9, stroked=True, get_line_color=[255, 255, 255], line_width_min_pixels=2,
                  pickable=True),
        pdk.Layer("ScatterplotLayer", dest_df, get_position="[lng, lat]", get_fill_color=[37, 40, 74],
                  get_radius=45, pickable=True, stroked=True, get_line_color=[255, 255, 255],
                  line_width_min_pixels=3),
        pdk.Layer("TextLayer", dest_df, get_position="[lng, lat]", get_text="label", get_size=15,
                  get_color=[37, 40, 74], get_pixel_offset=[0, -20]),
        pdk.Layer("TextLayer", near.assign(lbl=near.price.map(money)), get_position="[lng, lat]", get_text="lbl",
                  get_size=12, get_color=[30, 30, 30], get_pixel_offset=[0, 20]),
    ]
    deck = pdk.Deck(layers=layers, initial_view_state=pdk.ViewState(latitude=lat0, longitude=lng0, zoom=13.9),
                    map_style=None if S["offline"] else "light", tooltip={"html": "{tip}"})
    st.html("<div style='height:14px'></div>")
    st.pydeck_chart(deck, height=440)
    st.html("<div class='legend'>" + "".join(f"<span><i style='background:{COLORS[a]}'></i>{ACTION_WORD[a]} "
                                             f"price</span>" for a in COLORS) +
            "<span>· dot size = number of spaces · destination coordinates are approximate</span></div>")

    head = ("<div class='lotrow h'><div>Lot</div><div>Walk</div><div>Forecast</div><div>Chance full</div>"
            "<div>Price</div><div>Saving</div></div>")
    body = ""
    for _, r in near.iterrows():
        save = closest.price - r.price
        occ_col = "#C2410C" if r.pred_occ >= CONGESTED else ("#2E9E5B" if r.pred_occ < .3 else "#6B7280")
        body += (f"<div class='lotrow'><div><b>{escape(r.short)}</b></div><div>{r.walk:.0f} min</div>"
                 f"<div><div class='bar'><span style='width:{r.pred_occ * 100:.0f}%;background:{occ_col}'></span>"
                 f"</div><span style='font-size:12.5px;color:{MUTED}'>{r.pred_occ:.0%} full</span></div>"
                 f"<div>{r.p_congested:.0%}</div><div>{pill(r.action)} <b>{money(r.price)}</b></div>"
                 f"<div style='color:#2E9E5B;font-weight:700'>{money(save) if save > 0.004 else '—'}</div></div>")
    st.html(f"<div class='lotlist'>{head}{body}</div>")


def pick_card(title, r, closest, colour):
    save = closest.price - r.price
    save_txt = f" · <b style='color:#2E9E5B'>saves {money(save)}</b> per half hour" if save > 0.004 else ""
    return (f"<div class='pick'><div class='t' style='color:{colour}'>{title}</div>"
            f"<div class='n'>{escape(r.short)}</div>"
            f"<div><span class='p'>{money(r.price)}</span> <span class='m'>/ 30 min</span> &nbsp;{pill(r.action)}</div>"
            f"<div class='m' style='margin-top:8px'>{r.walk:.0f} min walk · forecast {r.pred_occ:.0%} full · "
            f"{r.p_congested:.0%} chance it's full{save_txt}</div></div>")


# ================================================================ ONE LOT
def section_lot():
    st.html("<div class='sec' id='lot'><div class='kicker'>Tomorrow's prices</div>"
            "<h2>When is my lot busy, and what will it cost?</h2><p class='d'>The green line is tomorrow's forecast; "
            "the grey dashed line is what a normal day (no rain, no game, no holiday) would look like. "
            "Prices only move between −10% and +15% of the standard rate.</p></div>")
    lot_ids = lots.sort_values("dist_core_km")["lot_id"].tolist()
    fmt = lambda i: (f"{LOT_INFO.loc[i, 'short']}  ·  {LOT_INFO.loc[i, 'carpark_type']}, "
                     f"{LOT_INFO.loc[i, 'capacity']:,} spaces, standard {money(LOT_INFO.loc[i, 'rate_half_hour'])}")
    lot = st.selectbox("Choose a lot", lot_ids, key="lot", format_func=fmt)
    info = LOT_INFO.loc[lot]
    p0 = float(info["rate_half_hour"])
    if S["replay"]:
        return replay_real_day(lot, p0)
    if RES is None:
        st.warning("No data for this date.")
        return
    scen_all, norm_all, clear_all = RES
    scen = scen_all[scen_all.lot_id == lot].reset_index(drop=True)
    norm = norm_all[norm_all.lot_id == lot].reset_index(drop=True)
    clear = clear_all[clear_all.lot_id == lot].reset_index(drop=True)

    st.html(f"<div class='say'>{sentence_one_lot(info, scen, norm, clear, p0)}</div>")

    dpk = (scen.pred_occ.max() - norm.pred_occ.max()) * 100
    n_raise, n_raise_norm = int((scen.action == "raise").sum()), int((norm.action == "raise").sum())
    avg_chg = (scen.price / p0 - 1).mean() * 100
    post = (scen.post_occ.max() - scen.pred_occ.max()) * 100
    st.html("<div class='stats'>" +
            stat("Peak forecast occupancy", f"{scen.pred_occ.max():.0%}",
                 f"{dpk:+.1f} pts vs normal day", "up" if dpk > 0.5 else "down" if dpk < -0.5 else "flat") +
            stat("Busy half-hours (price up)", f"{n_raise} <span style='font-size:18px;color:#6B7280'>of 32</span>",
                 f"{n_raise - n_raise_norm:+d} vs normal day", "flat") +
            stat("Average price vs standard", f"{avg_chg:+.1f}%", f"standard {money(p0)} / 30 min", "flat") +
            stat("Peak after drivers react", f"{scen.post_occ.max():.0%}", f"{post:+.1f} pts from the price",
                 "down" if post < -0.5 else "flat") + "</div>")

    long = pd.concat([
        pd.DataFrame({"t": scen.slot_ts, "occ": norm.pred_occ, "series": "Normal day"}),
        pd.DataFrame({"t": scen.slot_ts, "occ": scen.pred_occ, "series": "This scenario"}),
        pd.DataFrame({"t": scen.slot_ts, "occ": scen.post_occ, "series": "After the price change"}),
    ])
    long["occ_pct"] = long.occ * 100
    dom = ["Normal day", "This scenario", "After the price change"]
    xenc = alt.X("t:T", title=None, axis=alt.Axis(format="%-I %p", labelAngle=0, tickCount=16, grid=False))
    band = alt.Chart(pd.DataFrame({"y0": [0], "y1": [30]})).mark_rect(color="#2E9E5B", opacity=0.07).encode(
        y="y0:Q", y2="y1:Q")
    rule = alt.Chart(pd.DataFrame({"y": [85]})).mark_rule(color="#C2410C", strokeDash=[6, 4]).encode(y="y:Q")
    t0 = scen.slot_ts.iloc[0]
    rule_txt = alt.Chart(pd.DataFrame({"y": [85], "t": [t0]})).mark_text(
        align="left", dy=-8, color="#C2410C", fontSize=12, fontWeight=700).encode(
        x="t:T", y="y:Q", text=alt.value("85% = full"))
    band_txt = alt.Chart(pd.DataFrame({"y": [30], "t": [t0]})).mark_text(
        align="left", dy=12, color="#2E9E5B", fontSize=12, fontWeight=700).encode(
        x="t:T", y="y:Q", text=alt.value("under 30% = quiet"))
    lines = alt.Chart(long).mark_line(strokeWidth=3, interpolate="monotone", clip=True).encode(
        x=xenc, y=alt.Y("occ_pct:Q", title="Forecast occupancy (%)", scale=alt.Scale(domain=[0, 100])),
        color=alt.Color("series:N", title=None, legend=alt.Legend(orient="top", labelLimit=320, symbolStrokeWidth=3),
                        scale=alt.Scale(domain=dom, range=["#A3AAB3", BRAND, "#7CC4A6"])),
        strokeDash=alt.StrokeDash("series:N", legend=None,
                                  scale=alt.Scale(domain=dom, range=[[6, 4], [1, 0], [2, 3]])),
        tooltip=[alt.Tooltip("t:T", title="Slot", format="%-I:%M %p"), "series:N",
                 alt.Tooltip("occ_pct:Q", title="Occupancy %", format=".1f")])
    st.altair_chart(chart_style((band + rule + lines + rule_txt + band_txt).properties(height=330)),
                    width="stretch")
    st.html("<p class='d' style='margin:8px 0 0'><b>Tomorrow's posted price, per half hour</b> "
            "(bars run up or down from the standard rate)</p>")
    strip = scen.assign(t=scen.slot_ts)
    st.altair_chart(chart_style(price_strip(strip, p0)), width="stretch")

    if S["weather"] in ("Rain", "Heavy rain", "Snow"):
        rain_reactors(scen_all, clear_all)


def price_strip(strip, p0, t="t", price="price", action="action"):
    """Bars from the standard price up (raise) or down (discount); a grey tick for hold."""
    ymin, ymax = p0 * 0.86, p0 * 1.19
    x = alt.X(f"{t}:T", title=None, axis=alt.Axis(format="%-I %p", labelAngle=0, tickCount=16, grid=False))
    y = alt.Y(f"{price}:Q", title="$ per 30 min", scale=alt.Scale(domain=[ymin, ymax]),
              axis=alt.Axis(format="$.2f", tickCount=4))
    color = alt.Color(f"{action}:N", title=None, legend=alt.Legend(orient="top", labelExpr=(
        "datum.label == 'raise' ? 'Busy (price up)' : datum.label == 'discount' ? 'Quiet (discount)' : 'Standard'")),
        scale=alt.Scale(domain=list(COLORS), range=list(COLORS.values())))
    tip = [alt.Tooltip(f"{t}:T", title="Slot", format="%-I:%M %p"), alt.Tooltip(f"{action}:N", title="Action"),
           alt.Tooltip(f"{price}:Q", title="Price", format="$.2f")]
    base = alt.Chart(strip)
    bars = base.mark_bar(width=alt.RelativeBandSize(0.78), cornerRadius=3).encode(
        x=x, y=y, y2=alt.datum(p0), color=color, tooltip=tip)
    ticks = base.mark_tick(thickness=3, size=14).encode(x=x, y=y, color=color, tooltip=tip)
    ref = alt.Chart(pd.DataFrame({"y": [p0]})).mark_rule(color=INK, strokeDash=[4, 3]).encode(y="y:Q")
    ref_txt = alt.Chart(pd.DataFrame({"y": [p0], "t": [strip[t].iloc[-1]]})).mark_text(
        align="right", dy=-9, fontSize=12, fontWeight=700, color=INK).encode(
        x="t:T", y="y:Q", text=alt.value(f"standard {money(p0)}"))
    return (bars + ticks + ref + ref_txt).properties(height=190)


def sentence_one_lot(info, scen, norm, clear, p0):
    dname, sdesc = describe_scenario(day)
    addr = escape(info["short"])
    parts = [f"<b>{dname}</b> ({escape(sdesc)})."]
    r_runs = runs(scen.action == "raise")
    d_runs = runs(scen.action == "discount")
    if r_runs:
        s, e = max(r_runs, key=lambda r: r[1] - r[0])
        extra = f" (plus {len(r_runs) - 1} shorter period{'s' if len(r_runs) > 2 else ''})" if len(r_runs) > 1 else ""
        parts.append(f"{addr} is likely to fill from {slot_label(s)} to {slot_end(e)}{extra}, so the price rises "
                     f"from {money(p0)} to <b>{money(scen.price[s])}</b> per half hour.")
    else:
        parts.append(f"{addr} is not expected to fill at any point, so there are no price rises.")
    if d_runs:
        s, e = max(d_runs, key=lambda r: r[1] - r[0])
        parts.append(f"From {slot_label(s)} to {slot_end(e)} it is quiet, so it drops to "
                     f"<b>{money(scen.price[s])}</b>.")
    if not is_normal_scenario():
        delta = (scen.pred_occ - norm.pred_occ) * 100
        changed = int((scen.action != norm.action).sum())
        i = int(delta.abs().idxmax())
        big = delta[i]
        if abs(big) < 3:
            parts.append(f"Compared with a normal day the forecast moves by at most {abs(big):.1f} points "
                         f"({'the price is unchanged in every slot' if changed == 0 else f'only {changed} of 32 half-hour prices change'}).")
        else:
            parts.append(f"Compared with a normal day the forecast is {'up' if big > 0 else 'down'} by as much as "
                         f"{abs(big):.0f} points (at {slot_label(i)}), and {changed} of 32 half-hour prices change.")
        c_runs = runs(scen.price != norm.price)
        if c_runs:
            s, e = max(c_runs, key=lambda r: r[1] - r[0])
            seg_s, seg_n = scen.iloc[s:e + 1], norm.iloc[s:e + 1]
            lo, hi = seg_s.price.min(), seg_s.price.max()
            now = money(lo) if lo == hi else f"{money(lo)}–{money(hi)}"
            nlo, nhi = seg_n.price.min(), seg_n.price.max()
            was = money(nlo) if nlo == nhi else f"{money(nlo)}–{money(nhi)}"
            acts = " / ".join(dict.fromkeys(seg_n.action))
            parts.append(f"From {slot_label(s)} to {slot_end(e)} the price is <b>{now}</b> instead of {was} "
                         f"({acts} on a normal day).")
        if S["weather"] in ("Rain", "Heavy rain", "Snow"):
            w = (scen.pred_occ - clear.pred_occ) * 100
            parts.append(f"The weather alone moves this lot by {w.mean():+.1f} points on average "
                         f"(largest {w.abs().max():.1f}). In our data, time of day matters far more than weather.")
    return " ".join(parts)


def rain_reactors(scen_all, clear_all):
    d = scen_all[["lot_id"]].assign(delta=(scen_all.pred_occ.values - clear_all.pred_occ.values) * 100)
    g = d.groupby("lot_id").delta.agg(avg="mean", biggest=lambda s: s.loc[s.abs().idxmax()]).reset_index()
    g = g.assign(absmax=g.biggest.abs()).sort_values("absmax", ascending=False).head(5)
    rows = "".join(f"<div class='lotrow' style='grid-template-columns:3fr 1.2fr 1fr 1fr'><div><b>"
                   f"{escape(LOT_INFO.loc[r.lot_id, 'short'])}</b></div><div>{LOT_INFO.loc[r.lot_id, 'lot_type'].replace('_', ' / ')}</div>"
                   f"<div>{r.avg:+.1f} pts</div><div>{r.biggest:+.1f} pts</div></div>" for r in g.itertuples())
    st.html(f"<p class='d' style='margin-top:18px'><b>Which lots react most to {S['weather'].lower()} on this "
            f"date?</b> Forecast change vs clear weather.</p><div class='lotlist'><div class='lotrow h' "
            f"style='grid-template-columns:3fr 1.2fr 1fr 1fr'><div>Lot</div><div>Type</div><div>Average</div>"
            f"<div>Largest</div></div>{rows}</div>")


def replay_real_day(lot, p0):
    r = p3b[(p3b.lot_id == lot) & (p3b.date == day)].sort_values("slot_ts").reset_index(drop=True)
    if r.empty:
        st.warning("Replay covers Jul–Dec 2025 (Role 3B valid + test). Pick a date in that range.")
        return
    st.html(f"<div class='say'>Replaying Role 3B's real output ({r.split.iloc[0]} rows) for this lot and date. "
            "Scenario settings are ignored.</div>")
    st.html("<div class='stats'>" +
            stat("Peak forecast occupancy", f"{r.pred_occ.max():.0%}") +
            stat("Busy half-hours (price up)", f"{(r.price_action == 'raise').sum()} of 32") +
            stat("Average price vs standard", f"{(r.recommended_rate_cad_half_hour / p0 - 1).mean() * 100:+.1f}%") +
            stat("Actual peak (simulated)", f"{r.actual_occ.max():.0%}") + "</div>")
    long = pd.concat([pd.DataFrame({"t": r.slot_ts, "occ": r.pred_occ * 100, "series": "3B forecast"}),
                      pd.DataFrame({"t": r.slot_ts, "occ": r.actual_occ * 100, "series": "Actual (simulated)"})])
    rule = alt.Chart(pd.DataFrame({"y": [85]})).mark_rule(color="#C2410C", strokeDash=[6, 4]).encode(y="y:Q")
    lines = alt.Chart(long).mark_line(strokeWidth=3, interpolate="monotone", clip=True).encode(
        x=alt.X("t:T", title=None, axis=alt.Axis(format="%-I %p", labelAngle=0, grid=False)),
        y=alt.Y("occ:Q", title="Occupancy (%)", scale=alt.Scale(domain=[0, 100])),
        color=alt.Color("series:N", title=None, legend=alt.Legend(orient="top"),
                        scale=alt.Scale(range=[BRAND, INK])))
    st.altair_chart(chart_style((rule + lines).properties(height=300)), width="stretch")
    st.altair_chart(chart_style(price_strip(r.rename(columns={"slot_ts": "t"}), p0,
                                            price="recommended_rate_cad_half_hour", action="price_action")),
                    width="stretch")


# ================================================================ HOW IT WORKS
def section_how():
    st.html("""
<div class='sec' id='how'><div class='kicker'>How it works</div><h2>Tomorrow's price, posted today</h2>
<p class='d'>No surprises at the gate. Prices are set the day before and stay fixed for the day.</p>
<div class='steps'>
 <div class='step'><div class='num'>1</div><h4>We forecast tomorrow</h4><p>Every evening we estimate how full each
  lot will be, every half hour from 7 am to 11 pm. The forecast uses the location, time of day, day of the week,
  the weather forecast, holidays and Blue Jays and Maple Leafs games.</p></div>
 <div class='step'><div class='num'>2</div><h4>We set a fair price</h4><p>If a lot is likely to be full, it costs
  15% more. If it will be quiet, it costs 10% less. Otherwise you pay the standard rate. The price is set per lot
  and per time, never per person.</p></div>
 <div class='step'><div class='num'>3</div><h4>You choose</h4><p>Prices appear in the app and on the signs the day
  before. Pay a little more for a sure spot next door, or walk a few minutes and save. We always show a cheaper
  lot nearby.</p></div>
</div></div>""")


section_find()
section_lot()
section_how()

st.html(f"""
<div class='band foot'><div class='in' style='display:block'>
<b>Predict the Peak</b> · a concept prototype by a six-person analytics team.
Not an official Green P or Toronto Parking Authority website.<br><br>
<b>Honesty note.</b> {NOTE} Toronto publishes no occupancy data, so patterns were learned from real UCI Birmingham
car parks and placed on 30 real Green P lots. Lots, capacity, 2019 rates, Toronto weather, Ontario holidays and
Jays / Leafs home games are real. Forecasts use observed weather, so accuracy is slightly optimistic.
Nothing goes live before a 3–6 month real-data pilot.
</div></div>""")
