"""
Data pipeline: report figures and dataset checks.
Run after build_dataset.py and preprocess.py:  python make_figures.py
Writes figures/*.png and data/validation_summary.csv
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
DATA, FIG = ROOT / "data", ROOT / "figures"
FIG.mkdir(exist_ok=True)

TYPES = ["commuter", "mixed", "retail_leisure"]
LABEL = {"commuter": "Commuter", "mixed": "Mixed", "retail_leisure": "Retail / leisure"}
COLOR = {"commuter": "#2a78d6", "mixed": "#eb6834", "retail_leisure": "#1baf7a"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": GRID,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.6, "axes.titlecolor": INK,
                     "axes.titlesize": 11, "figure.facecolor": "white", "axes.facecolor": "white",
                     "legend.frameon": False})

uci = pd.read_csv(DATA / "uci_birmingham_clean.csv", parse_dates=["ts"])
df = pd.read_parquet(DATA / "model_ready.parquet")
lots = pd.read_csv(DATA / "lots.csv")
uci["t"] = uci.ts.dt.hour + uci.ts.dt.minute / 60
uci["we"] = uci.ts.dt.dayofweek >= 5
df["t"] = df.slot_ts.dt.hour + df.slot_ts.dt.minute / 60
df["we"] = df.is_weekend == 1


def pct(ax):
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))


def hours(ax, lo, hi):
    ax.set_xticks(range(lo, hi + 1, 2))
    ax.set_xticklabels([f"{h:02d}:00" for h in range(lo, hi + 1, 2)])


# Fig 1: what we learned from Birmingham
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
for ax, we, title in zip(axes, [False, True], ["Weekdays", "Weekends"]):
    p = uci[uci.we == we].groupby(["lot_type", "t"]).rate.mean().unstack(0)
    for t in TYPES:
        ax.plot(p.index, p[t], color=COLOR[t], lw=2, label=LABEL[t])
        ax.text(p.index[-1] + 0.15, p[t].iloc[-1], LABEL[t], color=INK2, va="center", fontsize=9)
    ax.set_title(title, loc="left"); hours(ax, 8, 16); ax.set_xlim(8, 18.6); pct(ax); ax.set_ylim(0, 1)
axes[0].set_ylabel("Average occupancy")
axes[0].legend(loc="upper left", fontsize=9)
fig.suptitle("Three occupancy patterns found in the Birmingham car parks (K-Means, k = 3)",
             x=0.01, ha="left", color=INK, fontsize=12)
fig.tight_layout(); fig.savefig(FIG / "fig1_uci_pattern_types.png", dpi=180); plt.close(fig)

# Fig 2: does the simulated Toronto data keep the learned shape? (08:00-16:30 only)
fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
oct_nov = df[df.month.isin([10, 11]) & df.t.between(8, 16.5) & (df.is_holiday == 0)]
for ax, t in zip(axes, TYPES):
    for we, ls in [(False, "-"), (True, "--")]:
        u = uci[(uci.lot_type == t) & (uci.we == we) & (uci.ts.dt.month < 12)].groupby("t").rate.mean()
        s = oct_nov[(oct_nov.lot_type == t) & (oct_nov.we == we)].groupby("t").occupancy_rate.mean()
        tag = "weekend" if we else "weekday"
        ax.plot(u.index, u, color="#8a8984", lw=2, ls=ls, label=f"Birmingham {tag}")
        ax.plot(s.index, s, color=COLOR[t], lw=2, ls=ls, label=f"Toronto simulated {tag}")
    ax.set_title(LABEL[t], loc="left"); hours(ax, 8, 16); pct(ax); ax.set_ylim(0, 1)
axes[0].set_ylabel("Average occupancy (Oct-Nov)")
from matplotlib.lines import Line2D
handles = [Line2D([], [], color="#8a8984", lw=2, label="Birmingham (real)"),
           Line2D([], [], color=INK2, lw=0, label="")] +           [Line2D([], [], color=COLOR[t], lw=2, label=f"Toronto simulated: {LABEL[t]}") for t in TYPES] +           [Line2D([], [], color=INK2, lw=2, ls="-", label="Weekday"),
           Line2D([], [], color=INK2, lw=2, ls="--", label="Weekend")]
handles.pop(1)
fig.legend(handles=handles, loc="lower center", ncol=6, fontsize=8.5, bbox_to_anchor=(0.5, -0.01))
fig.suptitle("Simulated Toronto lots keep the daily shape learned from Birmingham",
             x=0.01, ha="left", color=INK, fontsize=12)
fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig(FIG / "fig2_uci_vs_simulated.png", dpi=180); plt.close(fig)

# Fig 3: where the 30 Green P lots are
fig, ax = plt.subplots(figsize=(7.5, 5.5))
for t in TYPES:
    g = lots[lots.lot_type == t]
    ax.scatter(g.lng, g.lat, s=np.clip(g.capacity / 4, 30, 400), color=COLOR[t], alpha=0.85,
               edgecolor="white", linewidth=2, label=LABEL[t], zorder=3)
for name, (la, lo) in {"Financial core\n(King & Bay)": (43.6487, -79.3817),
                       "Rogers Centre": (43.6414, -79.3894), "Scotiabank Arena": (43.6435, -79.3791)}.items():
    ax.scatter(lo, la, marker="x", color=INK, s=50, zorder=4)
    ax.annotate(name, (lo, la), xytext=(-8, -16), textcoords="offset points", fontsize=8, color=INK2, ha="right")
ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude"); ax.set_aspect(1 / np.cos(np.radians(43.7)))
lg = ax.legend(loc="upper left", fontsize=9, title="Lot type (marker size = capacity)", title_fontsize=8)
for h in lg.legend_handles:
    h.set_sizes([60])
ax.set_title("The 30 Green P lots in the sample", loc="left", fontsize=12)
fig.tight_layout(); fig.savefig(FIG / "fig3_toronto_lots_map.png", dpi=180); plt.close(fig)

# Fig 4: the pricing problem - weekday x hour heatmap for commuter lots
c = df[df.lot_type == "commuter"].groupby(["day_of_week", "hour"]).occupancy_rate.mean().unstack()
fig, ax = plt.subplots(figsize=(10, 3.4))
im = ax.imshow(c.values, aspect="auto", cmap="Blues", vmin=0, vmax=1)
ax.set_yticks(range(7)); ax.set_yticklabels(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
ax.set_xticks(range(len(c.columns))); ax.set_xticklabels([f"{h:02d}" for h in c.columns])
ax.set_xlabel("Hour of day"); ax.grid(False)
for i in range(c.shape[0]):
    for j in range(c.shape[1]):
        v = c.values[i, j]
        ax.text(j, i, f"{v:.0%}", ha="center", va="center", fontsize=7, color="white" if v > 0.6 else INK)
cb = fig.colorbar(im, ax=ax, fraction=0.025); cb.ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
ax.set_title("Commuter lots: full on weekday middays, mostly empty evenings and weekends", loc="left", fontsize=12)
fig.tight_layout(); fig.savefig(FIG / "fig4_commuter_heatmap.png", dpi=180); plt.close(fig)

# Fig 5: event effect - lot closest to Rogers Centre, game day vs normal day, same weekday
near = lots.sort_values("dist_rogers_km").iloc[0]
d = df[df.lot_id == near.lot_id]
game = d[(d.event_league == "MLB") & d.hours_to_event.notna()].date.unique()
gdays = d[d.date.isin(game)]
gw = gdays.date.dt.dayofweek.mode()[0]
normal = d[~d.date.isin(d[d.event_nearby == 1].date.unique()) & (d.day_of_week == gw)
           & d.month.between(4, 9) & (d.is_holiday == 0)]
gday = gdays[gdays.day_of_week == gw]
fig, ax = plt.subplots(figsize=(8, 3.6))
a = normal.groupby("t").occupancy_rate.mean(); b = gday.groupby("t").occupancy_rate.mean()
ax.plot(a.index, a, color="#8a8984", lw=2, label="No game nearby")
ax.plot(b.index, b, color=COLOR[near.lot_type], lw=2, label="Blue Jays home game")
ax.legend(loc="upper right", fontsize=9); pct(ax); ax.set_ylim(0, 1); hours(ax, 7, 22)
ax.set_title(f"Game days fill the evening: {near.address} ({near.dist_rogers_km:.1f} km from Rogers Centre), "
             f"{['Mon','Tue','Wed','Thu','Fri','Sat','Sun'][gw]}s Apr-Sep", loc="left", fontsize=10)
fig.tight_layout(); fig.savefig(FIG / "fig5_event_effect.png", dpi=180); plt.close(fig)

# ---------------------------------------------------------- validation table
rows = []
for t in TYPES:
    u = uci[uci.lot_type == t]
    s = oct_nov[oct_nov.lot_type == t]
    def lag1(x, col, key, ts):
        x = x.sort_values([key, ts])
        return x.groupby([key, x[ts].dt.date])[col].apply(lambda v: v.autocorr(1)).mean()
    rows.append({"lot_type": t,
                 "uci_mean": u.rate.mean(), "sim_mean": s.occupancy_rate.mean(),
                 "uci_weekday_weekend_ratio": u[~u.we].rate.mean() / u[u.we].rate.mean(),
                 "sim_weekday_weekend_ratio": s[~s.we].occupancy_rate.mean() / s[s.we].occupancy_rate.mean(),
                 "uci_peak_hour": u.groupby(u.ts.dt.hour).rate.mean().idxmax(),
                 "sim_peak_hour": s.groupby("hour").occupancy_rate.mean().idxmax(),
                 "uci_day_to_day_sd": u.groupby([u.lot, u.ts.dt.date]).rate.mean().groupby(level=0).std().mean(),
                 "sim_day_to_day_sd": s.groupby(["lot_id", "date"]).occupancy_rate.mean().groupby(level=0).std().mean(),
                 })
val = pd.DataFrame(rows).round(3)

# seasonal-naive reference: same slot last week, test period
test = df[(df.split == "test") & df.occ_rate_lag_7d.notna()]
naive = (test.occupancy_rate - test.occ_rate_lag_7d).abs().mean()
val.to_csv(DATA / "validation_summary.csv", index=False)
print(val.T.to_string())
print(f"\nSeasonal naive (same slot last week) test MAE: {naive:.4f} ({naive*100:.1f} pct points)")
peak = df[df.hour.between(10, 15)]
print("Share of peak slots >= 85% full:", peak.groupby("lot_type").occupancy_rate.apply(lambda s: (s >= .85).mean()).round(3).to_dict())
print("Share of off-peak slots < 30% full:", df[~df.hour.between(10, 15)].groupby("lot_type").occupancy_rate.apply(lambda s: (s < .3).mean()).round(3).to_dict())
print("Event rows:", int(df.event_nearby.sum()), "| lot near Rogers:", near.lot_id, near.address)
