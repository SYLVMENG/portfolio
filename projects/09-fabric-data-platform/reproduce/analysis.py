"""Delivery-holiday risk and daily demand model: analysis behind the README.

Rebuilds the Silver table outside Fabric, adds the order-level holiday check
and the seasonal view, re-runs the demand model, and saves the figures.
Run:  python analysis.py   (needs pandas, scikit-learn, matplotlib; downloads public data)
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

DATA = "https://raw.githubusercontent.com/ymanalytics/omis-class-data/main/"
NW = "https://raw.githubusercontent.com/graphql-compose/graphql-compose-examples/master/examples/northwind/data/csv/"
FIG = Path(__file__).resolve().parent.parent / "figures"
FIG.mkdir(exist_ok=True)
ACCENT, SLATE, RED, INK = "#0d7a6b", "#8a9a9e", "#b4473b", "#1d2426"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": SLATE, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK})


def load_northwind():
    customers = pd.read_csv(NW + "customers.csv")
    orders = pd.read_csv(NW + "orders.csv", na_values="NULL")
    holidays = pd.read_csv(DATA + "PublicHolidays.csv", parse_dates=["date"])
    customers["country"] = customers["country"].replace({"USA": "United States", "UK": "United Kingdom"})
    for col in ["orderDate", "requiredDate", "shippedDate"]:
        orders[col] = pd.to_datetime(orders[col].str[:10], errors="coerce")
    orders = orders.merge(customers[["customerID", "country"]], on="customerID")
    return customers, orders, holidays


def holiday_risk():
    customers, orders, holidays = load_northwind()
    # Silver table: one row per customer with OrderCount and the country's HolidayCount
    hc = holidays.groupby("countryOrRegion").size().rename("HolidayCount")
    oc = orders.groupby("customerID").size().rename("OrderCount")
    silver = customers.join(oc, on="customerID").join(hc, on="country")
    by_country = silver.groupby("country").agg(Holidays=("HolidayCount", "max"), Orders=("OrderCount", "sum"))
    by_country["Exposure"] = by_country["Holidays"] * by_country["Orders"]
    by_country = by_country.sort_values("Exposure", ascending=False)
    print(by_country.to_string(), "\n")
    print("Wrong agent measure, SUM(HolidayCount):",
          silver.groupby("country")["HolidayCount"].sum().sort_values(ascending=False).head(4).to_dict(), "\n")

    # Order-level check: 1997 orders whose required delivery date is a public holiday at destination
    hol = set(zip(holidays["countryOrRegion"], holidays["date"]))
    o97 = orders[orders["requiredDate"].dt.year == 1997].copy()
    o97["due_on_holiday"] = [(c, d) in hol for c, d in zip(o97["country"], o97["requiredDate"])]
    print(f"1997 orders due on a destination holiday: {o97['due_on_holiday'].sum()} of {len(o97)}"
          f" ({o97['due_on_holiday'].mean():.1%})")
    print(o97.groupby("country")["due_on_holiday"].sum().loc[lambda s: s > 0].sort_values(ascending=False).to_dict(), "\n")

    # Seasonality: weekday holidays across ship-to countries vs order volume, 1997
    ship_to = set(customers["country"])
    wd = holidays[holidays["countryOrRegion"].isin(ship_to) & (holidays["date"].dt.dayofweek < 5)]
    hol_m = wd.groupby(wd["date"].dt.month).size().reindex(range(1, 13), fill_value=0)
    ord_m = orders[orders["orderDate"].dt.year == 1997].groupby(orders["orderDate"].dt.month).size()
    print("Weekday holidays by month:", hol_m.to_dict())
    print("Orders by month 1997:", ord_m.to_dict(), "\n")

    # Figure 1: exposure ranking
    top = by_country.dropna().head(10)[::-1]
    fig, ax = plt.subplots(figsize=(7, 4))
    colors = [ACCENT if i >= len(top) - 3 else SLATE for i in range(len(top))]
    ax.barh(top.index, top["Exposure"], color=colors)
    for y, (v, h, o) in enumerate(zip(top["Exposure"], top["Holidays"], top["Orders"])):
        ax.text(v + 15, y, f"{v:,.0f}  ({h:.0f} holidays × {o:.0f} orders)", va="center", fontsize=8.5, color=INK)
    ax.set_xlim(0, top["Exposure"].max() * 1.55)
    ax.set_xlabel("Holiday exposure = public holidays in 1997 × orders")
    ax.set_title("Where holidays hit the most order volume (top 10 of 20 countries with holiday data)", loc="left", fontsize=10)
    fig.tight_layout(); fig.savefig(FIG / "holiday_exposure.png", dpi=200); plt.close(fig)

    # Figure 2: holidays vs orders by month
    months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    fig, ax1 = plt.subplots(figsize=(7, 3.6))
    ax1.bar(months, hol_m.values, color=[RED if v >= 30 else SLATE for v in hol_m.values])
    ax1.set_ylabel("Weekday public holidays\n(all ship-to countries)")
    ax2 = ax1.twinx(); ax2.plot(months, ord_m.values, color=ACCENT, marker="o"); ax2.set_ylabel("Orders placed", color=ACCENT)
    ax2.spines["top"].set_visible(False); ax2.set_ylim(0, ord_m.max() * 1.2)
    ax1.set_title("1997: December brings the most orders and the most weekday closures", loc="left", fontsize=10)
    fig.tight_layout(); fig.savefig(FIG / "holidays_vs_orders_by_month.png", dpi=200); plt.close(fig)


def demand_model():
    df = pd.read_csv(DATA + "bike-share-train.csv").drop(columns="instant")
    X, y = df.drop(columns=["date", "cnt"]), df["cnt"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=41)
    lin = LinearRegression().fit(X_tr, y_tr)
    rf = RandomForestRegressor(300, random_state=0).fit(X_tr, y_tr)
    p_lin, p_rf = lin.predict(X_te), rf.predict(X_te)
    print(f"Demand: linear r2 {r2_score(y_te, p_lin):.3f} MAE {mean_absolute_error(y_te, p_lin):,.0f} | "
          f"forest r2 {r2_score(y_te, p_rf):.3f} MAE {mean_absolute_error(y_te, p_rf):,.0f} | mean {y_te.mean():,.0f}/day")
    imp = permutation_importance(rf, X_te, y_te, n_repeats=20, random_state=0, scoring="r2")
    imp = pd.Series(imp.importances_mean, index=X.columns).sort_values()
    print("Permutation importance (drop in r2):", imp[::-1].round(3).to_dict())

    names = {"yr": "year (growth)", "atemp": "feels-like temp", "temp": "temperature", "hum": "humidity",
             "weathersit": "weather situation", "season": "season", "mnth": "month",
             "windspeed": "wind speed", "weekday": "day of week"}
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    ax = axes[0]
    ax.scatter(y_te, p_rf, s=12, color=ACCENT, alpha=.7)
    lim = [0, max(y_te.max(), p_rf.max()) * 1.05]; ax.plot(lim, lim, color=SLATE, lw=1, ls="--")
    ax.set_xlim(lim); ax.set_ylim(lim); ax.set_xlabel("Actual rentals per day"); ax.set_ylabel("Predicted")
    ax.set_title(f"122 held-out days: R² {r2_score(y_te, p_rf):.2f}, MAE {mean_absolute_error(y_te, p_rf):,.0f}", loc="left", fontsize=10)
    ax = axes[1]
    ax.barh([names.get(i, i) for i in imp.index], imp.values, color=SLATE)
    ax.set_xlabel("Drop in R² when shuffled"); ax.set_title("What drives daily demand", loc="left", fontsize=10)
    fig.tight_layout(); fig.savefig(FIG / "demand_model.png", dpi=200); plt.close(fig)


if __name__ == "__main__":
    holiday_risk()
    demand_model()
