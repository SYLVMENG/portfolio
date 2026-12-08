"""
Problem 8 - Cost to Serve: data generator.

Extends the starter extract to the scale in Parameters.csv while keeping each
given file's columns, layout and date format intact, and creates the fourth
source system (returns) in its own layout.

Usage:  python generate_case8_data.py <starter_dir> <output_dir> [seed]
        (starter_dir holds the original *_Extract.csv files from Canvas)

Every value below is a modelling choice the README leaves to the team.
Change it here, re-run, and log the change on the Build Notes sheet.
"""
import sys, os, math
import numpy as np
import pandas as pd

STARTER = sys.argv[1]
OUT = sys.argv[2]
SEED = int(sys.argv[3]) if len(sys.argv) > 3 else 11   # seed 11 = delivered dataset
rng = np.random.default_rng(SEED)

# ---------------------------------------------------------------- parameters
YEAR = 2026
UNITS_PER_PALLET = 90          # sample is consistent with any value 85-94
FAMILIES = ["Bakery", "Dairy", "Produce", "Frozen"]
LIST_PRICE = {"Bakery": 11.90, "Dairy": 8.50, "Produce": 9.00, "Frozen": 13.00}  # from sample
MONTH_SEASONALITY = [0.95, 0.95, 0.98, 1.00, 1.03, 1.06, 1.08, 1.06, 1.00, 1.00, 1.02, 1.10]
ZONE_MIX = {"A": 0.45, "B": 0.35, "C": 0.20}
REGION_MIX = {"East": 0.40, "Central": 0.30, "West": 0.30}
DROP_SKIP_PROB = 0.07          # a scheduled delivery day with no order
FRAG_SIGMA = 0.55             # spread of the ordering-fragmentation factor (lognormal)
MIN_UNITS_PER_DROP = 10       # average drop floor
GM_SIZE_SLOPE = 0.025         # margin points given up per doubling of volume (volume pricing)

# Customers per channel in the final file (sample's 5 included)
CHANNEL_COUNT = {"Independent": 55, "Foodservice": 40, "Grocery": 30, "Online": 25}

# Channel behaviour.
#   gm           gross margin % (mean, sd, lo, hi); lowered by GM_SIZE_SLOPE per doubling of volume
#   wvol         units per week (lognormal median, sigma, lo, hi) = customer size
#   natural_drop units per drop a well-run account of this channel would take
#   max_days     most delivery days per week the channel gets
#   delivery days per week = wvol / (natural_drop x fragmentation), so size and ordering pattern
#   are separate draws: a large account can still order in many small drops and lose money.
#   multi        P(a delivery carries 2+ orders, one per product family) -> shared drop cost
#   svc          service events per delivery (lognormal median, sigma), drawn independently of margin
#   ret          P(an order is returned against), drawn independently of margin
#   mix          product family weights (Bakery, Dairy, Produce, Frozen); wk = weekdays it can receive on
CHANNEL = {
    "Independent": dict(gm=(0.30, 0.06, 0.16, 0.42), wvol=(45, 0.60, 12, 300), natural_drop=22, max_days=4,
                        multi=0.15, svc=(0.15, 0.8), ret=0.045,
                        mix=[0.45, 0.30, 0.15, 0.10], wk=[0, 1, 2, 3, 4, 5]),
    "Foodservice": dict(gm=(0.20, 0.05, 0.11, 0.32), wvol=(220, 0.70, 40, 1200), natural_drop=70, max_days=6,
                        multi=0.35, svc=(0.18, 0.8), ret=0.06,
                        mix=[0.15, 0.25, 0.35, 0.25], wk=[0, 1, 2, 3, 4, 5]),
    "Grocery":     dict(gm=(0.14, 0.035, 0.08, 0.22), wvol=(520, 0.50, 150, 2000), natural_drop=200, max_days=6,
                        multi=0.40, svc=(0.08, 0.8), ret=0.05,
                        mix=[0.20, 0.35, 0.25, 0.20], wk=[0, 1, 2, 3, 4, 5]),
    "Online":      dict(gm=(0.23, 0.05, 0.13, 0.34), wvol=(60, 0.50, 15, 250), natural_drop=55, max_days=2,
                        multi=0.20, svc=(0.04, 0.6), ret=0.035,
                        mix=[0.30, 0.30, 0.20, 0.20], wk=[0, 1, 2, 3, 4]),
}

# The five sample customers: behaviour chosen to be consistent with their sample rows
SAMPLE_PROFILE = {
    "CUS-101": dict(gm=0.40, units=16, sigma=0.25, wkdays=[0, 3], multi=0.05, svc=0.15, ret=0.05,
                    mix=[0.85, 0.15, 0.0, 0.0]),
    "CUS-102": dict(gm=0.15, units=330, sigma=0.20, wkdays=[0, 3], multi=0.30, svc=0.03, ret=0.04,
                    mix=[0.10, 0.70, 0.15, 0.05]),
    "CUS-103": dict(gm=0.30, units=58, sigma=0.25, wkdays=[0, 3], multi=0.10, svc=0.08, ret=0.05,
                    mix=[0.15, 0.15, 0.70, 0.0]),
    "CUS-104": dict(gm=0.30, units=90, sigma=0.30, wkdays=[2, 4], multi=0.25, svc=0.22, ret=0.07,
                    mix=[0.05, 0.15, 0.20, 0.60]),
    "CUS-105": dict(gm=0.20, units=400, sigma=0.20, wkdays=[1, 4], multi=0.35, svc=0.02, ret=0.03,
                    mix=[0.10, 0.60, 0.20, 0.10]),
}

SVC_TYPES = {  # share, mean minutes, sd, min, max
    "order amendment":  (0.40, 30, 10, 10, 60),
    "delivery dispute": (0.30, 50, 15, 20, 120),
    "credit query":     (0.30, 25, 8, 10, 60),
}
RETURN_REASONS = {"DAMAGED": 0.30, "SHORT DATED": 0.25, "QUALITY": 0.20, "WRONG ITEM": 0.15, "OVER ORDER": 0.10}
RETURN_RATES = [  # new rate-card rows for the returns system (CAD per return, banded on units returned)
    ("Returns", "All", 0, 9, 18.00, "CAD per return, banded on units returned"),
    ("Returns", "All", 10, 49, 29.00, "CAD per return, banded on units returned"),
    ("Returns", "All", 50, 9999, 46.00, "CAD per return, banded on units returned"),
]
DROP_NOTES = ["tail lift", "after hours", "rear access", "signed by kitchen"]

# Statutory holidays (Ontario, 2026): no deliveries
HOLIDAYS = pd.to_datetime([f"{YEAR}-01-01", f"{YEAR}-02-16", f"{YEAR}-04-03", f"{YEAR}-05-18",
                           f"{YEAR}-07-01", f"{YEAR}-08-03", f"{YEAR}-09-07", f"{YEAR}-10-12",
                           f"{YEAR}-12-25", f"{YEAR}-12-26"])

NAME_PREFIX = ["Maple", "Harbour", "Lakeshore", "Pinecrest", "Oakridge", "Westbrook", "Elmwood",
               "Stonebridge", "Cedarview", "Brightwater", "Hillcrest", "Fairview", "Kingsway",
               "Riverside", "Meadowbank", "Silverlake", "Greystone", "Ashford", "Willowdale", "Beacon",
               "Highland", "Ironwood", "Copperfield", "Granite", "Redwood", "Bluewater", "Sunridge",
               "Foxhollow", "Thornbury", "Wildflower", "Juniper", "Lantern", "Orchard", "Millbrook",
               "Northgate", "Eastview", "Southport", "Clearwater", "Goldfield", "Kestrel", "Larkspur",
               "Moonstone", "Parkside", "Queensway", "Rosewood", "Sterling", "Timberline", "Valleyview",
               "Bramble", "Driftwood", "Evergreen", "Glenhaven", "Hawthorn", "Linden", "Marigold",
               "Northwind", "Pebblebrook", "Saltmarsh", "Tamarack", "Upland", "Wrenfield", "Alder"]
NAME_SUFFIX = {
    "Independent": ["Cafe", "Deli", "Bistro", "Bakehouse", "Coffee House", "Diner", "Kitchen", "Eatery"],
    "Foodservice": ["Hospitality", "Catering", "Dining Group", "Hotels", "Food Services", "Banquets"],
    "Grocery":     ["Grocers", "Markets", "Fresh Market", "Food Mart", "Foods", "Supermarket"],
    "Online":      ["Pantry", "Provisions", "Lunch Co", "Snack Bar", "Juice Bar", "Office Kitchen"],
}

# ---------------------------------------------------------------- read starter
o_s = pd.read_csv(f"{STARTER}/Orders_Extract.csv", dtype=str)
d_s = pd.read_csv(f"{STARTER}/Delivery_Events_Extract.csv", dtype=str, keep_default_na=False)
s_s = pd.read_csv(f"{STARTER}/Service_Events_Extract.csv", dtype=str)
c_s = pd.read_csv(f"{STARTER}/Customer_Master_Extract.csv", dtype=str)
r_s = pd.read_csv(f"{STARTER}/Rate_Cards_Extract.csv", dtype=str)


def pick(d):
    k = list(d.keys()); p = np.array(list(d.values()), float)
    return k[rng.choice(len(k), p=p / p.sum())]


def trunc_normal(mu, sd, lo, hi):
    while True:
        x = rng.normal(mu, sd)
        if lo <= x <= hi:
            return x


# ---------------------------------------------------------------- customers
used_names = set(c_s.CustomerName)
rows, truth = [], []
for _, r in c_s.iterrows():
    p = SAMPLE_PROFILE[r.CustomerID]
    rows.append(r.to_dict())
    truth.append(dict(CustomerID=r.CustomerID, Channel=r.Channel, gm=p["gm"], units=p["units"],
                      sigma=p["sigma"], wkdays=p["wkdays"], multi=p["multi"], svc=p["svc"],
                      ret=p["ret"], mix=p["mix"], price_factor=1.0, sample=True))

need = dict(CHANNEL_COUNT)
for ch in c_s.Channel:
    need[ch] -= 1
new = [ch for ch, n in need.items() for _ in range(n)]
rng.shuffle(new)
next_id = 106
for ch in new:
    cp = CHANNEL[ch]
    while True:
        name = f"{rng.choice(NAME_PREFIX)} {rng.choice(NAME_SUFFIX[ch])}"
        if name not in used_names:
            used_names.add(name); break
    cid = f"CUS-{next_id}"; next_id += 1
    rows.append(dict(CustomerID=cid, CustomerName=name, Channel=ch,
                     Region=pick(REGION_MIX), DeliveryZone=pick(ZONE_MIX)))
    med, sig, lo, hi = cp["wvol"]
    wvol = float(np.clip(np.exp(rng.normal(math.log(med), sig)), lo, hi))
    frag = float(np.exp(rng.normal(0, FRAG_SIGMA)))            # <1 = orders in more, smaller drops than needed
    k = int(np.clip(round(wvol / (cp["natural_drop"] * frag)), 1, cp["max_days"]))
    k = min(k, max(1, int(wvol // MIN_UNITS_PER_DROP)))          # average drop of at least 10 units
    wkdays = sorted(rng.choice(cp["wk"], size=k, replace=False).tolist())
    units = wvol / k
    truth.append(dict(CustomerID=cid, Channel=ch,
                      gm=round(trunc_normal(cp["gm"][0] - GM_SIZE_SLOPE * math.log2(wvol / med),
                                            *cp["gm"][1:]), 3),
                      units=units, sigma=float(rng.uniform(0.18, 0.35)), wkdays=wkdays,
                      multi=float(np.clip(rng.normal(cp["multi"], 0.08), 0.0, 0.7)),
                      svc=float(np.exp(rng.normal(math.log(cp["svc"][0]), cp["svc"][1]))),
                      ret=float(rng.beta(2, 2 / cp["ret"] - 2)),
                      mix=rng.dirichlet(np.array(cp["mix"]) * 6 + 0.05).tolist(),
                      price_factor=float(rng.uniform(0.97, 1.04)), sample=False))
# Planted anchors: two large accounts that order in many small, split drops to a far zone.
# Deliberate, so the data contains the large-loss customer the research says only a big account can be.
ANCHORS = [
    dict(Channel="Grocery", Region="Central", DeliveryZone="C", gm=0.115, units=125, wkdays=[0, 1, 2, 3, 4, 5],
         multi=0.80, svc=0.18, ret=0.07, mix=[0.25, 0.35, 0.25, 0.15]),
    dict(Channel="Foodservice", Region="West", DeliveryZone="C", gm=0.19, units=42, wkdays=[0, 1, 2, 3, 4, 5],
         multi=0.70, svc=0.35, ret=0.08, mix=[0.15, 0.25, 0.35, 0.25]),
]
for a in ANCHORS:
    j = next(i for i, t in enumerate(truth) if not t["sample"] and t["Channel"] == a["Channel"]
             and not t.get("anchor"))
    rows[j].update(Region=a["Region"], DeliveryZone=a["DeliveryZone"])
    truth[j].update(gm=a["gm"], units=a["units"], wkdays=a["wkdays"], multi=a["multi"], svc=a["svc"],
                    ret=a["ret"], mix=a["mix"], sigma=0.25, anchor=True)
cust = pd.DataFrame(rows)
truth = pd.DataFrame(truth)
truth["anchor"] = truth["anchor"].eq(True) if "anchor" in truth else False

# ---------------------------------------------------------------- orders + drops
days = pd.date_range(f"{YEAR}-01-01", f"{YEAR}-12-31", freq="D")
days = days[(days.weekday < 6) & (~days.isin(HOLIDAYS))]
orders, drops = [], []
zone_of = dict(zip(cust.CustomerID, cust.DeliveryZone))
for t in truth.itertuples():
    mix = np.array(t.mix) / np.sum(t.mix)
    for day in days[days.weekday.isin(t.wkdays)]:
        if rng.random() < DROP_SKIP_PROB:
            continue
        drop_units = max(1, int(round(t.units * MONTH_SEASONALITY[day.month - 1] *
                                      np.exp(rng.normal(-t.sigma ** 2 / 2, t.sigma)))))
        n_orders = 1
        if rng.random() < t.multi and drop_units >= 4:
            n_orders = 2 if rng.random() < 0.8 else 3
        fams = rng.choice(FAMILIES, size=min(n_orders, int((mix > 0).sum())), replace=False, p=mix)
        split = rng.dirichlet(np.ones(len(fams)) * 3) if len(fams) > 1 else np.array([1.0])
        u = np.maximum(1, np.round(split * drop_units)).astype(int)
        for f, uu in zip(fams, u):
            price = round(LIST_PRICE[f] * t.price_factor, 2)
            rev = round(uu * price, 2)
            cogs = round(rev * (1 - t.gm) * (1 + rng.normal(0, 0.002)), 2)
            orders.append(dict(CustomerID=t.CustomerID, date=day, ProductFamily=f, Units=int(uu),
                               Revenue=rev, CostOfGoods=cogs))
        drops.append(dict(Cust=t.CustomerID, date=day, units=int(u.sum())))

orders = pd.DataFrame(orders)
drops = pd.DataFrame(drops)

# put the sample rows back verbatim: drop generated rows on the sample dates for those customers
o_s_dates = pd.to_datetime(o_s.OrderDate)
key = set(zip(o_s.CustomerID, o_s_dates))
orders = orders[[k not in key for k in zip(orders.CustomerID, orders.date)]]
drops = drops[[k not in key for k in zip(drops.Cust, drops.date)]]
orders = orders.sort_values(["date", "CustomerID", "ProductFamily"]).reset_index(drop=True)
orders["OrderID"] = [f"ORD-{40017 + i}" for i in range(len(orders))]
orders["OrderDate"] = orders.date.dt.strftime("%Y-%m-%d")
for c in ["Revenue", "CostOfGoods"]:
    orders[c] = orders[c].map(lambda x: f"{x:.2f}")
orders["Units"] = orders.Units.astype(str)
o_cols = ["OrderID", "CustomerID", "OrderDate", "ProductFamily", "Units", "Revenue", "CostOfGoods"]
orders_out = pd.concat([o_s[o_cols], orders[o_cols]], ignore_index=True)
orders_out["_d"] = pd.to_datetime(orders_out.OrderDate)
orders_out = orders_out.sort_values(["_d", "OrderID"]).drop(columns="_d")

drops = drops.sort_values(["date", "Cust"]).reset_index(drop=True)
drops["Drop Ref"] = [f"DRP-{8807 + i}" for i in range(len(drops))]
drops["Drop Date"] = drops.date.dt.strftime("%d/%m/%Y")
drops["Pallets"] = drops.units.map(lambda x: str(math.ceil(x / UNITS_PER_PALLET)))
def note(units):
    if rng.random() < 0.06 and units % UNITS_PER_PALLET and (units % UNITS_PER_PALLET) < 0.7 * UNITS_PER_PALLET:
        return "part pallet"
    if rng.random() < 0.03:
        return str(rng.choice(DROP_NOTES))
    return ""
drops["Notes"] = drops.units.map(note)
d_cols = ["Drop Ref", "Cust", "Drop Date", "Pallets", "Notes"]
deliv_out = pd.concat([d_s[d_cols], drops[d_cols]], ignore_index=True)
deliv_out["_d"] = pd.to_datetime(deliv_out["Drop Date"], format="%d/%m/%Y")
deliv_out = deliv_out.sort_values(["_d", "Drop Ref"]).drop(columns="_d")

# ---------------------------------------------------------------- service events
all_drops = deliv_out.assign(date=pd.to_datetime(deliv_out["Drop Date"], format="%d/%m/%Y"))
svc = []
types = list(SVC_TYPES); shares = np.array([SVC_TYPES[k][0] for k in types])
for t in truth.itertuples():
    dd = all_drops[all_drops.Cust == t.CustomerID].date.values
    n = rng.poisson(t.svc * len(dd))
    for _ in range(n):
        ty = types[rng.choice(len(types), p=shares)]
        _, mu, sd, lo, hi = SVC_TYPES[ty]
        mins = int(5 * round(trunc_normal(mu, sd, lo, hi) / 5))
        day = pd.Timestamp(rng.choice(dd)) + pd.Timedelta(days=int(rng.integers(0, 4)))
        if day.weekday() == 6:
            day += pd.Timedelta(days=1)
        if day.year > YEAR:
            day = pd.Timestamp(f"{YEAR}-12-31")
        svc.append(dict(customer_code=t.CustomerID, date=day, event_type=ty, minutes=mins))
svc = pd.DataFrame(svc)
s_dates = set(zip(s_s.customer_code, pd.to_datetime(s_s.event_date, format="%b %d %Y")))
svc = svc[[k not in s_dates for k in zip(svc.customer_code, svc.date)]]
svc = svc.sort_values(["date", "customer_code"]).reset_index(drop=True)
svc["event_id"] = [f"SVC-{5505 + i}" for i in range(len(svc))]
svc["event_date"] = svc.date.dt.strftime("%b %d %Y")
svc["minutes"] = svc.minutes.astype(str)
s_cols = ["event_id", "customer_code", "event_date", "event_type", "minutes"]
svc_out = pd.concat([s_s[s_cols], svc[s_cols]], ignore_index=True)
svc_out["_d"] = pd.to_datetime(svc_out.event_date, format="%b %d %Y")
svc_out = svc_out.sort_values(["_d", "event_id"]).drop(columns="_d")

# ---------------------------------------------------------------- returns (new 4th source, own layout)
ret = []
ret_p = dict(zip(truth.CustomerID, truth.ret))
od = orders_out.assign(date=pd.to_datetime(orders_out.OrderDate), Units=orders_out.Units.astype(int))
for r in od.itertuples():
    if rng.random() < ret_p[r.CustomerID]:
        u = max(1, int(round(r.Units * rng.uniform(0.03, 0.25))))
        day = r.date + pd.Timedelta(days=int(rng.integers(1, 6)))
        if day.weekday() == 6:
            day += pd.Timedelta(days=1)
        if day.year > YEAR:
            continue
        ret.append(dict(ORDER_REF=r.OrderID, CUST_NO=r.CustomerID, date=day, UNITS_RET=u,
                        REASON=pick(RETURN_REASONS)))
ret = pd.DataFrame(ret).sort_values(["date", "ORDER_REF"]).reset_index(drop=True)
ret["RMA_NO"] = [f"RMA-{60001 + i}" for i in range(len(ret))]
ret["RETURN_DT"] = ret.date.dt.strftime("%Y%m%d")
ret_out = ret[["RMA_NO", "ORDER_REF", "CUST_NO", "RETURN_DT", "UNITS_RET", "REASON"]]

# ---------------------------------------------------------------- rate cards
rates_out = pd.concat([r_s, pd.DataFrame(
    [[a, b, str(c), str(d), f"{e:.2f}", f] for a, b, c, d, e, f in RETURN_RATES],
    columns=r_s.columns)], ignore_index=True)

# ---------------------------------------------------------------- write
os.makedirs(OUT, exist_ok=True)
kw = dict(index=False, lineterminator="\n")
cust.to_csv(f"{OUT}/Customer_Master.csv", **kw)
orders_out.to_csv(f"{OUT}/Orders.csv", **kw)
deliv_out.to_csv(f"{OUT}/Delivery_Events.csv", **kw)
svc_out.to_csv(f"{OUT}/Service_Events.csv", **kw)
ret_out.to_csv(f"{OUT}/Returns_Log.csv", **kw)
rates_out.to_csv(f"{OUT}/Rate_Cards.csv", **kw)
with open(f"{STARTER}/Parameters.csv") as fi, open(f"{OUT}/Parameters.csv", "w") as fo:
    fo.write(fi.read())
truth.to_csv(f"{OUT}/../_generator/_truth_customer_profiles.csv", **kw)
print(f"customers {len(cust)}, orders {len(orders_out)}, drops {len(deliv_out)}, "
      f"service events {len(svc_out)}, returns {len(ret_out)}, seed {SEED}")
