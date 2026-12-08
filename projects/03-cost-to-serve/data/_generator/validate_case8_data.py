"""
Reference check of the generated data against the Problem 8 data rule.
Not the deliverable model: the team rebuilds this logic in Power Query + Excel.
Usage: python validate_case8_data.py <data_dir>
"""
import sys, math
import numpy as np
import pandas as pd

D = sys.argv[1]
UPP = 90
SVC_RATE = 1.15

c = pd.read_csv(f"{D}/Customer_Master.csv")
o = pd.read_csv(f"{D}/Orders.csv")
dl = pd.read_csv(f"{D}/Delivery_Events.csv", keep_default_na=False)
s = pd.read_csv(f"{D}/Service_Events.csv")
rt = pd.read_csv(f"{D}/Returns_Log.csv")
rc = pd.read_csv(f"{D}/Rate_Cards.csv")
par = pd.read_csv(f"{D}/Parameters.csv").set_index("Parameter").Value

o["date"] = pd.to_datetime(o.OrderDate, format="%Y-%m-%d")
dl["date"] = pd.to_datetime(dl["Drop Date"], format="%d/%m/%Y")
s["date"] = pd.to_datetime(s.event_date, format="%b %d %Y")
rt["date"] = pd.to_datetime(rt.RETURN_DT.astype(str), format="%Y%m%d")


def rate(rtype, key, x):
    t = rc[(rc.RateType == rtype) & (rc.Key == key)]
    return float(t[(t.BandFrom <= x) & (t.BandTo >= x)].Rate.iloc[0])


# --- allocation (reference drivers)
o = o.merge(c, on="CustomerID")
o["GM"] = o.Revenue - o.CostOfGoods
o["Pick"] = o.Units.map(lambda u: rate("Pick", "All", u))                       # per order, direct
dl = dl.merge(c[["CustomerID", "DeliveryZone"]], left_on="Cust", right_on="CustomerID")
dl["DropCost"] = [rate("Delivery", "Zone " + z, p) for z, p in zip(dl.DeliveryZone, dl.Pallets)]
o = o.merge(dl[["Cust", "date", "Drop Ref", "DropCost"]], left_on=["CustomerID", "date"],
            right_on=["Cust", "date"], how="left")
assert o["Drop Ref"].notna().all(), "order without a drop"
o["DropUnits"] = o.groupby("Drop Ref").Units.transform("sum")
o["Delivery"] = o.DropCost * o.Units / o.DropUnits                                  # driver: units on drop
svc_cost = s.groupby("customer_code").minutes.sum() * SVC_RATE
o["Service"] = o.CustomerID.map(svc_cost).fillna(0) / o.groupby("CustomerID").OrderID.transform("count")  # driver: order count
rt["RetCost"] = rt.UNITS_RET.map(lambda u: rate("Returns", "All", u))
o["Returns"] = o.OrderID.map(rt.groupby("ORDER_REF").RetCost.sum()).fillna(0)       # direct via order ref
o["UnitsReturned"] = o.OrderID.map(rt.groupby("ORDER_REF").UNITS_RET.sum()).fillna(0)
o["Refund"] = o.UnitsReturned * o.Revenue / o.Units                                 # credit at the order's unit price
o["CTS"] = o.Pick + o.Delivery + o.Service + o.Returns + o.Refund
o["Net"] = o.GM - o.CTS

# --- customer P&L
g = o.groupby(["CustomerID", "Channel", "Region", "DeliveryZone"]).agg(
    Orders=("OrderID", "count"), Drops=("Drop Ref", "nunique"), Units=("Units", "sum"),
    Revenue=("Revenue", "sum"), GM=("GM", "sum"), Pick=("Pick", "sum"), Delivery=("Delivery", "sum"),
    Service=("Service", "sum"), Returns=("Returns", "sum"), Refund=("Refund", "sum"), CTS=("CTS", "sum"),
    Net=("Net", "sum")).reset_index()
g["GMpct"] = g.GM / g.Revenue
g["CTSpct"] = g.CTS / g.Revenue
g["NetPct"] = g.Net / g.Revenue
g["UnitsPerDrop"] = g.Units / g.Drops


# --- break-even units per drop (one consolidated order per drop; service + returns per drop held constant)
Q = np.arange(1, 1501)
pick_q = np.array([rate("Pick", "All", q) for q in Q])
pal_q = np.ceil(Q / UPP).astype(int)
deliv_q = {z: np.array([rate("Delivery", "Zone " + z, p) for p in pal_q]) for z in "ABC"}
be_first, be_stable, n_cross = [], [], []
for row in g.itertuples():
    gmu = (row.GM - row.Refund) / row.Units          # margin per unit after refunds, as in the workbook
    other = (row.Service + row.Returns) / row.Drops
    p = gmu * Q - pick_q - deliv_q[row.DeliveryZone] - other
    pos = p >= 0
    n_cross.append(int(np.sum(pos[1:] & ~pos[:-1]) + int(pos[0])))
    be_first.append(int(Q[pos.argmax()]) if pos.any() else np.nan)
    neg = np.where(~pos)[0]
    be_stable.append(1 if not len(neg) else (int(Q[neg[-1] + 1]) if neg[-1] + 1 < len(Q) else np.nan))
g["BE_first"] = be_first
g["BE_stable"] = be_stable
g["Crossings"] = n_cross
g["WeeklyUnits"] = g.Units / 52

# --- action rule (same as the workbook's BreakEven sheet)
DPW = {"Online": 1}            # deliveries a week; every other channel 2 (fresh-food service policy)
online = g[g.Channel == "Online"]
ONLINE_OTHER = (online.Service.sum() + online.Returns.sum()) / online.Drops.sum()


def profit_if_online(row):
    wu = math.ceil(row.WeeklyUnits)
    gmu = (row.GM - row.Refund) / row.Units
    return (gmu * row.WeeklyUnits - rate("Pick", "All", wu)
            - rate("Delivery", "Zone " + row.DeliveryZone, math.ceil(row.WeeklyUnits / UPP)) - ONLINE_OTHER)


def action(row):
    if row.Net >= 0:
        return "Keep"
    if row.BE_stable <= row.WeeklyUnits / DPW.get(row.Channel, 2):
        return "Renegotiate"
    if row.Channel != "Online" and profit_if_online(row) >= 0:
        return "Move to Online"
    return "Let go"


g["Action"] = [action(r) for r in g.itertuples()]

# --- checks
print("=== SCALE ===")
chk = [("Customers", g.CustomerID.nunique(), par.CustomersRequired),
       ("Channels", c.Channel.nunique(), par.ChannelsRequired),
       ("Regions", c.Region.nunique(), par.RegionsRequired),
       ("Months spanned", o.date.dt.to_period("M").nunique(), par.MonthsSpanned),
       ("Fact rows (orders)", len(o), par.FactRowsMinimum),
       ("Source files", 4, par.SourceFilesRequired),
       ("Layouts", 4, par.LayoutsRequired)]
for n, v, req in chk:
    print(f"{n:22s} {v:>7} required {req:>6}  {'PASS' if v >= req else 'FAIL'}")

print("\n=== TOTALS ===")
tot = g[["Revenue", "GM", "Pick", "Delivery", "Service", "Returns", "Refund", "CTS", "Net"]].sum()
print((tot / 1e6).round(3).to_string(), "(CAD m)")
print(f"blended GM% {tot.GM / tot.Revenue:.1%}, CTS% {tot.CTS / tot.Revenue:.1%}, net% {tot.Net / tot.Revenue:.1%}")
print("\nby channel:")
ch = g.groupby("Channel").agg(n=("CustomerID", "count"), GMpct=("GMpct", "median"), CTSpct=("CTSpct", "median"),
                              NetPct=("NetPct", "median"), loss=("Net", lambda x: (x < 0).sum()),
                              upd=("UnitsPerDrop", "median"), dpw=("Drops", lambda x: (x / 52).median()))
print(ch.round(3).to_string())
print("\nby zone:")
print(g.groupby("DeliveryZone").agg(n=("CustomerID", "count"), loss=("Net", lambda x: (x < 0).sum()),
                                     NetPct=("NetPct", "median")).round(3).to_string())

print("\n=== DATA RULE ===")
q75, q25 = g.GMpct.quantile(0.75), g.GMpct.quantile(0.25)
hi_loss = g[(g.GMpct >= q75) & (g.Net < 0)]
lo_win = g[(g.GMpct <= q25) & (g.Net > 0)]
print(f"unprofitable customers: {(g.Net < 0).sum()} of {len(g)} ({(g.Net < 0).mean():.0%})")
print(f"top-quartile GM% (>= {q75:.1%}) but unprofitable: {len(hi_loss)}")
print(f"bottom-quartile GM% (<= {q25:.1%}) but profitable: {len(lo_win)}")
near = (g.NetPct.abs() <= 0.05).mean()
print(f"within +/-5% net margin of break-even: {near:.0%}")
rho = g[["GMpct", "NetPct"]].rank().corr().iloc[0, 1]
rho2 = g[["GMpct", "CTSpct"]].rank().corr().iloc[0, 1]
print(f"Spearman rank corr GM% vs net margin%: {rho:.2f}   GM% vs CTS%: {rho2:.2f}")
print(f"Pearson corr GM% vs net margin% (workbook Data Rule Check B11): {g.GMpct.corr(g.NetPct):.2f}")
y = (g.Net >= 0).values
best = max(max(((g.GMpct >= t) == y).mean(), ((g.GMpct < t) == y).mean()) for t in g.GMpct)
print(f"best accuracy of ANY single GM% cut-off at predicting profitable: {best:.0%} (base rate {y.mean():.0%})")
bestd = max(max(((g.GM >= t) == y).mean(), ((g.GM < t) == y).mean()) for t in g.GM)
print(f"best accuracy of ANY single GM$ cut-off: {bestd:.0%}")
print(f"largest single-customer loss: {g.Net.min():,.0f} CAD ({g.loc[g.Net.idxmin(), 'CustomerID']}, "
      f"revenue {g.loc[g.Net.idxmin(), 'Revenue']:,.0f})")

print("\n=== STEP RATES / BREAK-EVEN ===")
print(f"customers whose drop profit crosses zero more than once (Goal Seek trap): {(g.Crossings > 1).sum()}")
un = g[g.Net < 0]
print(f"unprofitable: median units/drop {un.UnitsPerDrop.median():.0f} vs median break-even {un.BE_stable.median():.0f}")
feas = un.BE_stable <= un.WeeklyUnits
print(f"unprofitable whose break-even <= one week's volume (fixable by consolidating): {feas.sum()} of {len(un)}")

print("\n=== ACTIONS (Online 1 delivery/week, other channels 2) ===")
print(g.Action.value_counts().reindex(["Keep", "Renegotiate", "Move to Online", "Let go"]).to_string())
print(f"Online service + returns cost per drop: {ONLINE_OTHER:.2f} CAD")

print("\n=== SAMPLE CUSTOMERS ===")
cols = ["CustomerID", "Channel", "DeliveryZone", "Orders", "Revenue", "GMpct", "CTSpct", "NetPct", "Net",
        "UnitsPerDrop", "BE_first", "BE_stable", "Crossings"]
print(g[g.CustomerID.isin([f"CUS-10{i}" for i in range(1, 6)])][cols].round(3).to_string(index=False))
print("\nmulti-crossing examples:")
print(g[g.Crossings > 1][cols].head(6).round(3).to_string(index=False))
print("\nhigh-margin loss makers:")
print(hi_loss.sort_values("Net")[cols].head(5).round(3).to_string(index=False))
print("\nlow-margin winners:")
print(lo_win.sort_values("Net", ascending=False)[cols].head(5).round(3).to_string(index=False))
g.to_csv(f"{D}/../_generator/_reference_customer_pnl.csv", index=False)
