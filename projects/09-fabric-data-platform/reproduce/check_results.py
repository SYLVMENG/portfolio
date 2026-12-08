"""Re-check the two Fabric results outside Fabric with pandas and scikit-learn.

1. Holiday exposure (Lakehouse + data agent): countries ranked by
   public holidays x orders, and the wrong ranking you get by SUMming
   a per-country value that repeats on every customer row.
2. Daily bike-share demand (AutoML): R^2 on 20% held-out days.

Run:  python check_results.py
Needs: pandas, scikit-learn (downloads public data at run time).
"""
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import cross_val_score, train_test_split

DATA = "https://raw.githubusercontent.com/ymanalytics/omis-class-data/main/"
# Classic Northwind tables (same content as the public Northwind OData feed)
NW = "https://raw.githubusercontent.com/graphql-compose/graphql-compose-examples/master/examples/northwind/data/csv/"


def holiday_exposure():
    customers = pd.read_csv(NW + "customers.csv")
    orders = pd.read_csv(NW + "orders.csv")
    holidays = pd.read_csv(DATA + "PublicHolidays.csv")

    # Seam between two systems: Northwind abbreviates, the holiday file spells out
    customers["country"] = customers["country"].replace({"USA": "United States", "UK": "United Kingdom"})

    holiday_count = holidays.groupby("countryOrRegion").size().rename("HolidayCount")
    order_count = orders.groupby("customerID").size().rename("OrderCount")
    silver = customers.join(order_count, on="customerID").join(holiday_count, on="country")  # left joins

    by_country = silver.groupby("country").agg(Holidays=("HolidayCount", "max"), Orders=("OrderCount", "sum"))
    by_country["HolidayExposure"] = by_country["Holidays"] * by_country["Orders"]
    print("Holiday exposure = MAX(HolidayCount) x SUM(OrderCount) per country")
    print(by_country.sort_values("HolidayExposure", ascending=False).to_string(), "\n")

    wrong = silver.groupby("country")["HolidayCount"].sum().sort_values(ascending=False)
    print("Wrong measure: SUM(HolidayCount) counts the holidays once per customer")
    print(wrong.head(5).to_string(), "\n")
    print("Countries with no holiday data:", sorted(set(silver["country"]) - set(holiday_count.index)), "\n")


def bike_demand():
    df = pd.read_csv(DATA + "bike-share-train.csv").drop(columns="instant")
    X, y = df.drop(columns=["date", "cnt"]), df["cnt"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=41)
    print(f"Bike demand: {len(df)} days, {len(X_te)} held out")
    models = {
        "linear": LinearRegression(),
        "random forest": RandomForestRegressor(300, random_state=0),
        "extra trees": ExtraTreesRegressor(300, random_state=0),
        "gradient boosting": HistGradientBoostingRegressor(random_state=0),
    }
    for name, model in models.items():
        cv = cross_val_score(model, X_tr, y_tr, cv=3, scoring="r2").mean()
        pred = model.fit(X_tr, y_tr).predict(X_te)
        print(f"  {name:18s} 3-fold CV r2 {cv:.3f} | held-out r2 {r2_score(y_te, pred):.3f} | MAE {mean_absolute_error(y_te, pred):,.0f} bikes/day")


if __name__ == "__main__":
    holiday_exposure()
    bike_demand()
