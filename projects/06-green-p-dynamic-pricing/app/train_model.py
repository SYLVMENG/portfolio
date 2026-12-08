"""Train the Role 3A models and save demo/model.joblib.

Settings copied from Role3A_Model_Selection_Notebook.ipynb:
  - mean forecast: HistGradientBoostingRegressor(absolute_error), 434 rounds (= 395 chosen on valid x 1.1), train+valid
  - p_congested:   HistGradientBoostingClassifier, 200 rounds, train only (as 3A, so actions match 3B)
  - pred_q90:      quantile 0.9 regressor, 300 rounds, train only
Prints test MAE (expect ~5.3 points) and agreement with Role 3B's price_action (expect >= 95%).
"""
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from pricing import recommend_price
from scenario import FEATS, TARGET, add_engineered

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
SEED = 6120
COMMON = dict(learning_rate=0.1, max_leaf_nodes=63, min_samples_leaf=50, early_stopping=False, random_state=SEED)


def load_model_ready() -> pd.DataFrame:
    df = pd.read_parquet(DATA / "model_ready.parquet")
    df["slot_ts"] = pd.to_datetime(df["slot_ts"])
    df["date"] = pd.to_datetime(df["date"])
    return add_engineered(df)


def main():
    t0 = time.time()
    df = load_model_ready()
    tr, te, tv = df[df.split == "train"], df[df.split == "test"], df[df.split != "test"]
    print(f"Loaded {len(df):,} rows ({time.time() - t0:.0f}s)")

    reg = HistGradientBoostingRegressor(loss="absolute_error", max_iter=434, **COMMON).fit(tv[FEATS], tv[TARGET])
    print(f"Regressor done ({time.time() - t0:.0f}s)")
    clf = HistGradientBoostingClassifier(max_iter=200, **COMMON).fit(tr[FEATS], (tr[TARGET] >= 0.85).astype(int))
    print(f"Classifier done ({time.time() - t0:.0f}s)")
    q90 = HistGradientBoostingRegressor(loss="quantile", quantile=0.9, max_iter=300, **COMMON).fit(tr[FEATS], tr[TARGET])
    print(f"Q90 done ({time.time() - t0:.0f}s)")

    pred = np.clip(reg.predict(te[FEATS]), 0, 1)
    pcong = clf.predict_proba(te[FEATS])[:, 1]
    mae = float(np.abs(pred - te[TARGET].values).mean() * 100)
    naive = float((te["occ_rate_lag_7d"] - te[TARGET]).abs().mean() * 100)

    price, action = recommend_price(te["rate_half_hour"].values, pred, pcong)
    ours = te[["lot_id", "slot_ts"]].assign(action=action, price=price, p0=te["rate_half_hour"].values)
    ref = pd.read_parquet(DATA / "pricing_3b.parquet", columns=["split", "lot_id", "slot_ts", "price_action"])
    m = ours.merge(ref[ref.split == "test"], on=["lot_id", "slot_ts"], how="inner")
    match = float((m["action"] == m["price_action"]).mean() * 100)
    ratio = m["price"] / m["p0"]
    in_bounds = bool(ratio.between(0.90 - 1e-9, 1.15 + 1e-9).all())

    meta = dict(test_mae_pts=mae, naive_mae_pts=naive, match_3b_pct=match, match_slots=len(m),
                prices_in_bounds=in_bounds, sklearn_version=sklearn.__version__, feats=FEATS)
    joblib.dump(dict(reg=reg, clf=clf, q90=q90, meta=meta), HERE / "model.joblib", compress=3)

    print("-" * 60)
    print(f"Test MAE (Oct-Dec 2025): {mae:.2f} points   (naive {naive:.2f}; 3A reported 5.32)")
    print(f"Action match vs Role 3B price_action: {match:.1f}% of {len(m):,} test slots (target >= 95%)")
    print(f"All prices within 90-115% of reference: {in_bounds}")
    print(f"Saved model.joblib ({time.time() - t0:.0f}s total)")


if __name__ == "__main__":
    main()
