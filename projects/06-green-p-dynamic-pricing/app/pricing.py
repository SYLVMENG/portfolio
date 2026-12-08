"""Role 3B pricing rule (locked before test) and driver response.

Mirrors `recommend_price` and `respond` in Role3B_Dynamic_Pricing.ipynb:
  p_congested >= 0.25            -> raise    (P0 * 1.15)
  else pred_occ < 0.30           -> discount (P0 * 0.90)
  else                           -> hold     (P0)
  clipped to [0.90, 1.15] * P0, whole cents, non-compounding.
"""
import numpy as np

CONGESTION_TRIGGER = 0.25
QUIET_TRIGGER = 0.30
HIKE = 0.15
DISCOUNT = 0.10
CAP = 0.15
FLOOR = 0.90
ELASTICITIES = {"Weak (-0.20)": -0.20, "Base (-0.40)": -0.40, "Strong (-0.60)": -0.60}
CONGESTED = 0.85  # "full" line used everywhere


def recommend_price(p0, pred_occ, p_congested, trigger=CONGESTION_TRIGGER, quiet=QUIET_TRIGGER,
                    hike=HIKE, discount=DISCOUNT, cap=CAP, floor=FLOOR):
    """Return (price, action) arrays. Inputs are array-likes of equal length (or scalars)."""
    p0 = np.asarray(p0, dtype=float)
    pred_occ = np.asarray(pred_occ, dtype=float)
    p_congested = np.asarray(p_congested, dtype=float)
    high = p_congested >= trigger
    quiet_ = ~high & (pred_occ < quiet)
    mult = np.select([high, quiet_], [1 + hike, 1 - discount], default=1.0)
    ref_c = np.rint(p0 * 100)
    desired = np.floor(ref_c * mult + 0.5 + 1e-9)
    lo = np.ceil(ref_c * floor - 1e-9)
    hi = np.floor(ref_c * (1 + cap) + 1e-9)
    price = np.clip(desired, lo, hi) / 100
    action = np.select([price > p0 + 1e-9, price < p0 - 1e-9], ["raise", "discount"], default="hold")
    return price, action


def respond(q0, p1, p0, elasticity):
    """Constant-elasticity response: Q1 = clip(Q0 * (P1/P0)^e, 0, 1)."""
    q0 = np.asarray(q0, dtype=float)
    ratio = np.asarray(p1, dtype=float) / np.asarray(p0, dtype=float)
    return np.clip(q0 * ratio ** elasticity, 0, 1)


def revenue_proxy(occ, capacity, price):
    """Occupancy x capacity x rate per half hour (ignores day maximums, passes, session length)."""
    return np.asarray(occ) * np.asarray(capacity) * np.asarray(price)
