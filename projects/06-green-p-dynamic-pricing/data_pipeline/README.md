# Toronto Parking Dynamic Pricing: dataset

**The occupancy counts are SIMULATED.** Toronto has no public occupancy data, so daily patterns are learned
from real UCI Birmingham parking data and placed on 30 real Green P lots, along with real Toronto weather,
holidays and Blue Jays / Maple Leafs home games (2024-2025). Report Section 2 explains every step and assumption.

## Quick start for teammates

```python
import pandas as pd
df = pd.read_parquet("data/model_ready.parquet")   # or pd.read_csv("data/model_ready.csv.gz", parse_dates=["slot_ts", "date"])
train = df[df.split == "train"]; valid = df[df.split == "valid"]; test = df[df.split == "test"]
y = "occupancy_rate"     # target (0-1). Do NOT use `occupied` as a feature.
```

- One row = one lot x one half-hour slot, 07:00-22:30, 2024-01-01 to 2025-12-31 (700,623 rows, 30 lots).
- Split is time-based: train to 2025-06-30, valid Jul-Sep 2025, test Oct-Dec 2025. Never shuffle.
- Baseline to beat: seasonal naive (`occ_rate_lag_7d`) test MAE = 0.077 (7.7 points).
- Lags (`occ_rate_lag_1d`, `occ_rate_lag_7d`, `occ_rate_same_slot_4wk_mean`) are safe for a day-ahead forecast.
- `data/lots.csv` has each lot's capacity and current half-hour rate (for pricing and the demo lot picker).
- `data/simulation_truth.parquet` and `simulation_metadata.csv` are for checking only. Never use them as model inputs.

## Rebuild from scratch (about 2 minutes)

```
python build_dataset.py   # raw/ -> data/ (raw feed with data problems + lookup tables)
python preprocess.py      # cleaning + features -> data/model_ready.*
python make_figures.py    # figures/ + data/validation_summary.csv
```

Assumptions are all in the `ASSUMPTIONS` dict at the top of `build_dataset.py`. Random seed 6120.

## Sources (in raw/)

- UCI Parking Birmingham (CC BY 4.0): https://archive.ics.uci.edu/dataset/482/parking+birmingham
- City of Toronto Open Data, Green P Parking 2019 (Open Government Licence - Toronto): https://open.toronto.ca/dataset/green-p-parking/
- Open-Meteo historical weather (CC BY 4.0): https://open-meteo.com/
- MLB Stats API (Blue Jays 2024-2025) and NHL Web API (Maple Leafs 2023-24 to 2025-26) schedules
