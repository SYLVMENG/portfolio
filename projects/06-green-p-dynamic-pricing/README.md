# Predict the Peak: day-ahead dynamic pricing for Green P parking

Team project (six people). Downtown Toronto parking lots fill up on weekday middays and game nights, then sit mostly empty in the evening and on weekends, while prices barely move. We built a working prototype that forecasts how full each of 30 Green P lots will be for every half hour of the next day, turns that forecast into a capped price, and shows drivers tomorrow's prices in a web app.

**Full report (39 pages):** [report.pdf](report.pdf) · **Notebooks:** [forecasting (HTML)](https://sylvmeng.github.io/portfolio/projects/06-green-p-dynamic-pricing/notebooks/forecasting_model_selection.html) · [pricing simulation (HTML)](https://sylvmeng.github.io/portfolio/projects/06-green-p-dynamic-pricing/notebooks/dynamic_pricing_simulation.html) · **Demo app:** [app/](app)

![The demo app: tomorrow's prices at 40 York Street on a Blue Jays game night](figures/demo_app.png)

## 1. The data
No public occupancy counts exist for Toronto, so we built a realistic dataset from real patterns and real places:

- **Real patterns:** 35,181 half-hourly readings from 28 Birmingham car parks (UCI). K-Means (k = 3) on their daily shapes finds three lot types: commuter, mixed and retail / leisure.
- **Real Toronto lots:** 30 Green P lots from the City of Toronto open data, typed by distance to King & Bay and to shopping strips.
- **Real context:** hourly Toronto weather, holidays, and Blue Jays and Maple Leafs schedules (2024–2025).
- Each Toronto lot copies a Birmingham lot's weekly profile and real day-level noise. Then we injected sensor faults (outages, stuck sensors, over-capacity counts, duplicates, clock drift) so the cleaning pipeline could be tested against known true values: 98.6% of cleaned values match exactly.

![Three occupancy patterns](figures/birmingham_patterns.png)
![Commuter lots: full on weekday middays, empty evenings and weekends](figures/commuter_heatmap.png)

## 2. Forecasting occupancy one day ahead
Time-based split, never shuffled: train to June 2025, validate July–September, test October–December 2025 (scored once).

| Model | Test MAE (occupancy points) | F1 for flagging slots ≥ 85% full |
|---|---|---|
| Seasonal naive (same slot last week) | 7.69 | 0.784 |
| 4-week same-slot mean | 6.58 | 0.791 |
| Lot × weekday × slot profile | 6.72 | 0.664 |
| Random forest | 5.79 | 0.841 |
| Gradient boosting, squared error | 5.52 | 0.834 |
| **Gradient boosting, absolute error (chosen)** | **5.32** | **0.853** |

The chosen model cuts error by 30.8% against the naive rule. It helps most where last week misleads: holiday error falls from 21.7 to 7.0 points, game-day error from 10.8 to 5.6. A second output, the probability that a slot will be at least 85% full, reaches AUC 0.986.

![Test-set error by model](figures/model_comparison.png)
![Forecast vs actual, 40 York St, one week](figures/week_forecast_40_york.png)

**Known weakness:** the model under-predicts the busiest slots by about 4–5 points, so price increases are triggered by the congestion probability, not by the point forecast.

![Forecast bias by occupancy level](figures/bias_by_level.png)

## 3. The pricing rule
- **+15%** when the chance of being at least 85% full is 25% or more
- **−10%** when forecast occupancy is below 30%
- otherwise the standard rate; prices stay within 90–115% of the reference and are published the day before

The rule was chosen from 48 candidates on the validation quarter and locked before testing. Driver response uses a constant elasticity of −0.40 (from SFpark research), with −0.20 and −0.60 as sensitivity cases.

| Oct–Dec 2025 test (88,105 slots) | Fixed price | Dynamic price |
|---|---|---|
| Slots at least 85% full | 12.59% | **11.02%** (12.5% fewer) |
| Slots in the 60–80% target band | 8.24% | 9.05% |
| Revenue proxy | baseline | **+2.43%** |

Congestion fell in every sensitivity scenario; the size of the gain depends most on the assumed driver response and the price cap.

## 4. The demo app
A Streamlit site that a driver would see: pick a destination and arrival time, compare nearby lots by walking time, forecast occupancy and price, and see a cheaper lot nearby. A presenter panel switches scenarios (game night, rain, holiday, a busy Eaton Centre afternoon, a quiet Sunday). The app reproduces the report's test MAE (5.32) and matches the pricing notebook's decisions on 100% of test slots.

```bash
cd app
pip install -r requirements.txt
streamlit run app.py
```

## 5. Business case
| 3-year view, 30 lots | Low | Base | High |
|---|---|---|---|
| Price elasticity | −0.60 | −0.40 | −0.20 |
| Extra revenue per year | $188K | $292K | $401K |
| Payback from project start | 35.9 mo | **20.6 mo** | 15.5 mo |
| 3-year ROI | 0.2% | **55.1%** | 113.2% |
| NPV at 8% | −$34K | **$185K** | $415K |

Investment $200K, operating cost $90K a year; both are planning estimates. Recommendation: a 12-month pilot on 30 lots with real counts and controlled price tests before any wider rollout.

## Limitations
Occupancy is simulated, price elasticity is assumed, and weather uses observed rather than forecast values. The results show the method works on data with this structure; a real-data pilot has to confirm the size of the effects.

## Folder
- `data_pipeline/` builds and cleans the dataset (`build_dataset.py`, `preprocess.py`, `make_figures.py`), with the raw public inputs
- `notebooks/` forecasting model selection and pricing simulation
- `app/` the Streamlit demo, trained model and data it needs
- `results/` result tables · `figures/`

**Data sources:** UCI Parking Birmingham (CC BY 4.0), City of Toronto Open Data (Green P lots, Open Government Licence – Toronto), Open-Meteo weather (CC BY 4.0), MLB and NHL schedules.

**Tools:** Python, pandas, scikit-learn (HistGradientBoosting, random forest, K-Means), Streamlit, pydeck, Altair.
