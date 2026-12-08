# Holiday-aware delivery planning after an acquisition, on Microsoft Fabric

**The situation.** Northwind, an industrial supplies distributor, has just acquired **Northwind Foods**, a food and beverage distributor that ships to 21 countries. Its customers and orders sit in a separate order system. Nobody in the group knows yet where its deliveries get stuck. A shipment that arrives on a national holiday sits unprocessed until the next business day, and for food that costs freshness and customer trust.

**The CFO's question.** *"Where are public holidays going to hurt our deliveries the most? Rank the countries we ship to by how much of our order volume runs into holiday closures."*

**What I delivered**
- A cloud data platform on **Microsoft Fabric** that brings the acquired company's data onto the group platform next to an external holiday calendar, refreshed by a pipeline.
- A clean, joined **Silver dataset** that any tool can read: Power BI, SQL, notebooks and AI agents.
- A ranked answer for the CFO, checked against my own SQL, plus an order-level and seasonal view that turns it into a planning rule.
- A **data agent** that business users can question in plain English, with the risk metric defined so it answers consistently.
- A **demand-forecasting module** on the same platform (AutoML, a registered model and batch scoring), shown on public bike-share data.
- **Governed sharing** for the existing Power BI sales report: published to the Power BI Service, with no public links.

![Holiday exposure by country](figures/holiday_exposure.png)

## Findings

**1. Three countries carry most of the risk: the United States, Germany and Brazil.**
I defined *holiday exposure* as public holidays in the country × orders shipped there. It grows with both the number of closures and the amount of business at stake.

| Rank | Country | Holidays (1997) | Orders | Exposure |
|---|---|---|---|---|
| 1 | United States | 10 | 122 | 1,220 |
| 2 | Germany | 9 | 122 | 1,098 |
| 3 | Brazil | 13 | 83 | 1,079 |
| 4 | France | 10 | 77 | 770 |
| 5 | United Kingdom | 13 | 56 | 728 |

Sweden and Argentina have the most holidays (16 and 17), but low order volume keeps them in the middle of the table.

**2. The risk is real at order level: 14 of 398 orders due in 1997 (3.5%) had a required delivery date on a public holiday at the destination.**
Brazil and the United States had 3 each, Sweden and Canada 2 each. Each of these orders lands on a closed dock unless the promise date accounts for the holiday.

**3. December is the collision month.** It has the most orders of the year (48 vs a monthly average of 33) and, together with May, the most weekday holidays across the ship-to countries (40). The order book grows just as receiving capacity shrinks.

![Holidays vs orders by month](figures/holidays_vs_orders_by_month.png)

**4. Two data gaps would have silently distorted the answer.**
- Northwind Foods writes `USA` and `UK`, but the holiday calendar spells the names out. Without fixing this seam, the two largest markets drop out of the join.
- Venezuela (46 orders, 6th by volume) has no holiday data at all. It shows up as blank, which is not the same as zero risk.

## Recommendations
1. **Use holiday-aware promise dates for the top-3 countries first.** Check every required date against the destination calendar and move delivery to the prior business day. That alone covers 6 of the 14 holiday-due orders.
2. **Plan December as a peak:** earlier order cut-offs, and pre-shipping to the US, Germany and Brazil before their closures.
3. **Close the data gaps:** add Venezuela's calendar, and map country names once in Silver so every report uses the same names.
4. **Make the metric official:** keep the exposure definition in the data agent's instructions and in the semantic model, so the CFO gets the same answer from Power BI, SQL and the agent.

## Why defining the metric mattered
Asked cold, an AI agent has to invent its own measure. The tempting one is SUM(`HolidayCount`). But that value repeats on every customer row, so it counts a country's holidays once per customer. It ranks the US 130, Brazil 117, France 110 and Germany 99, which mixes up holidays with how many customers a country has. Once the agent's instructions defined exposure as MAX(holidays) × SUM(orders) per country and told it to say which measure it used, its ranking matched the SQL check. **AI answers are only as good as the definitions behind them, so I always check them against a query I control.**

## The platform

```
 Public holiday calendar (CSV) ──Copy Job──────┐
                                               ├─► BRONZE ──Dataflow Gen2 (clean · group · merge)──► SILVER ──► Data agent · SQL · Power BI
 Northwind Foods order system (OData) ─Dataflow┘     ▲
                                                     └──── Pipeline: refresh Bronze, then Silver
 Daily demand history ──Notebook (PySpark)──► Lakehouse ──AutoML──► registered model ──PREDICT──► forecast table
```

| Decision | Why |
|---|---|
| **Medallion Lakehouse** (Bronze raw, Silver clean and joined) | Raw data stays reproducible; business logic lives in one place |
| **Copy Job** for the holiday calendar | Small reference data that rarely changes and needs no transformation |
| **Dataflow Gen2 over OData** for customers and orders | OData is how ERP-style systems (SAP, Dynamics 365) expose data; Power Query cleans on the way in |
| **Physical merge into a Silver table**, not a model relationship | Any tool can read it, including plain SQL and the agent |
| **Pipeline** orchestration | Runs Bronze → Silver in order on a schedule; the calendar refreshes separately because it changes rarely |
| **SQL analytics endpoint** | Lets me verify every agent answer with a query I control |

**Governance for the existing sales report.** I published the Power BI sales report to the Service, where it splits into a semantic model and a report, so several reports can share one set of measures. Scheduled refresh needs a **data gateway**, because the cloud cannot reach a file on a laptop. A public *Publish to web* link exposes the data to anyone who has it. The right way to share with one team (for example, Finance) is through a workspace with Viewer roles. I also checked a **Copilot** answer (revenue by year) against the report's own totals before trusting it.

## Extension: daily demand forecasting on the same platform
The same platform also runs machine learning. To show the full ML lifecycle I used a public daily demand dataset: bike-share rentals in Washington, D.C., 609 days. The planning question is the same kind a distributor faces: how much demand will each day bring, so we can staff, stock and rebalance?

- **Pipeline:** a PySpark notebook loads the data into a Lakehouse table. A Fabric **AutoML** experiment (FLAML search, every trial logged to **MLflow**) trains regression models on weather and calendar inputs and registers the best one. **PREDICT** then scores a future month and writes the forecasts back to the Lakehouse for Power BI.
- **Leakage control:** I removed `casual` and `registered` because they add up exactly to the target and are unknown on a future day.
- **Accuracy:** on 122 held-out days, a tree ensemble explains about **90% of the day-to-day swings** (R² 0.91), with a mean error of **407 rentals a day** on an average of about 4,450. A linear baseline reaches R² 0.79 with an error of 678.
- **What drives demand:** year-on-year growth first, then temperature and humidity. Because growth is the biggest driver, a model trained on old years will under-forecast, so it must be **retrained on recent data** and re-scored daily with the latest weather forecast.

![Demand model accuracy and drivers](figures/demand_model.png)

## Limitations
- The holiday calendar covers 1997, the year of the order history; exposure is a planning signal, not a measured delay.
- "Required date on a holiday" is a proxy; actual receiving rules (regional holidays, weekend receiving) vary by customer.
- The forecasting module runs on public stand-in data, so its numbers show the method, not Northwind's demand.

## Files
- `reproduce/analysis.py`: rebuilds the Silver table in pandas from the public sources and recomputes every number in this README: exposure ranking, the wrong SUM measure, holiday-due orders, monthly view, and the demand model with its drivers. It also regenerates the figures.
- `figures/`: the three charts above.

The Fabric items themselves (Lakehouse, dataflows, pipeline, data agent, experiment, model) live in a Fabric workspace and are not exportable as files.
