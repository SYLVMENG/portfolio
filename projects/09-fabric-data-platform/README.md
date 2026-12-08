# From a laptop report to a cloud data platform on Microsoft Fabric

A three-part hands-on build in Microsoft Fabric around Northwind, a distribution business: publish a Power BI report to the cloud, bring an acquired company's data into a Medallion Lakehouse and ask a data agent a CFO question, then train and deploy a demand model with low-code AutoML.

**Tools:** Power BI Desktop and Service, Microsoft Fabric (Lakehouse, OneLake, SQL analytics endpoint, Copy Job, Dataflow Gen2 / Power Query, Pipeline, Notebooks with PySpark, Experiment + AutoML (FLAML, MLflow), ML model + PREDICT, data agent, Copilot)

```
Public Holidays CSV ──Copy Job──┐
                                ├─► Bronze (NW_Lake) ──Dataflow Gen2──► Silver ──► Data agent / SQL
Northwind Foods OData ─Dataflow─┘        ▲   clean · group · merge
                                         └── Pipeline runs both dataflows in order
Bike-share CSV ──Notebook (PySpark)──► Bike_Lake ──AutoML──► Bike_Model v1 ──PREDICT──► Nov 2026 forecast
```

## Part 1 · From Power BI Desktop to the Power BI Service
- Published a Northwind sales report from Power BI Desktop. In the Service it splits into a **semantic model** (data, relationships, DAX measures) and a **report** (visuals), so many reports can share one model.
- Asked **Copilot** for revenue per year and checked its answer against the report's own Total Revenue.
- Found why **scheduled refresh** was locked: the source was an Excel file on a laptop, which the cloud cannot reach without a **data gateway**.
- Made a **Publish to web** link and opened it with no sign-in, to see why companies forbid it for real data. The governed alternative is a workspace (for example, Finance Analytics) whose members get Viewer roles.
- Toured Fabric: its workloads (Data Factory, Data Engineering, Data Science, Data Warehouse, Power BI), the Lakehouse's Files and Tables areas with its SQL analytics endpoint, the Data Factory connector gallery (Salesforce, Dataverse, Snowflake, SAP and others), and the OneLake catalog.

## Part 2 · An enterprise supply-chain Lakehouse
**Scenario.** Northwind has acquired Northwind Foods, a food distributor shipping to 21 countries. The CFO asks: *"Where are public holidays going to hurt our deliveries the most? Rank the countries we ship to by how much of our order volume runs into holiday closures."*

**What I built**
1. A **Medallion task flow** (Bronze, Silver, Gold) and one Lakehouse, `NW_Lake`.
2. **Bronze, reference data:** a standalone **Copy Job** pulls the public-holiday CSV over HTTP, then *Load to Tables* turns it into a Delta table. A Copy Job fits small, rarely updated data that needs no transformation.
3. **Bronze, operational data:** a **Dataflow Gen2** reads Customers and Orders from the Northwind Foods **OData** feed, two tables through one connection.
4. **Silver:** a second Dataflow Gen2 reads the Bronze tables through the OneLake catalog and does the following:
   - Fixes the seam between the two systems: `USA` becomes *United States* and `UK` becomes *United Kingdom*, otherwise the join silently misses them.
   - Groups holidays to one `HolidayCount` per country and orders to one `OrderCount` per customer.
   - Left-joins both onto Customers and writes `silver_customers_with_holidays`.
   - Saves the merge as a physical table, not a model relationship, so that any tool, plain SQL included, can read it.
5. A **Pipeline** runs the two Northwind Foods dataflows in order (Bronze, then Silver). Public Holidays stays on its own slower schedule.
6. A **data agent** over the Silver table answers the CFO. I checked it with my own SQL on the SQL analytics endpoint.

**Answer: holiday exposure = holidays in the country × orders shipped there**

| Rank | Country | Holidays (1997) | Orders | Exposure |
|---|---|---|---|---|
| 1 | United States | 10 | 122 | 1,220 |
| 2 | Germany | 9 | 122 | 1,098 |
| 3 | Brazil | 13 | 83 | 1,079 |
| 4 | France | 10 | 77 | 770 |
| 5 | United Kingdom | 13 | 56 | 728 |

Venezuela (46 orders) has no holiday data, so it falls out of the ranking. That is a gap to close, not a zero.

**The lesson about AI agents.** Asked cold, an agent has to invent its own measure. The easy mistake is to SUM `HolidayCount`, which repeats on every customer row and so counts a country's holidays once per customer. That measure ranks Brazil above Germany and France above Germany (US 130, Brazil 117, France 110, Germany 99), mixing up holidays with customer count. Writing **agent instructions** that define the metric (MAX holidays × SUM orders per country, and say which measure was used) made the agent's ranking match the SQL check.

## Part 3 · Predicting daily bike-share demand with AutoML
**Question.** How many bikes will be rented each day? The answer drives fleet size, overnight rebalancing and maintenance windows.

1. **Load:** a PySpark notebook downloads about two years of daily history (609 days, UCI / Capital Bikeshare) into the Lakehouse, drops the row counter and saves a Delta table.
2. **Train:** an Experiment runs the low-code **AutoML** wizard: regression on `cnt` (weather plus calendar), automatic featurization, and a Quick Prototype budget. The wizard writes a notebook that uses **FLAML** to search models on an 80/20 split with 3-fold cross-validation, logs every trial to **MLflow**, and registers the winner as `Bike_Model` version 1.
   - **Leakage check:** `casual` and `registered` are removed, because they add up to the target exactly and are unknown on a future day.
3. **Evaluate:** I compared actual and predicted rentals on the 122 held-out days with Spark SQL. Then I asked a data agent about accuracy, and which season it predicts better. For the season question the agent first had to work out which number codes summer and which codes winter, because the column holds only numbers.
4. **Deploy:** the **PREDICT** wizard scores a November 2026 table, with the calendar plus forecast-style weather, and writes `bike_share_nov2026_predictions` back to the Lakehouse. This is the same batch flow an operator would schedule and report on in Power BI.

**How good is it?** Re-checked outside Fabric (`reproduce/check_results.py`): tree models explain about **90% of day-to-day variation** on the held-out days. Random forest reaches R² 0.907 with a mean error of about 407 bikes a day, against R² 0.791 for a linear baseline.

The November numbers are a demonstration, not a plan: the model learned from 2011–2012 and the weather inputs were stand-ins. In practice you would retrain on recent data and re-score daily with the latest weather forecast.

## Takeaways
- **Pick the lightest tool that fits:** a Copy Job for a static file, a Dataflow when data needs cleaning on the way in, a Pipeline only to orchestrate.
- **Most integration work happens at the seams:** country names, keys and grain (per country vs per customer) decide whether a join and a metric are right.
- **Copilot and data agents are only as good as the definitions you give them.** Check every AI answer against a query you control.
- **Governance is part of the design:** semantic model vs report, gateways for refresh, workspace roles instead of public links, capacity and licences.

## Files
- `reproduce/check_results.py`: rebuilds the Silver join and the holiday-exposure ranking in pandas, shows the wrong SUM measure, and re-runs the bike-demand comparison in scikit-learn. It downloads the public data at run time.

The Fabric items themselves (Lakehouses, dataflows, pipeline, agents, model) lived in a shared Fabric workspace and cannot be exported as files.
