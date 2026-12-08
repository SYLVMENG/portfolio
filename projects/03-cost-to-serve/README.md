# Cost-to-serve customer profitability (team project)

A fresh-food distributor with 150 customers, 4 channels, 3 regions and C$15.9M of revenue judges customers by gross margin. But picking, delivery, returns and service calls cost very different amounts per customer. This model allocates those costs to every order, finds who really makes money, and recommends what to do with each account.

**Files:** [Excel model (.xlsm)](excel/CostToServe.xlsm) · [Power BI report (.pbix)](powerbi/CostToServe.pbix) · [presentation (PDF)](presentation/CostToServe_Presentation.pdf) · [data and generator](data)

## Margin does not predict profit
- 17 of the top-25% margin customers lose money; 29 of the bottom-25% make money.
- Correlation between gross margin % and net margin %: **−0.12**.
- 33% of customers sit within ±5% of break-even.
- Delivery is **63%** of cost to serve, so the size of each delivery decides who is profitable.

## Data
Synthetic but realistic extracts in four layouts and four date formats: 23,996 orders, 17,961 deliveries, 2,947 service calls and 1,156 returns over 12 months. `data/_generator/` holds the script that built them and the checks it passes.

| File | System | Layout | Date format |
|---|---|---|---|
| Orders.csv | ERP | CamelCase | YYYY-MM-DD |
| Delivery_Events.csv | Transport | headers with spaces | DD/MM/YYYY |
| Service_Events.csv | Call desk | lowercase_underscores | Mon DD YYYY |
| Returns_Log.csv | Returns | UPPER_CASE | YYYYMMDD |

## How the model works
1. **Power Query** reads the four sources, fixes types and dates, looks up stepped rates and spreads each cost pool onto orders.
2. **Cost drivers:**

| Cost | Driver |
|---|---|
| Picking | per order, from the units band on the rate card |
| Delivery | per drop by zone and pallet band, split across the drop's orders by share of units (5,017 drops carry 2–3 orders) |
| Service calls | customer's minutes × 1.15, spread over that customer's orders |
| Returns and refunds | assigned directly to the order through ORDER_REF |

3. **Fact table:** `Fact_OrderCTS`, one row per order, plus `Customer_Summary`.
4. **Break-even with Goal Seek + VBA.** Profit per delivery = margin per unit × units − pick − delivery − calls and returns. Because rates step, profit can cross zero several times (one customer turns positive at 70 units, back to a loss at 91 when a second pallet is needed, positive again from 119). Goal Seek started at 1 unit stops at the wrong answer for 25 customers, so the macro starts from the last loss-making step. One button refreshes all data and solves all 150 customers.
5. **Decision rule:** Keep if profitable today → Renegotiate if it breaks even with 2 deliveries a week → Move to Online if one online delivery a week is profitable → otherwise Let go.
6. **Power BI:** star schema and three decision pages.

## Recommendation
| Action | Customers |
|---|---|
| Keep | 97 |
| Renegotiate (minimum order = break-even) | 21 |
| Move to Online | 24 |
| Let go | 8 |

53 customers lose C$201K a year. Acting on them lifts profit from **C$733K to at least C$934K (+27%)**, assuming customers accept the new terms and keep their volume. Independents are the main problem: 37 of 55 lose money.

**Checks:** I rebuilt the allocation and break-even search in Python; cost totals matched and all 150 break-even sizes agree with a brute-force search.

**Run it on another computer:** unzip the data, point each Power Query source at the new `data/` folder (Data › Get Data › Data Source Settings), click *Run cost-to-serve analysis*, then refresh Power BI against the workbook.

**Tools:** Excel (Power Query, VBA, Goal Seek, XLOOKUP/SUMIFS), Power BI (Power Query, DAX), Python for validation.
