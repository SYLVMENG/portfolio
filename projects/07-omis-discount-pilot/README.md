# Which discounts earn their keep? A discount pilot for a retail store

Group project. An interactive Tableau decision tool that traces a margin decline to deep discounts and recommends a controlled one-quarter pricing pilot.

**Data:** retail order lines, 51,290 rows, 2021–2024, $12.67M in sales · **Tools:** Tableau (parameters, parameter actions, LOD expressions, dynamic zone visibility), Python (pandas) to verify every figure

## The business question
Sales grew 26.3% in 2024 to $4.31M and profit grew 24.2% to $514K, but profit margin fell from 12.13% to 11.92%, the first decline in four years. Do the deepest discounts bring in enough extra sales to pay for themselves?

## The workbook: one decision path
1. **Growth:** KPIs, trends, profit by discount level, profit change by sub-category.
2. **Candidates:** a sub-category × market heatmap; adjustable screening rules (minimum orders, units above the cap) feed a ranked shortlist.
3. **Unit economics:** rebuilds list price from Sales ÷ (1 − Discount) and implied cost from Sales − Profit, then shows profit per unit before and after a discount cap.
4. **Decision:** a volume-loss simulator. Sliders for the cap and the share of units lost drive a sensitivity curve, a pilot verdict and stop rules.
5. **Recommendation:** the approval request on one page.

## Key findings
- Order lines discounted above 20% were **19.8% of 2024 revenue ($853K) and lost $254K**. They grew 31%, faster than total sales.
- Orders at 20% or less kept a 22% margin in both years, and shipping stayed at 11% of sales. The margin decline came from the growing share of deep discounts.
- Losses were concentrated in EMEA: Storage (−$15.5K, 214 orders), Bookcases (−$14.6K, 69 orders) and Tables (−$14.5K, 34 orders), each growing every year from 2021 to 2024.
- A 20% cap turns Storage EMEA's affected units from a **$24.40 loss to a $3.17 profit** per unit.
- Profit improves at any level of volume loss, because those lines were losing money. **Revenue** is the binding constraint: it holds up to 38.4% unit loss for Storage, 45.5% for Bookcases and 34.8% for Tables.

## Recommendation
Run a one-quarter pilot with a 20% discount cap on Storage and Bookcases in EMEA, with a comparison group on current discounts. Expand only where profit rises and sales hold. Defer Tables because of its small order count and narrow revenue margin.

## Limitations
- History shows where losses happened, not why; deep discounts may sit on clearance stock.
- Cost per unit is held constant and basket effects are not modelled: customers behind the Storage orders made about $91.6K of profit on other products in 2024.
- At finer granularity losses start above 25%, not 20%; 20% was kept because it is where the affected units become profitable.
