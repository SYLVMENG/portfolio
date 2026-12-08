# Next stop: reliability. Where TTC subway delays grew in summer 2026

An interactive Tableau dashboard that helps City of Toronto executives decide which subway delay problems to investigate first.

**Data:** TTC Subway Delay Data, City of Toronto Open Data Portal; June–August 2025 vs June–August 2026; Lines 1, 2 and 4 · **Tools:** Tableau (parameter actions, dynamic zone visibility, custom line schematic), Python (pandas) for data preparation

## The business question
Network-wide delay minutes fell 7.0% year over year. Where did delays still grow, and which problems could one team own and fix?

## Approach
- **Unit of analysis: a station–issue pair**, such as Kipling on Line 2 with one delay code. A pair points to one place and one cause, so it can be assigned to one team.
- **Preparation:** matched each delay record to a station by exact name or alias, excluded ambiguous locations, grouped records into **1,611 pairs**.
- **Screening rule:** flag a pair when its summer total rose, at least two of three months rose, and it had at least five events in 2026. **66 pairs qualify**; 29 rose in all three months.
- **Robustness toggle:** removes each year's single longest event, to test whether one incident drives a result.
- **Design:** a KPI band, two entry modes (explore by station on a line schematic, or rank the top 12 issues), an investigation ticket per pair, and an evidence layer with monthly bars and event durations.

## Key findings
- **Delays became more frequent but shorter.** Minutes fell from 14,757 to 13,723 (−7.0%); events rose from 1,983 to 2,231 (+12.5%); mean event length fell from 7.4 to 6.2 minutes.
- **Line 2 was the only line that worsened:** minutes +4.9%, events +23.8%, while Line 1 fell 10.7% and Line 4 fell 46.9%. The network improvement hid a Line 2 problem.
- **Both Line 2 terminals led the ranking.** Kennedy had 10 flagged pairs and its events nearly doubled (69 → 134). Kipling held rank 1: one pair rose from 44 to 99 minutes and stayed up after the robustness check.
- **Causes cluster by line.** 7 of 10 flagged "medical aid refused" pairs were on Line 2; all 13 flagged "passenger alarm, no fault found" pairs were on Line 1.

## Recommendations
1. Review terminal operations at Kennedy and Kipling, including crew change and departure procedures.
2. Shorten medical-aid refusal holds on Line 2 with a standard release protocol.
3. Target no-fault passenger alarms on Line 1 with signage and a faster reset routine.
4. Fix data gaps: map unmapped delay codes and correct station–line tags.

## Limitations
- Delay minutes measure train service, not passenger time lost.
- Three months in two years: 11 of the 66 flagged pairs had zero events in 2025, so some increases may fall back without action.
- The analysis locates problems; it does not prove their causes.
