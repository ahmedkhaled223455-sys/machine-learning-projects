# Operations reporting in Power BI — star schema, DAX, and billing reconciliation

An operations and finance dashboard for a (simulated) nationwide
investigations firm: case volume, revenue and margin by line of business,
turnaround and on-time delivery, investigator utilization, and a
**reconciliation page that checks the case system against the billing
system record by record**.

The point is not just the visuals. Every DAX measure has an **expected
value computed independently in Python** (`results/expected_kpis.md`), so
the report can be verified the way finance numbers should be: if a measure
and its reference disagree, the model or the measure is wrong.

## Data model (star schema)

```
            Client ──┐
      Investigator ──┼──< Cases >── Date      (active: close_date; inactive: open_date)
           Service ──┘      │
                            └──< Invoices     (billing-system extract)
```

| table | rows | grain |
|---|---:|---|
| `Cases` (`data/fact_case.csv`) | 6,000 | one case: dates, hours, revenue, cost, outcome, QA score |
| `Invoices` (`data/fact_invoice.csv`) | 5,818 | one invoice line |
| `Client` / `Investigator` / `Service` | 40 / 30 / 4 | dimensions |
| `Date` | 638 | DAX calendar, Jan 2025 – Sep 2026 |

The billing extract contains realistic defects on purpose: 40 closed cases
never invoiced, 15 cases billed twice, and 25 invoices with the wrong
amount. The reconciliation measures find all of them (checked in tests).

## What's in `powerbi/`

| file | use |
|---|---|
| `power_query.m` | Power Query (M) for each table with explicit types and a `DataFolder` parameter |
| `date_table.dax` | calculated date table (ends 2026-09-30 so YTD vs prior-year compares the same months) |
| `measures.dax` | 27 measures plus a calculated column: volume, financials, `TOTALYTD` / `SAMEPERIODLASTYEAR`, `USERELATIONSHIP`, `RANKX`, `DIVIDE`, reconciliation with context transition, a row-level status flag |
| `verify_measures.dax` | `EVALUATE` queries for DAX query view that print every measure to compare with `results/expected_kpis.md` |

## Report pages

1. **Executive overview** — cards (Total Revenue, Gross Margin, Margin %, Revenue YoY %, Open Cases), revenue by month (line), revenue by line of business (bar with Revenue Share %).
2. **Operations** — cases opened vs closed by month, Avg Turnaround Days and On-Time % by service, Success Rate by service, Avg QA Score.
3. **Investigators** — table with Utilization %, Revenue, Investigator Revenue Rank, Success Rate; slicer by region.
4. **Billing reconciliation** — cards (Invoiced Amount, Billing Variance, Unbilled Closed Cases, Cases Billed More Than Once, Cases With Amount Mismatch) and a case-level table filtered to `Reconciliation Status <> "OK"`.

## Reference values (selection)

| measure | expected |
|---|---:|
| Total Revenue | 6,263,874.90 |
| Margin % | 45.53% |
| On-Time % | 72.63% |
| Utilization % | 70.39% |
| Revenue YoY % (Jan–Sep 2026 vs 2025) | 36.55% |
| Unbilled Closed Cases / Revenue | 40 / 44,390.13 |
| Billing Variance | −27,632.42 |

Full list: `results/expected_kpis.md`.

## What the dashboard caught

The first build of the Investigators page showed three investigators at
**117–156% utilization**. Tracing it back, the data generator had assigned
cases to investigators before their hire date and then pushed those cases'
open dates forward, piling a backlog onto new hires. The generator now only
assigns a case to someone already employed when it opens, and a regression
test keeps every investigator under 100% of capacity.

## Report

![Executive overview](results/page1_overview.png)
![Operations](results/page2_operations.png)
![Investigators](results/page3_investigators.png)
![Billing reconciliation](results/page4_reconciliation.png)

## Build it (Power BI Desktop, ~1–2 hours)

1. `python src/pbi_generate_data.py` and `python src/pbi_expected_kpis.py` (data and reference values are already committed).
2. **Parameter:** Home → Manage parameters → New: `DataFolder` (Text) = full path to `data\` with a trailing backslash.
3. **Queries:** Get data → Blank query → Advanced editor; paste each block from `power_query.m` and name the queries `Cases`, `Invoices`, `Client`, `Investigator`, `Service`. Close & apply.
4. **Date table:** Modeling → New table → paste `date_table.dax`; Table tools → Mark as date table → `Date`. Sort `Month` by `Month Number`.
5. **Relationships** (Model view), all single direction, many-to-one:
   `Cases[client_id] → Client`, `Cases[investigator_id] → Investigator`, `Cases[service_id] → Service`,
   `Cases[close_date] → Date[Date]` (active), `Cases[open_date] → Date[Date]` (**inactive**),
   `Invoices[case_id] → Cases[case_id]`.
6. **Measures:** create the calculated column `Investigator[Months Active]`, then each measure in `measures.dax` (format % measures as percentages, money as currency).
7. **Verify:** DAX query view → paste `verify_measures.dax` → run. Every value must match `results/expected_kpis.md`.
8. Build the four pages above, save as `operations_reporting.pbix`, and add screenshots to `results/`.

## Tests

`python -m pytest tests -v` — 9 tests: referential integrity of the star
schema, no case opened before its investigator was hired, open cases carry
no financials, reconciliation recovers **exactly** the injected defects, KPI
identities hold, the `Months Active` logic matches DAX `DATEDIFF`, YTD vs
prior year compares the same months, every reference KPI has a DAX
measure, and no investigator is booked over capacity. Four deliberate code mutations (wrong reconciliation filter,
off-by-one months, full-year prior period, inner instead of left join) are
each caught.

## Limits

Simulated data with a simple cost model; one billing system; no row-level
security or incremental refresh. The `.pbix` file is built by hand in Power
BI Desktop from the files here (Power BI Desktop is Windows-only and isn't
run in CI); CI checks the data and the reference values.
