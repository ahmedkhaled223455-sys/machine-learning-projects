"""Compute the reference values every Power BI measure must reproduce.

Each function mirrors one DAX measure in powerbi/measures.dax, with the same
definition (same filters, same date column, same denominator). After building
the report, put these numbers next to the visuals: if a DAX measure disagrees,
the model or the measure is wrong. This is the reconciliation step that keeps a
dashboard honest.
"""

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA, RESULTS = ROOT / "data", ROOT / "results"
PERIOD_START, PERIOD_END = pd.Timestamp("2025-01-01"), pd.Timestamp("2026-09-30")


def load(data_dir=DATA):
    d = {
        "client": pd.read_csv(data_dir / "dim_client.csv"),
        "investigator": pd.read_csv(data_dir / "dim_investigator.csv", parse_dates=["hire_date"]),
        "service": pd.read_csv(data_dir / "dim_service.csv"),
        "case": pd.read_csv(data_dir / "fact_case.csv", parse_dates=["open_date", "close_date"]),
        "invoice": pd.read_csv(data_dir / "fact_invoice.csv", parse_dates=["invoice_date"]),
    }
    c = d["case"]
    c["activity_obtained"] = c["activity_obtained"].map({True: True, False: False, "True": True, "False": False})
    return d


def months_active(hire_date):
    """DAX: DATEDIFF(MAX(hire_date, DATE(2025,1,1)), DATE(2026,9,30), MONTH) + 1"""
    start = max(hire_date, PERIOD_START)
    return (PERIOD_END.year - start.year) * 12 + (PERIOD_END.month - start.month) + 1


def core_kpis(d):
    c = d["case"]
    closed = c.dropna(subset=["close_date"])
    turnaround = (closed["close_date"] - closed["open_date"]).dt.days
    revenue, cost = closed["revenue"].sum(), closed["cost"].sum()
    capacity = sum(months_active(h) * cap for h, cap in
                   zip(d["investigator"]["hire_date"], d["investigator"]["monthly_capacity_hours"]))
    return {
        "Total Cases": int(len(c)),
        "Closed Cases": int(len(closed)),
        "Open Cases": int(c["close_date"].isna().sum()),
        "Revenue": round(float(revenue), 2),
        "Cost": round(float(cost), 2),
        "Gross Margin": round(float(revenue - cost), 2),
        "Margin %": round(float((revenue - cost) / revenue), 4),
        "Avg Turnaround Days": round(float(turnaround.mean()), 2),
        "On-Time %": round(float((turnaround <= closed["due_days"]).mean()), 4),
        "Success Rate": round(float(closed["activity_obtained"].astype(bool).mean()), 4),
        "Avg QA Score": round(float(closed["qa_score"].mean()), 2),
        "Total Hours": round(float(c["hours"].sum()), 1),
        "Capacity Hours": int(capacity),
        "Utilization %": round(float(c["hours"].sum() / capacity), 4),
    }


def time_intelligence(d):
    """Revenue by close date: Jan-Sep 2026 vs the same period of 2025 (TOTALYTD / SAMEPERIODLASTYEAR)."""
    closed = d["case"].dropna(subset=["close_date"])
    ytd = closed.loc[(closed["close_date"] >= "2026-01-01") & (closed["close_date"] <= "2026-09-30"), "revenue"].sum()
    py = closed.loc[(closed["close_date"] >= "2025-01-01") & (closed["close_date"] <= "2025-09-30"), "revenue"].sum()
    opened_2026 = int(((d["case"]["open_date"] >= "2026-01-01") & (d["case"]["open_date"] <= "2026-09-30")).sum())
    return {"Revenue YTD (2026)": round(float(ytd), 2), "Revenue PY YTD (2025)": round(float(py), 2),
            "Revenue YoY %": round(float(ytd / py - 1), 4), "Cases Opened YTD (2026)": opened_2026}


def breakdowns(d):
    closed = d["case"].dropna(subset=["close_date"]).merge(d["client"], on="client_id") \
        .merge(d["service"][["service_id", "service"]], on="service_id")
    total = closed["revenue"].sum()
    by_line = closed.groupby("line_of_business").agg(revenue=("revenue", "sum"), cost=("cost", "sum"))
    by_line["margin_pct"] = (by_line["revenue"] - by_line["cost"]) / by_line["revenue"]
    by_line["share_of_revenue"] = by_line["revenue"] / total
    by_service = closed.groupby("service").agg(cases=("case_id", "count"), revenue=("revenue", "sum"),
                                               success_rate=("activity_obtained", "mean"))
    top_inv = closed.groupby("investigator_id")["revenue"].sum().sort_values(ascending=False).head(5)
    return {"by_line_of_business": by_line.round(4).reset_index().to_dict("records"),
            "by_service": by_service.round(4).reset_index().to_dict("records"),
            "top_5_investigators_by_revenue": [{"investigator_id": k, "revenue": round(float(v), 2)}
                                               for k, v in top_inv.items()]}


def reconciliation(d):
    """Case system vs billing system, record by record."""
    closed = d["case"].dropna(subset=["close_date"])[["case_id", "revenue"]]
    inv = d["invoice"]
    per_case = inv.groupby("case_id").agg(invoiced=("amount", "sum"), n_invoices=("invoice_id", "count"))
    m = closed.merge(per_case, on="case_id", how="left")
    unbilled = m[m["n_invoices"].isna()]
    dupes = m[m["n_invoices"] > 1]
    single = m[m["n_invoices"] == 1]
    mismatched = single[(single["invoiced"] - single["revenue"]).abs() > 0.01]
    return {
        "Invoiced Amount": round(float(inv["amount"].sum()), 2),
        "Billing Variance (Invoiced - Revenue)": round(float(inv["amount"].sum() - closed["revenue"].sum()), 2),
        "Unbilled Closed Cases": int(len(unbilled)),
        "Unbilled Revenue": round(float(unbilled["revenue"].sum()), 2),
        "Cases Billed More Than Once": int(len(dupes)),
        "Cases With Amount Mismatch": int(len(mismatched)),
        "_ids": {"unbilled": sorted(unbilled["case_id"]), "duplicate": sorted(dupes["case_id"]),
                 "mismatch": sorted(mismatched["case_id"])},
    }


def main():
    d = load()
    out = {"core": core_kpis(d), "time_intelligence": time_intelligence(d),
           "breakdowns": breakdowns(d), "reconciliation": reconciliation(d)}
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "expected_kpis.json").write_text(json.dumps(out, indent=2, default=str))
    lines = ["# Expected values for the Power BI measures", "",
             "Generated by `python src/pbi_expected_kpis.py`. Each DAX measure must match.", "",
             "| Measure | Expected |", "|---|---:|"]
    for section in ("core", "time_intelligence", "reconciliation"):
        for k, v in out[section].items():
            if k.startswith("_"):
                continue
            lines.append(f"| {k} | {v:,.4f} |" if isinstance(v, float) and abs(v) < 1 else f"| {k} | {v:,} |")
    lines += ["", "## Revenue by line of business (closed cases)", "", "| Line | Revenue | Margin % | Share |", "|---|---:|---:|---:|"]
    for r in out["breakdowns"]["by_line_of_business"]:
        lines.append(f"| {r['line_of_business']} | {r['revenue']:,.2f} | {r['margin_pct']:.4f} | {r['share_of_revenue']:.4f} |")
    lines += ["", "## By service line (closed cases)", "", "| Service | Cases | Revenue | Success rate |", "|---|---:|---:|---:|"]
    for r in out["breakdowns"]["by_service"]:
        lines.append(f"| {r['service']} | {r['cases']:,} | {r['revenue']:,.2f} | {r['success_rate']:.4f} |")
    (RESULTS / "expected_kpis.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
