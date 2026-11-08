"""Generate a star-schema dataset for an investigations firm's operations reporting.

Tables (CSV in data/):
  dim_client        - insurance clients and line of business
  dim_investigator  - field investigators, region, hire date, monthly capacity
  dim_service       - service lines with hourly bill and cost rates
  fact_case         - one row per case: dates, hours, revenue, cost, outcome, QA
  fact_invoice      - billing-system extract, with realistic discrepancies injected
                      (missing invoices, duplicates, amount mismatches) so the
                      reconciliation page has something real to find.

Everything is seeded, so the expected KPI values are reproducible.
"""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SEED = 7

REGIONS = ["Northeast", "Southeast", "Midwest", "Southwest", "West"]
LINES = ["Workers' Comp", "Liability", "Disability"]
SERVICES = [  # name, bill rate $/h, cost rate $/h, typical hours
    ("Surveillance", 95.0, 52.0, 14.0),
    ("Claims Investigation", 110.0, 60.0, 9.0),
    ("Net-Sweep", 85.0, 38.0, 4.0),
    ("Remote Surveillance", 70.0, 30.0, 10.0),
]
START, END = pd.Timestamp("2025-01-01"), pd.Timestamp("2026-09-30")


def make_dimensions(rng):
    clients = pd.DataFrame({
        "client_id": [f"C{i:03d}" for i in range(1, 41)],
        "client_name": [f"Carrier {i:02d}" for i in range(1, 41)],
        "line_of_business": rng.choice(LINES, 40, p=[0.5, 0.3, 0.2]),
        "region": rng.choice(REGIONS, 40),
    })
    hire = START - pd.to_timedelta(rng.integers(30, 2000, 30), unit="D")
    late = rng.random(30) < 0.15                       # some hired during the period
    hire = hire.where(~late, START + pd.to_timedelta(rng.integers(30, 450, 30), unit="D"))
    investigators = pd.DataFrame({
        "investigator_id": [f"I{i:03d}" for i in range(1, 31)],
        "investigator_name": [f"Investigator {i:02d}" for i in range(1, 31)],
        "region": rng.choice(REGIONS, 30),
        "hire_date": hire.normalize(),
        "monthly_capacity_hours": 160,
    })
    services = pd.DataFrame(SERVICES, columns=["service", "bill_rate", "cost_rate", "typical_hours"])
    services.insert(0, "service_id", [f"S{i}" for i in range(1, len(SERVICES) + 1)])
    return clients, investigators, services


def make_cases(rng, clients, investigators, services, n=6000):
    days = (END - START).days
    # case volume grows over the period
    t = rng.random(n) ** 0.85                          # skew toward later dates
    opened = START + pd.to_timedelta((t * days).astype(int), unit="D")
    svc = services.sample(n, replace=True, weights=[0.45, 0.25, 0.2, 0.1], random_state=SEED).reset_index(drop=True)
    cli = clients.sample(n, replace=True, random_state=SEED + 1).reset_index(drop=True)
    opened = pd.Series(opened[:n]).reset_index(drop=True)
    # assign each case to an investigator already employed when it opened
    # (an earlier version pushed open dates forward instead, which piled a
    # backlog onto new hires -- the Power BI utilization page exposed it at >100%)
    hires = investigators["hire_date"].values
    pick = [rng.choice(np.flatnonzero(hires <= d)) for d in opened.values]
    inv = investigators.iloc[pick].reset_index(drop=True)
    hours = np.round(svc["typical_hours"] * rng.lognormal(0, 0.35, n), 1)
    turnaround = np.maximum(1, np.round(rng.gamma(3.0, 4.0, n) + 0.4 * hours)).astype(int)
    closed = opened + pd.to_timedelta(turnaround, unit="D")
    still_open = closed > END
    rush = rng.random(n) < 0.08
    revenue = np.round(hours * svc["bill_rate"] * np.where(rush, 1.25, 1.0), 2)
    cost = np.round(hours * svc["cost_rate"] + rng.normal(25, 8, n).clip(0), 2)
    p_success = svc["service"].map({"Surveillance": 0.62, "Claims Investigation": 0.78,
                                    "Net-Sweep": 0.55, "Remote Surveillance": 0.48})
    success = rng.random(n) < p_success
    due_days = svc["service"].map({"Surveillance": 21, "Claims Investigation": 30,
                                   "Net-Sweep": 10, "Remote Surveillance": 21})
    qa = np.clip(np.round(rng.normal(88, 6, n)), 50, 100).astype(int)
    cases = pd.DataFrame({
        "case_id": [f"K{i:05d}" for i in range(1, n + 1)],
        "client_id": cli["client_id"],
        "investigator_id": inv["investigator_id"],
        "service_id": svc["service_id"],
        "open_date": opened.dt.normalize(),
        "close_date": closed.dt.normalize().where(~still_open),
        "due_days": due_days,
        "hours": hours,
        "rush": rush,
        "revenue": revenue,
        "cost": cost,
        "activity_obtained": pd.Series(success).astype(object),
        "qa_score": qa,
    })
    cases.loc[still_open, ["revenue", "cost", "qa_score", "activity_obtained"]] = [np.nan, np.nan, np.nan, np.nan]
    cases["qa_score"] = cases["qa_score"].astype("Int64")         # "96", not "96.0", in the CSV
    return cases.sort_values("open_date").reset_index(drop=True)


def make_invoices(rng, cases):
    closed = cases.dropna(subset=["close_date"]).copy()
    inv = pd.DataFrame({
        "invoice_id": [f"V{i:05d}" for i in range(1, len(closed) + 1)],
        "case_id": closed["case_id"].values,
        "invoice_date": (closed["close_date"] + pd.Timedelta(days=3)).values,
        "amount": closed["revenue"].values,
    })
    n = len(inv)
    missing = rng.choice(n, 40, replace=False)                      # never invoiced
    keep = np.setdiff1d(np.arange(n), missing)
    mism = rng.choice(keep, 25, replace=False)                      # wrong amount
    inv.loc[mism, "amount"] = np.round(inv.loc[mism, "amount"] * rng.choice([0.9, 1.1], 25), 2)
    dup = inv.loc[rng.choice(keep, 15, replace=False)].copy()        # billed twice
    dup["invoice_id"] = [f"V9{i:04d}" for i in range(len(dup))]
    out = pd.concat([inv.loc[keep], dup]).sort_values("invoice_date").reset_index(drop=True)
    truth = {"missing_case_ids": sorted(inv.loc[missing, "case_id"]),
             "mismatch_case_ids": sorted(inv.loc[mism, "case_id"]),
             "duplicate_case_ids": sorted(dup["case_id"])}
    return out, truth


def build(out_dir=DATA, seed=SEED):
    rng = np.random.default_rng(seed)
    clients, investigators, services = make_dimensions(rng)
    cases = make_cases(rng, clients, investigators, services)
    invoices, truth = make_invoices(rng, cases)
    out_dir.mkdir(parents=True, exist_ok=True)
    clients.to_csv(out_dir / "dim_client.csv", index=False)
    investigators.to_csv(out_dir / "dim_investigator.csv", index=False)
    services.to_csv(out_dir / "dim_service.csv", index=False)
    cases.to_csv(out_dir / "fact_case.csv", index=False)
    invoices.to_csv(out_dir / "fact_invoice.csv", index=False)
    return {"clients": clients, "investigators": investigators, "services": services,
            "cases": cases, "invoices": invoices, "truth": truth}


if __name__ == "__main__":
    t = build()
    print({k: len(v) for k, v in t.items() if hasattr(v, "__len__") and k != "truth"})
