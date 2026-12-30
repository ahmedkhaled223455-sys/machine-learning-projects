"""Run the full medallion pipeline locally on SQLite (no Spark needed).

bronze  raw CSVs loaded as strings + ingestion metadata (nothing dropped)
silver  data contracts applied; passing rows typed and deduplicated,
        failing rows written to quarantine tables with the rules they broke
gold    segment-level features + label, and a KPI table
model   from-scratch logistic regression vs. two operator baselines,
        evaluated under a dig budget

The Databricks notebooks in ../notebooks run the same contract SQL and gold SQL
on Spark with Delta tables; this script is what CI runs.
"""
from __future__ import annotations

import json
import os
import sqlite3
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from contracts import CONTRACTS, typed_select_sql, validation_sql  # noqa: E402
from gold import FEATURES, GOLD_SQL, KPI_SQL, LABEL  # noqa: E402
from segment_risk import RiskModel, budget_metrics, roc_auc, stratified_split  # noqa: E402

HERE = os.path.dirname(__file__)
RAW = os.path.join(HERE, "..", "data", "raw")
RESULTS = os.path.join(HERE, "..", "results")
SEED = 11


def load_bronze(con: sqlite3.Connection) -> dict:
    counts = {}
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    for c in CONTRACTS:
        df = pd.read_csv(os.path.join(RAW, f"{c.table}.csv"), dtype=str, keep_default_na=True)
        df["_ingest_row"] = np.arange(len(df))
        df["_source_file"] = f"{c.table}.csv"
        df["_ingested_at"] = now
        df.to_sql(f"bronze_{c.table}", con, index=False, if_exists="replace")
        counts[c.table] = len(df)
    return counts


def build_silver(con: sqlite3.Connection) -> dict:
    report = {}
    for c in CONTRACTS:  # order matters: segments before tables that reference them
        con.execute(f"DROP TABLE IF EXISTS checked_{c.table}")
        con.execute(f"CREATE TABLE checked_{c.table} AS " + validation_sql(c, "sqlite", f"bronze_{c.table}"))
        con.execute(f"DROP TABLE IF EXISTS silver_{c.table}")
        con.execute(f"CREATE TABLE silver_{c.table} AS " + typed_select_sql(c, "sqlite", f"checked_{c.table}"))
        con.execute(f"DROP TABLE IF EXISTS quarantine_{c.table}")
        con.execute(f"CREATE TABLE quarantine_{c.table} AS SELECT * FROM checked_{c.table} WHERE _failed_rules <> ''")
        q = pd.read_sql(f"SELECT _failed_rules FROM quarantine_{c.table}", con)
        by_rule = {}
        for s in q["_failed_rules"]:
            for r in filter(None, s.split(";")):
                by_rule[r] = by_rule.get(r, 0) + 1
        n_silver = con.execute(f"SELECT COUNT(*) FROM silver_{c.table}").fetchone()[0]
        report[c.table] = {"silver_rows": n_silver, "quarantined_rows": len(q), "failures_by_rule": by_rule}
    con.commit()
    return report


def score_contracts(con: sqlite3.Connection) -> dict:
    """Did quarantine catch every injected defect? (ground truth used only here)"""
    log = pd.read_csv(os.path.join(RAW, "..", "injected_defects.csv"))
    keys = {
        "segments": pd.read_sql("SELECT segment_id AS k FROM quarantine_segments", con)["k"],
        "inspections": pd.read_sql("SELECT anomaly_id AS k FROM quarantine_inspections", con)["k"],
        "cp_readings": pd.read_sql("SELECT segment_id || '|' || survey_date AS k FROM quarantine_cp_readings", con)["k"],
    }
    out = {}
    for (table, defect), g in log.groupby(["table", "defect"]):
        caught = g["record_key"].isin(set(keys[table])).sum()
        out[f"{table}:{defect}"] = {"injected": len(g), "caught": int(caught)}
    total = sum(v["injected"] for v in out.values())
    caught = sum(v["caught"] for v in out.values())
    return {"by_defect": out, "overall_recall": caught / total}


def train_and_evaluate(gold: pd.DataFrame) -> dict:
    X = gold[FEATURES].to_numpy(float)
    y = gold[LABEL].to_numpy(int)
    tr, te = stratified_split(y, test_frac=0.3, seed=SEED)
    model = RiskModel(l2=1.0).fit(X[tr], y[tr])
    p = model.predict_proba(X[te])
    yte = y[te]
    g = gold.iloc[te]
    scores = {
        "risk_model": p,
        "baseline_last_ili_depth": g["ili18_max_depth"].to_numpy(float),  # re-dig where the last run was worst
        "baseline_age": g["age_at_2018"].fillna(0).to_numpy(float),       # dig the oldest pipe first
    }
    res = {"n_train": int(len(tr)), "n_test": int(len(te)), "positive_rate": float(y.mean()), "models": {}}
    for name, s in scores.items():
        res["models"][name] = {"roc_auc": round(roc_auc(yte, s), 3),
                               "budget_10pct": budget_metrics(yte, s, 0.10),
                               "budget_20pct": budget_metrics(yte, s, 0.20)}
    res["coefficients_standardized"] = {f: round(float(w), 3) for f, w in zip(FEATURES, model.w_)}
    return res


def main():
    os.makedirs(RESULTS, exist_ok=True)
    con = sqlite3.connect(":memory:")
    bronze = load_bronze(con)
    silver = build_silver(con)
    contracts = score_contracts(con)
    gold = pd.read_sql(GOLD_SQL, con)
    kpis = pd.read_sql(KPI_SQL, con)
    ml = train_and_evaluate(gold)
    out = {"bronze_rows": bronze, "silver": silver, "contract_scoring": contracts,
           "gold_rows": len(gold), "ml": ml}
    with open(os.path.join(RESULTS, "pipeline_results.json"), "w") as f:
        json.dump(out, f, indent=2, default=float)
    kpis.to_csv(os.path.join(RESULTS, "kpi_by_coating.csv"), index=False)

    print("bronze rows:", bronze)
    for t, r in silver.items():
        print(f"silver {t}: {r['silver_rows']} kept, {r['quarantined_rows']} quarantined {r['failures_by_rule']}")
    print(f"contracts caught {contracts['overall_recall']:.1%} of injected defects")
    print(f"gold: {len(gold)} segments, positive rate {ml['positive_rate']:.1%}")
    for name, m in ml["models"].items():
        b = m["budget_10pct"]
        print(f"  {name:26s} AUC {m['roc_auc']:.3f} | top-10% digs catch {b['hits']}/{int(b['hits']/b['recall']) if b['recall'] else 0}"
              f" ({b['recall']:.0%} recall, {b['precision']:.0%} precision)")


if __name__ == "__main__":
    main()
