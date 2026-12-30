import os
import sqlite3
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from contracts import SEGMENTS, INSPECTIONS, render, validation_sql  # noqa: E402
from segment_risk import RiskModel, roc_auc, budget_metrics  # noqa: E402


def _run(con, contract, rows, parents=None):
    df = pd.DataFrame(rows)
    df["_ingest_row"] = range(len(df))
    df.to_sql(f"bronze_{contract.table}", con, index=False)
    if parents is not None:
        pd.DataFrame({"segment_id": parents}).to_sql("silver_segments", con, index=False)
    return pd.read_sql(validation_sql(contract, "sqlite", f"bronze_{contract.table}"), con)


SEG = dict(segment_id="SEG-00001", install_year="1990", coating_type="FBE", soil_corrosivity="0.5",
           wall_thickness_mm="7.92", outer_diameter_in="16", lon="-95", lat="29")


def test_good_segment_passes():
    out = _run(sqlite3.connect(":memory:"), SEGMENTS, [SEG])
    assert out["_failed_rules"].iloc[0] == ""


def test_wall_thickness_in_inches_is_quarantined():
    out = _run(sqlite3.connect(":memory:"), SEGMENTS, [{**SEG, "wall_thickness_mm": "0.312"}])
    assert "wall_thickness_mm_plausible" in out["_failed_rules"].iloc[0]


def test_null_counts_as_failure_not_pass():
    out = _run(sqlite3.connect(":memory:"), SEGMENTS, [{**SEG, "install_year": None}])
    assert "install_year_valid" in out["_failed_rules"].iloc[0]


def test_duplicate_key_keeps_first_arrival():
    out = _run(sqlite3.connect(":memory:"), SEGMENTS, [SEG, SEG]).sort_values("_ingest_row")
    assert list(out["_failed_rules"]) == ["", "duplicate_key;"]


def test_orphan_inspection_fails_reference_check():
    row = dict(anomaly_id="A1", segment_id="SEG-99999", inspection_date="2023-05-01", depth_pct_wt="30",
               length_mm="20", clock_position="6", feature_type="external")
    out = _run(sqlite3.connect(":memory:"), INSPECTIONS, [row], parents=["SEG-00001"])
    assert "references_segments" in out["_failed_rules"].iloc[0]


def test_bad_date_and_depth_both_reported():
    row = dict(anomaly_id="A1", segment_id="SEG-00001", inspection_date="2023-13-45", depth_pct_wt="120",
               length_mm="20", clock_position="6", feature_type="external")
    out = _run(sqlite3.connect(":memory:"), INSPECTIONS, [row], parents=["SEG-00001"])
    rules = out["_failed_rules"].iloc[0]
    assert "date_valid" in rules and "depth_0_100" in rules


def test_spark_rendering_uses_null_safe_casts():
    sql = render("{num:depth_pct_wt} > 0 AND {date:inspection_date} IS NOT NULL", "spark")
    assert "try_cast(b.depth_pct_wt AS DOUBLE)" in sql and "try_to_timestamp" in sql


def test_roc_auc_matches_known_values():
    y = np.array([0, 0, 1, 1])
    assert roc_auc(y, np.array([0.1, 0.4, 0.35, 0.8])) == 0.75
    assert roc_auc(y, np.array([0.5, 0.5, 0.5, 0.5])) == 0.5


def test_budget_metrics():
    m = budget_metrics(np.array([1, 0, 1, 0, 0]), np.array([0.9, 0.8, 0.7, 0.1, 0.2]), 0.4)
    assert m["digs"] == 2 and m["hits"] == 1 and m["recall"] == 0.5


def test_model_learns_separable_signal():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 2))
    y = (X[:, 0] + 0.2 * rng.normal(size=400) > 0).astype(int)
    p = RiskModel().fit(X, y).predict_proba(X)
    assert roc_auc(y, p) > 0.95
