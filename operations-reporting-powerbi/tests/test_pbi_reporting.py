"""Tests for the Power BI operations-reporting dataset and reference KPIs."""

import re
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pbi_expected_kpis as kpi  # noqa: E402
import pbi_generate_data as gen  # noqa: E402


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    out = tmp_path_factory.mktemp("data")
    truth = gen.build(out)
    return truth, kpi.load(out)


def test_star_schema_keys_are_valid(built):
    _, d = built
    c = d["case"]
    assert c["case_id"].is_unique
    assert set(c["client_id"]) <= set(d["client"]["client_id"])
    assert set(c["investigator_id"]) <= set(d["investigator"]["investigator_id"])
    assert set(c["service_id"]) <= set(d["service"]["service_id"])
    assert set(d["invoice"]["case_id"]) <= set(c["case_id"])


def test_no_case_before_investigator_hire_or_closed_before_opened(built):
    _, d = built
    m = d["case"].merge(d["investigator"], on="investigator_id")
    assert (m["open_date"] >= m["hire_date"]).all()
    closed = d["case"].dropna(subset=["close_date"])
    assert (closed["close_date"] >= closed["open_date"]).all()


def test_open_cases_have_no_financials(built):
    _, d = built
    open_ = d["case"][d["case"]["close_date"].isna()]
    assert len(open_) > 0 and open_["revenue"].isna().all() and open_["qa_score"].isna().all()


def test_reconciliation_recovers_every_injected_defect(built):
    truth, d = built
    rec = kpi.reconciliation(d)
    assert rec["_ids"]["unbilled"] == truth["truth"]["missing_case_ids"]
    assert rec["_ids"]["duplicate"] == truth["truth"]["duplicate_case_ids"]
    assert rec["_ids"]["mismatch"] == truth["truth"]["mismatch_case_ids"]


def test_core_kpis_are_consistent(built):
    _, d = built
    k = kpi.core_kpis(d)
    assert k["Closed Cases"] + k["Open Cases"] == k["Total Cases"]
    assert k["Gross Margin"] == pytest.approx(k["Total Revenue"] - k["Total Cost"], abs=0.01)
    assert 0 < k["Utilization %"] < 1 and 0 < k["On-Time %"] < 1


def test_months_active_matches_dax_datediff():
    assert kpi.months_active(pd.Timestamp("2020-05-01")) == 21           # whole period
    assert kpi.months_active(pd.Timestamp("2026-09-15")) == 1            # hired in last month
    assert kpi.months_active(pd.Timestamp("2025-12-31")) == 10           # Dec 2025 .. Sep 2026


def test_time_intelligence_compares_same_months():
    d = {"case": pd.DataFrame({
        "open_date": pd.to_datetime(["2025-02-01", "2025-11-01", "2026-03-01"]),
        "close_date": pd.to_datetime(["2025-02-10", "2025-11-10", "2026-03-10"]),
        "revenue": [100.0, 999.0, 150.0]})}
    t = kpi.time_intelligence(d)
    assert t["Revenue PY YTD (2025)"] == 100.0        # November 2025 excluded
    assert t["Revenue YoY %"] == pytest.approx(0.5)


def test_every_reference_kpi_has_a_dax_measure():
    dax = (ROOT / "powerbi" / "measures.dax").read_text()
    defined = set(re.findall(r"^([A-Za-z][\w %\-]*?) =", dax, flags=re.M))
    needed = {"Total Cases", "Closed Cases", "Open Cases", "Total Revenue", "Total Cost", "Gross Margin", "Margin %",
              "Avg Turnaround Days", "On-Time %", "Success Rate", "Avg QA Score", "Total Hours",
              "Capacity Hours", "Utilization %", "Revenue YTD", "Revenue PY YTD", "Revenue YoY %",
              "Cases Opened", "Invoiced Amount", "Billing Variance", "Unbilled Closed Cases",
              "Unbilled Revenue", "Cases Billed More Than Once", "Cases With Amount Mismatch"}
    assert needed <= defined, needed - defined


def test_no_investigator_is_booked_over_capacity(built):
    # regression: an earlier generator piled backlog onto new hires; the Power BI
    # utilization page showed them at 117-156% of capacity
    _, d = built
    cap = d["investigator"].set_index("investigator_id")["hire_date"].map(kpi.months_active) * 160
    util = d["case"].groupby("investigator_id")["hours"].sum() / cap
    assert util.max() < 1.0
