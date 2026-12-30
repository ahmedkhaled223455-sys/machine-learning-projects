"""Data contracts for the silver layer, written once and run on two engines.

Each rule is a SQL boolean predicate. The same contract compiles to SQL for
SQLite (local runs and unit tests) and Spark SQL (Databricks), so the checks
that run in CI are the checks that run in the lakehouse. A row that fails any
rule -- or whose predicate evaluates to NULL -- goes to quarantine with the
names of the rules it failed; it is never silently dropped or "fixed".

Placeholders in predicates:
  {num:col}   numeric cast that returns NULL on bad input (SQLite CAST / Spark try_cast)
  {date:col}  date parse that returns NULL on bad input
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

ALLOWED_COATINGS = ("FBE", "coal_tar", "tape", "polyethylene")


@dataclass(frozen=True)
class Rule:
    name: str
    predicate: str


@dataclass(frozen=True)
class Contract:
    table: str
    key: tuple[str, ...]
    columns: dict[str, str]                # column -> type in silver (STRING, INT, DOUBLE)
    rules: tuple[Rule, ...]
    references: dict[str, str] = field(default_factory=dict)  # column -> "silver_table.column"


SEGMENTS = Contract(
    table="segments",
    key=("segment_id",),
    columns={"segment_id": "STRING", "install_year": "INT", "coating_type": "STRING",
             "soil_corrosivity": "DOUBLE", "wall_thickness_mm": "DOUBLE",
             "outer_diameter_in": "DOUBLE", "lon": "DOUBLE", "lat": "DOUBLE"},
    rules=(
        Rule("segment_id_present", "segment_id IS NOT NULL AND segment_id LIKE 'SEG-%'"),
        Rule("install_year_valid", "{num:install_year} BETWEEN 1900 AND 2026"),
        Rule("coating_known", "coating_type IN (" + ", ".join(f"'{c}'" for c in ALLOWED_COATINGS) + ")"),
        Rule("soil_index_0_1", "{num:soil_corrosivity} BETWEEN 0 AND 1"),
        # wall thickness in mm for line pipe: values < 3 are almost always inches entered by mistake
        Rule("wall_thickness_mm_plausible", "{num:wall_thickness_mm} BETWEEN 3 AND 40"),
        Rule("diameter_plausible", "{num:outer_diameter_in} BETWEEN 2 AND 60"),
    ),
)

INSPECTIONS = Contract(
    table="inspections",
    key=("anomaly_id",),
    columns={"anomaly_id": "STRING", "segment_id": "STRING", "inspection_date": "STRING",
             "depth_pct_wt": "DOUBLE", "length_mm": "DOUBLE", "clock_position": "INT",
             "feature_type": "STRING"},
    rules=(
        Rule("date_valid", "{date:inspection_date} IS NOT NULL"),
        Rule("depth_0_100", "{num:depth_pct_wt} > 0 AND {num:depth_pct_wt} <= 100"),
        Rule("length_positive", "{num:length_mm} > 0"),
        Rule("clock_1_12", "{num:clock_position} BETWEEN 1 AND 12"),
        Rule("feature_type_known", "feature_type IN ('external', 'internal')"),
    ),
    references={"segment_id": "segments.segment_id"},
)

CP_READINGS = Contract(
    table="cp_readings",
    key=("segment_id", "survey_date"),
    columns={"segment_id": "STRING", "survey_date": "STRING", "pipe_to_soil_mv": "DOUBLE"},
    rules=(
        Rule("date_valid", "{date:survey_date} IS NOT NULL"),
        # protected steel reads negative vs. Cu/CuSO4; a positive value is a sign/lead error
        Rule("potential_negative_range", "{num:pipe_to_soil_mv} BETWEEN -2500 AND -100"),
    ),
    references={"segment_id": "segments.segment_id"},
)

CONTRACTS = (SEGMENTS, INSPECTIONS, CP_READINGS)

_ENGINES = {
    "sqlite": {"num": "CAST({c} AS REAL)", "date": "date({c})",
               "INT": "CAST({c} AS INTEGER)", "DOUBLE": "CAST({c} AS REAL)", "STRING": "{c}"},
    "spark": {"num": "try_cast({c} AS DOUBLE)", "date": "try_to_timestamp({c}, 'yyyy-MM-dd')",
              "INT": "try_cast({c} AS INT)", "DOUBLE": "try_cast({c} AS DOUBLE)", "STRING": "{c}"},
}


def render(predicate: str, engine: str) -> str:
    """Expand {num:col} / {date:col} placeholders for one engine."""
    spec = _ENGINES[engine]

    def sub(m):
        kind, col = m.group(1), m.group(2)
        return spec[kind].format(c="b." + col)

    out = re.sub(r"\{(num|date):(\w+)\}", sub, predicate)
    # qualify bare column names with the bronze alias "b"
    return out


def validation_sql(contract: Contract, engine: str, bronze_table: str,
                   silver_prefix: str = "silver_") -> str:
    """SQL that returns every bronze row plus `_failed_rules` ('' when the row passes).

    Rules: each predicate, plus referential integrity (LEFT JOIN to the silver parent)
    and key uniqueness (ROW_NUMBER over the key, first arrival wins).
    """
    if engine not in _ENGINES:
        raise ValueError(f"unknown engine {engine}")
    cols = list(contract.columns)
    checks = []
    for r in contract.rules:
        pred = _qualify(render(r.predicate, engine), cols)
        checks.append(f"CASE WHEN ({pred}) THEN '' ELSE '{r.name};' END")
    joins = []
    for i, (col, target) in enumerate(contract.references.items()):
        ptable, pcol = target.split(".")
        joins.append(f"LEFT JOIN (SELECT DISTINCT {pcol} AS _ref{i} FROM {silver_prefix}{ptable}) r{i} "
                     f"ON b.{col} = r{i}._ref{i}")
        checks.append(f"CASE WHEN r{i}._ref{i} IS NOT NULL THEN '' ELSE 'references_{ptable};' END")
    key = ", ".join(f"b.{k}" for k in contract.key)
    checks.append(f"CASE WHEN ROW_NUMBER() OVER (PARTITION BY {key} ORDER BY b._ingest_row) = 1 "
                  "THEN '' ELSE 'duplicate_key;' END")
    select_cols = ", ".join(f"b.{c}" for c in cols)
    return (f"SELECT {select_cols}, b._ingest_row, ("
            + " || ".join(checks)
            + f") AS _failed_rules FROM {bronze_table} b " + " ".join(joins))


def typed_select_sql(contract: Contract, engine: str, checked_table: str) -> str:
    """Cast passing rows to their silver types."""
    spec = _ENGINES[engine]
    parts = [spec[t].format(c=c) + f" AS {c}" for c, t in contract.columns.items()]
    return f"SELECT {', '.join(parts)} FROM {checked_table} WHERE _failed_rules = ''"


def _qualify(sql: str, cols: list[str]) -> str:
    """Prefix bare references to contract columns with the bronze alias."""
    for c in sorted(cols, key=len, reverse=True):
        sql = re.sub(rf"(?<![\w.']){c}(?![\w'])", f"b.{c}", sql)
    return sql
