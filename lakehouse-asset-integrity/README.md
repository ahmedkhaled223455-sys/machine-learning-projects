# Lakehouse for pipeline asset integrity: medallion pipeline, data contracts, MLflow

A Databricks-style **bronze → silver → gold** pipeline for pipeline-integrity data, with
**data contracts** that quarantine bad records, a segment-level **feature table**, and a
**risk model** tracked in **MLflow** and registered in **Unity Catalog** — packaged as a
**Databricks Asset Bundle**.

The question it answers is the one an integrity engineer asks before the next dig season:
*given what we knew after the 2018 inspection run, which pipe segments will carry a
significant anomaly (≥ 40% wall loss) at the 2023 run?*

## Data

`src/generate_data.py` simulates three raw extracts the way they arrive from an operator:

| source | rows | what it is |
|---|---|---|
| `segments.csv` | 1,212 | asset register: install year, coating, soil corrosivity, wall thickness, diameter, location |
| `inspections.csv` | 5,169 | in-line inspection (ILI) anomaly calls from the 2018 and 2023 runs |
| `cp_readings.csv` | 6,000 | cathodic-protection surveys (pipe-to-soil potential), 2019–2023 |

Corrosion depends on age, coating, soil, wall thickness, and CP protection. **150 defects
are injected on purpose** — wall thickness entered in inches instead of mm, unknown coating
codes, null install years, duplicate rows, impossible depths (120%, −5%), anomaly calls
for segments that don't exist, invalid dates, and positive CP potentials (a sign/lead
error). The answer key is used only to score the contracts, never by the pipeline.

## Pipeline

| layer | what happens | where |
|---|---|---|
| **Bronze** | raw files loaded **as strings** with ingestion metadata; nothing parsed or dropped | `notebooks/01_bronze_ingest.py` |
| **Silver** | data contracts applied; passing rows typed and deduplicated into `silver_*`; failing rows written to `quarantine_*` **with the names of the rules they broke**; run summary appended to `dq_results` | `src/contracts.py`, `notebooks/02_silver_contracts.py` |
| **Gold** | one row per segment as of 2018: age, coating, soil, wall, 2018 ILI counts and depths, 2019–21 CP mean and share of readings above the −850 mV criterion; label from the 2023 run | `src/gold.py`, `notebooks/03_gold_features.py` |
| **Model** | from-scratch logistic regression vs. two operator baselines, logged to MLflow, registered in Unity Catalog, scores written back to a Delta table | `src/segment_risk.py`, `notebooks/04_train_mlflow.py` |

### Contracts written once, run on two engines

Each rule is a SQL predicate (`{num:depth_pct_wt} > 0 AND {num:depth_pct_wt} <= 100`).
`contracts.py` compiles the same contract to **SQLite** (local runs and CI) and **Spark SQL**
(Databricks), using null-safe casts on both (`CAST` / `try_cast`, `date()` / `try_to_timestamp`)
so ANSI mode never crashes the job on a bad value. A predicate that evaluates to NULL counts as
a **failure**, not a pass. Referential integrity is a `LEFT JOIN` to the parent silver table, and
duplicates are caught with `ROW_NUMBER()` over the contract key (first arrival wins).

## Results (`python src/pipeline_local.py`)

**Contracts:** caught **150 / 150** injected defects (100%).

| table | silver | quarantined | by rule |
|---|---|---|---|
| segments | 1,168 | 44 | wall thickness not plausible in mm 15 · duplicate 12 · unknown coating 10 · install year invalid 8 |
| inspections | 5,007 | 162 | **references_segments 118** · depth out of range 20 · duplicate 15 · bad date 10 |
| cp_readings | 5,790 | 210 | **references_segments 160** · potential out of range 50 |

Most quarantined inspection and CP rows are **not** bad data themselves: their parent segment
failed its contract, so they are held until the segment record is fixed. That cascade is
deliberate — scoring a segment whose wall thickness or coating is wrong would produce a
confident, wrong risk number.

**Model** (held-out 30% of segments, 85 positives out of 351; positive rate 24%):

| ranking used to pick digs | ROC-AUC | top 10% of segments dug | top 20% dug |
|---|---|---|---|
| **risk model** | **0.887** | 30 hits (86% precision) | **52 hits (61% recall)** |
| re-dig where the 2018 run was worst | 0.820 | 26 hits (74%) | 41 hits (48% recall) |
| dig the oldest pipe first | 0.794 | 19 hits (54%) | — |

With a budget of 70 digs, the model finds **11 more** segments that go on to develop
significant anomalies than ranking by the last inspection alone. The largest standardized
coefficients are age, tape coating, weak CP protection (mean potential and share of readings
above −850 mV), and thinner wall — the same drivers integrity engineers already reason about,
which is what makes a model like this reviewable.

## Running it

**Locally / CI (no Spark):**
```bash
pip install -r requirements.txt
python src/generate_data.py
python src/pipeline_local.py      # writes results/pipeline_results.json
python -m pytest tests/ -v        # contract rules, null handling, dedup, references, metrics
```

**Spark + Delta Lake locally** (Java 17): `pip install -r pyspark/requirements.txt && python pyspark/run_spark_local.py`
runs bronze → silver → gold on Spark with Delta tables in **ANSI mode** and asserts that Spark and
SQLite produce identical silver row counts. CI runs this as a separate job.

**On Databricks** (Free Edition works):
1. Add this repo as a Git folder, open `notebooks/`, and run 01 → 04 in order
   (widgets default to catalog `workspace`, schema `asset_integrity`), **or**
2. Deploy the job with the bundle: `databricks bundle deploy -t dev && databricks bundle run asset_integrity_pipeline -t dev`.

Notebook 04 logs parameters, ROC-AUC, and dig-budget recall/precision for the model and both
baselines to MLflow, registers `segment_risk_model` in Unity Catalog, and writes
`gold_segment_risk_scores`.

## Limitations

- The data are simulated with known structure, so absolute numbers are optimistic; the point is
  the pipeline, the contracts, and an honest comparison against operator baselines.
- One time split (2018 → 2023). A real deployment would back-test across several inspection
  cycles and recalibrate after each run.
- Segments are treated independently; adjacent segments on the same line share coating and soil,
  so a spatial split would be a stricter test.
