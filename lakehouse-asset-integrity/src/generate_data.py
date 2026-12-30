"""Generate messy raw source extracts for a pipeline asset-integrity lakehouse.

Three raw sources, the way they usually arrive from an operator:
  segments.csv     -- asset register (GIS/ERP export): one row per pipe segment
  inspections.csv  -- in-line inspection (ILI) anomaly calls, several runs per segment
  cp_readings.csv  -- cathodic-protection survey readings (pipe-to-soil potential)

Known defects are injected on purpose (duplicates, unit mix-ups, nulls, out-of-range
values, bad dates, unknown codes) so the data contracts in contracts.py have something
real to catch. Ground truth for each injected defect is written to
data/injected_defects.csv and used only to score the contracts, never by the pipeline.
"""
from __future__ import annotations

import os
import numpy as np
import pandas as pd

SEED = 7
N_SEGMENTS = 1200
DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "raw")

COATINGS = ["FBE", "coal_tar", "tape", "polyethylene"]
COATING_RISK = {"FBE": 0.0, "polyethylene": 0.2, "coal_tar": 0.6, "tape": 1.0}


def make_segments(rng: np.random.Generator) -> pd.DataFrame:
    n = N_SEGMENTS
    install_year = rng.integers(1955, 2016, n)
    coating = rng.choice(COATINGS, n, p=[0.35, 0.25, 0.2, 0.2])
    soil = np.clip(rng.normal(0.5, 0.2, n), 0, 1)  # corrosivity index 0-1
    wt_mm = rng.choice([6.35, 7.14, 7.92, 9.53, 12.7], n)
    od_in = rng.choice([8.625, 10.75, 12.75, 16.0, 20.0, 24.0], n)
    df = pd.DataFrame({
        "segment_id": [f"SEG-{i:05d}" for i in range(n)],
        "install_year": install_year,
        "coating_type": coating,
        "soil_corrosivity": soil.round(3),
        "wall_thickness_mm": wt_mm,
        "outer_diameter_in": od_in,
        "lon": np.round(-95.4 + rng.normal(0, 0.8, n), 5),
        "lat": np.round(29.8 + rng.normal(0, 0.6, n), 5),
    })
    return df


def latent_risk(seg: pd.DataFrame) -> np.ndarray:
    age = (2024 - seg["install_year"]) / 60.0
    coat = seg["coating_type"].map(COATING_RISK).fillna(0.5)
    return 1.6 * age + 1.2 * coat + 1.5 * seg["soil_corrosivity"] - 0.08 * seg["wall_thickness_mm"]


def make_cp(seg: pd.DataFrame, risk: np.ndarray, rng: np.random.Generator) -> pd.DataFrame:
    rows = []
    for (_, s), r in zip(seg.iterrows(), risk):
        for year in (2019, 2020, 2021, 2022, 2023):
            # better protection = more negative potential; weak protection correlates with risk
            mv = -950 + 180 * r + rng.normal(0, 60)
            rows.append((s["segment_id"], f"{year}-06-{rng.integers(1, 28):02d}", round(mv, 1)))
    return pd.DataFrame(rows, columns=["segment_id", "survey_date", "pipe_to_soil_mv"])


def make_inspections(seg: pd.DataFrame, risk: np.ndarray, rng: np.random.Generator) -> pd.DataFrame:
    rows = []
    aid = 0
    for (_, s), r in zip(seg.iterrows(), risk):
        for run_year in (2018, 2023):
            years_since_install = run_year - s["install_year"]
            lam = max(0.05, np.exp(r - 1.2) * (1.0 if run_year == 2018 else 1.35))
            for _ in range(rng.poisson(lam)):
                depth = float(np.clip(rng.gamma(2.0, 3 + 5 * max(r, 0)) * min(1, years_since_install / 40), 1, 95))
                rows.append((
                    f"A-{aid:07d}", s["segment_id"], f"{run_year}-{rng.integers(3, 11):02d}-{rng.integers(1, 28):02d}",
                    round(depth, 1), round(float(rng.gamma(2.0, 20)), 1), int(rng.integers(1, 13)),
                    rng.choice(["external", "internal"], p=[0.8, 0.2]),
                ))
                aid += 1
    return pd.DataFrame(rows, columns=[
        "anomaly_id", "segment_id", "inspection_date", "depth_pct_wt", "length_mm", "clock_position", "feature_type"])


def inject_defects(seg, insp, cp, rng):
    log = []

    def mark(table, key, kind):
        log.append((table, key, kind))

    # segments: unit mix-up (wall thickness entered in inches), unknown coating, null install year, duplicates
    idx = rng.choice(seg.index, 15, replace=False)
    seg.loc[idx, "wall_thickness_mm"] = (seg.loc[idx, "wall_thickness_mm"] / 25.4).round(3)
    [mark("segments", seg.at[i, "segment_id"], "wall_thickness_in_inches") for i in idx]
    idx = rng.choice(seg.index, 10, replace=False)
    seg.loc[idx, "coating_type"] = "UNKNOWN_CODE_9"
    [mark("segments", seg.at[i, "segment_id"], "unknown_coating") for i in idx]
    idx = rng.choice(seg.index, 8, replace=False)
    seg.loc[idx, "install_year"] = np.nan
    [mark("segments", seg.at[i, "segment_id"], "null_install_year") for i in idx]
    dups = seg.sample(12, random_state=SEED)
    [mark("segments", s, "duplicate_row") for s in dups["segment_id"]]
    seg = pd.concat([seg, dups], ignore_index=True)

    # inspections: impossible depth, orphan segment, bad date, duplicate anomaly call
    idx = rng.choice(insp.index, 20, replace=False)
    insp.loc[idx, "depth_pct_wt"] = rng.choice([120.0, -5.0, 250.0], 20)
    [mark("inspections", insp.at[i, "anomaly_id"], "depth_out_of_range") for i in idx]
    idx = rng.choice(insp.index, 10, replace=False)
    insp.loc[idx, "segment_id"] = "SEG-99999"
    [mark("inspections", insp.at[i, "anomaly_id"], "orphan_segment") for i in idx]
    idx = rng.choice(insp.index, 10, replace=False)
    insp.loc[idx, "inspection_date"] = "2023-13-45"
    [mark("inspections", insp.at[i, "anomaly_id"], "bad_date") for i in idx]
    dups = insp.sample(15, random_state=SEED)
    [mark("inspections", a, "duplicate_row") for a in dups["anomaly_id"]]
    insp = pd.concat([insp, dups], ignore_index=True)

    # cp: positive potentials (sign error) and nulls
    idx = rng.choice(cp.index, 25, replace=False)
    cp.loc[idx, "pipe_to_soil_mv"] = -cp.loc[idx, "pipe_to_soil_mv"]
    [mark("cp_readings", f"{cp.at[i, 'segment_id']}|{cp.at[i, 'survey_date']}", "sign_error") for i in idx]
    idx = rng.choice(cp.index, 25, replace=False)
    cp.loc[idx, "pipe_to_soil_mv"] = np.nan
    [mark("cp_readings", f"{cp.at[i, 'segment_id']}|{cp.at[i, 'survey_date']}", "null_reading") for i in idx]

    return seg, insp, cp, pd.DataFrame(log, columns=["table", "record_key", "defect"])


def main(data_dir: str | None = None, log_path: str | None = None):
    data_dir = data_dir or DATA_DIR
    log_path = log_path or os.path.join(data_dir, "..", "injected_defects.csv")
    rng = np.random.default_rng(SEED)
    seg = make_segments(rng)
    risk = latent_risk(seg).to_numpy()
    insp = make_inspections(seg, risk, rng)
    cp = make_cp(seg, risk, rng)
    seg, insp, cp, log = inject_defects(seg, insp, cp, rng)
    os.makedirs(data_dir, exist_ok=True)
    seg["install_year"] = seg["install_year"].astype("Int64")
    seg.to_csv(os.path.join(data_dir, "segments.csv"), index=False)
    insp.to_csv(os.path.join(data_dir, "inspections.csv"), index=False)
    cp.to_csv(os.path.join(data_dir, "cp_readings.csv"), index=False)
    log.to_csv(log_path, index=False)
    print(f"segments={len(seg)} inspections={len(insp)} cp_readings={len(cp)} injected_defects={len(log)}")


if __name__ == "__main__":
    main()
