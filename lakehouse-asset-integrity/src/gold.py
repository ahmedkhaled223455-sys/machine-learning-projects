"""Gold layer: one feature row per segment, as of the 2018 inspection run.

The label is what an integrity engineer cares about: does the segment carry a
significant anomaly (depth >= 40% of wall) at the NEXT inspection (2023)?
Features use only information available before 2023, so there is no leakage:
segment attributes, the 2018 ILI results, and CP surveys from 2019-2021.

Written as portable SQL (runs on SQLite and Spark SQL unchanged).
"""

SIGNIFICANT_DEPTH = 40.0
CP_CRITERION_MV = -850.0   # common -850 mV protection criterion (Cu/CuSO4)

GOLD_SQL = f"""
WITH ili18 AS (
    SELECT segment_id, COUNT(*) AS ili18_count, MAX(depth_pct_wt) AS ili18_max_depth,
           AVG(depth_pct_wt) AS ili18_mean_depth,
           SUM(CASE WHEN feature_type = 'external' THEN 1 ELSE 0 END) AS ili18_external
    FROM silver_inspections WHERE substr(inspection_date, 1, 4) = '2018' GROUP BY segment_id
),
ili23 AS (
    SELECT segment_id, MAX(depth_pct_wt) AS ili23_max_depth
    FROM silver_inspections WHERE substr(inspection_date, 1, 4) = '2023' GROUP BY segment_id
),
cp AS (
    SELECT segment_id, AVG(pipe_to_soil_mv) AS cp_mean_mv,
           AVG(CAST(CASE WHEN pipe_to_soil_mv > {CP_CRITERION_MV} THEN 1 ELSE 0 END AS DOUBLE)) AS cp_frac_under_protected
    FROM silver_cp_readings WHERE substr(survey_date, 1, 4) IN ('2019', '2020', '2021') GROUP BY segment_id
)
SELECT s.segment_id,
       2018 - s.install_year AS age_at_2018,
       s.soil_corrosivity, s.wall_thickness_mm, s.outer_diameter_in,
       CASE WHEN s.coating_type = 'coal_tar' THEN 1 ELSE 0 END AS coat_coal_tar,
       CASE WHEN s.coating_type = 'tape' THEN 1 ELSE 0 END AS coat_tape,
       CASE WHEN s.coating_type = 'polyethylene' THEN 1 ELSE 0 END AS coat_pe,
       COALESCE(i.ili18_count, 0) AS ili18_count,
       COALESCE(i.ili18_max_depth, 0) AS ili18_max_depth,
       COALESCE(i.ili18_mean_depth, 0) AS ili18_mean_depth,
       COALESCE(i.ili18_external, 0) AS ili18_external,
       c.cp_mean_mv, c.cp_frac_under_protected,
       CASE WHEN COALESCE(n.ili23_max_depth, 0) >= {SIGNIFICANT_DEPTH} THEN 1 ELSE 0 END AS label_significant_2023
FROM silver_segments s
LEFT JOIN ili18 i ON s.segment_id = i.segment_id
LEFT JOIN ili23 n ON s.segment_id = n.segment_id
LEFT JOIN cp c ON s.segment_id = c.segment_id
"""

KPI_SQL = """
SELECT coating_type,
       COUNT(*) AS segments,
       ROUND(AVG(2018 - install_year), 1) AS mean_age_2018,
       ROUND(AVG(soil_corrosivity), 3) AS mean_soil_corrosivity
FROM silver_segments GROUP BY coating_type ORDER BY coating_type
"""

FEATURES = ["age_at_2018", "soil_corrosivity", "wall_thickness_mm", "outer_diameter_in",
            "coat_coal_tar", "coat_tape", "coat_pe", "ili18_count", "ili18_max_depth",
            "ili18_mean_depth", "ili18_external", "cp_mean_mv", "cp_frac_under_protected"]
LABEL = "label_significant_2023"
