# Databricks notebook source
# MAGIC %md
# MAGIC # 03 · Gold: segment features and KPIs
# MAGIC One row per pipe segment as of the 2018 inspection run; the label is whether the
# MAGIC segment carries a significant anomaly (≥ 40% wall loss) at the 2023 run.

# COMMAND ----------
dbutils.widgets.text("catalog", "workspace")
dbutils.widgets.text("schema", "asset_integrity")
catalog, schema = dbutils.widgets.get("catalog"), dbutils.widgets.get("schema")
spark.sql(f"USE CATALOG {catalog}")
spark.sql(f"USE SCHEMA {schema}")

import os, sys
sys.path.insert(0, os.path.abspath("../src"))
from gold import GOLD_SQL, KPI_SQL

# COMMAND ----------
spark.sql(GOLD_SQL).write.mode("overwrite").option("overwriteSchema", True).saveAsTable("gold_segment_features")
spark.sql(KPI_SQL).write.mode("overwrite").option("overwriteSchema", True).saveAsTable("gold_kpi_by_coating")
spark.sql("COMMENT ON TABLE gold_segment_features IS "
          "'One row per segment as of the 2018 ILI run; label = significant anomaly (>=40% WT) in 2023'")
display(spark.table("gold_kpi_by_coating"))

# dbutils, spark, and display are provided by the Databricks runtime
# ruff: noqa: F821
