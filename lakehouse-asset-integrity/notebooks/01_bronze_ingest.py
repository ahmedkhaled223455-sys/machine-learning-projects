# Databricks notebook source
# MAGIC %md
# MAGIC # 01 · Bronze: land raw extracts as Delta tables
# MAGIC Generates the three raw source extracts into a Unity Catalog volume, then loads them
# MAGIC **as strings** (nothing parsed, nothing dropped) with ingestion metadata.

# COMMAND ----------
dbutils.widgets.text("catalog", "workspace")
dbutils.widgets.text("schema", "asset_integrity")
catalog, schema = dbutils.widgets.get("catalog"), dbutils.widgets.get("schema")

spark.sql(f"CREATE SCHEMA IF NOT EXISTS {catalog}.{schema}")
spark.sql(f"CREATE VOLUME IF NOT EXISTS {catalog}.{schema}.raw")
spark.sql(f"USE CATALOG {catalog}")
spark.sql(f"USE SCHEMA {schema}")
raw_dir = f"/Volumes/{catalog}/{schema}/raw"

# COMMAND ----------
import os, sys
sys.path.insert(0, os.path.abspath("../src"))
import generate_data

# write the raw CSVs (and the injected-defect answer key) straight into the volume
generate_data.main(data_dir=raw_dir, log_path=f"{raw_dir}/injected_defects.csv")

# COMMAND ----------
from pyspark.sql import functions as F
from contracts import CONTRACTS

for c in CONTRACTS:
    df = (spark.read.option("header", True).option("inferSchema", False)
          .csv(f"{raw_dir}/{c.table}.csv")
          .withColumn("_ingest_row", F.monotonically_increasing_id())
          .withColumn("_source_file", F.col("_metadata.file_path"))
          .withColumn("_ingested_at", F.current_timestamp()))
    df.write.mode("overwrite").option("overwriteSchema", True).saveAsTable(f"bronze_{c.table}")
    print(c.table, spark.table(f"bronze_{c.table}").count())

# dbutils, spark, and display are provided by the Databricks runtime
# ruff: noqa: F821
