"""Run bronze -> silver -> gold on local Spark with Delta Lake (CI smoke test).

Proves the contract and gold SQL compile and run on Spark SQL, not just SQLite,
and that Spark and SQLite agree on row counts.
"""
import os
import sqlite3
import sys

from delta import configure_spark_with_delta_pip
from pyspark.sql import SparkSession, functions as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from contracts import CONTRACTS, typed_select_sql, validation_sql  # noqa: E402
from gold import GOLD_SQL  # noqa: E402
import pipeline_local  # noqa: E402

RAW = os.path.join(HERE, "..", "data", "raw")
WAREHOUSE = os.path.join(HERE, "..", "spark-warehouse")

builder = (SparkSession.builder.master("local[2]").appName("asset-integrity")
           .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
           .config("spark.sql.catalog.spark_catalog", "org.apache.spark.sql.delta.catalog.DeltaCatalog")
           .config("spark.sql.warehouse.dir", WAREHOUSE)
           .config("spark.sql.ansi.enabled", "true"))   # Databricks serverless runs ANSI mode
spark = configure_spark_with_delta_pip(builder).getOrCreate()

for c in CONTRACTS:
    (spark.read.option("header", True).csv(os.path.join(RAW, f"{c.table}.csv"))
     .withColumn("_ingest_row", F.monotonically_increasing_id())
     .write.format("delta").mode("overwrite").saveAsTable(f"bronze_{c.table}"))

spark_counts = {}
for c in CONTRACTS:
    spark.sql(validation_sql(c, "spark", f"bronze_{c.table}")) \
         .write.format("delta").mode("overwrite").saveAsTable(f"checked_{c.table}")
    spark.sql(typed_select_sql(c, "spark", f"checked_{c.table}")) \
         .write.format("delta").mode("overwrite").saveAsTable(f"silver_{c.table}")
    spark_counts[c.table] = spark.table(f"silver_{c.table}").count()
gold = spark.sql(GOLD_SQL)
gold.write.format("delta").mode("overwrite").saveAsTable("gold_segment_features")
n_gold = spark.table("gold_segment_features").count()

con = sqlite3.connect(":memory:")
pipeline_local.load_bronze(con)
local = pipeline_local.build_silver(con)
local_counts = {t: r["silver_rows"] for t, r in local.items()}
print("spark silver:", spark_counts, "gold:", n_gold)
print("sqlite silver:", local_counts)
assert spark_counts == local_counts, "Spark and SQLite contract results differ"
print("Spark (Delta) and SQLite agree")
