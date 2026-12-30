# Databricks notebook source
# MAGIC %md
# MAGIC # 02 · Silver: enforce data contracts
# MAGIC Runs the **same contract SQL** that CI runs on SQLite, compiled for Spark.
# MAGIC Passing rows are typed and deduplicated into `silver_*`; failing rows go to
# MAGIC `quarantine_*` with the rules they broke. A run summary is appended to `dq_results`.

# COMMAND ----------
dbutils.widgets.text("catalog", "workspace")
dbutils.widgets.text("schema", "asset_integrity")
catalog, schema = dbutils.widgets.get("catalog"), dbutils.widgets.get("schema")
spark.sql(f"USE CATALOG {catalog}")
spark.sql(f"USE SCHEMA {schema}")

import os, sys
sys.path.insert(0, os.path.abspath("../src"))
from contracts import CONTRACTS, validation_sql, typed_select_sql
from pyspark.sql import functions as F

# COMMAND ----------
summary = []
for c in CONTRACTS:  # segments first: other tables check references against silver_segments
    checked = spark.sql(validation_sql(c, "spark", f"bronze_{c.table}"))
    checked.write.mode("overwrite").option("overwriteSchema", True).saveAsTable(f"checked_{c.table}")
    spark.sql(typed_select_sql(c, "spark", f"checked_{c.table}")) \
         .write.mode("overwrite").option("overwriteSchema", True).saveAsTable(f"silver_{c.table}")
    spark.table(f"checked_{c.table}").filter("_failed_rules <> ''") \
         .write.mode("overwrite").option("overwriteSchema", True).saveAsTable(f"quarantine_{c.table}")
    rules = (spark.table(f"quarantine_{c.table}")
             .select(F.explode(F.split("_failed_rules", ";")).alias("rule"))
             .filter("rule <> ''").groupBy("rule").count().collect())
    for r in rules:
        summary.append((c.table, r["rule"], r["count"]))
    print(c.table, "silver", spark.table(f"silver_{c.table}").count(),
          "quarantine", spark.table(f"quarantine_{c.table}").count())

# COMMAND ----------
(spark.createDataFrame(summary, "table STRING, rule STRING, failed_rows LONG")
      .withColumn("run_at", F.current_timestamp())
      .write.mode("append").saveAsTable("dq_results"))
display(spark.table("dq_results").orderBy(F.desc("run_at")))

# dbutils, spark, and display are provided by the Databricks runtime
# ruff: noqa: F821
