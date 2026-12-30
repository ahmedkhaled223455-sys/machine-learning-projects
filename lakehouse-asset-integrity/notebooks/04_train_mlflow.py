# Databricks notebook source
# MAGIC %md
# MAGIC # 04 · Train, track in MLflow, register in Unity Catalog
# MAGIC Trains the from-scratch risk model on `gold_segment_features`, compares it with two
# MAGIC operator baselines under a dig budget, logs everything to MLflow, registers the model,
# MAGIC and writes a scored table for reporting.

# COMMAND ----------
dbutils.widgets.text("catalog", "workspace")
dbutils.widgets.text("schema", "asset_integrity")
catalog, schema = dbutils.widgets.get("catalog"), dbutils.widgets.get("schema")
spark.sql(f"USE CATALOG {catalog}")
spark.sql(f"USE SCHEMA {schema}")

import os, sys
sys.path.insert(0, os.path.abspath("../src"))
import mlflow
import pandas as pd
from mlflow.models import infer_signature
from gold import FEATURES, LABEL
from segment_risk import RiskModel, roc_auc, budget_metrics, stratified_split

mlflow.set_registry_uri("databricks-uc")
gold = spark.table("gold_segment_features").toPandas()
# Spark returns DECIMAL for some aggregates; MLflow signatures and JSON input examples need plain floats
gold[FEATURES] = gold[FEATURES].astype(float)

# COMMAND ----------
X, y = gold[FEATURES].to_numpy(float), gold[LABEL].to_numpy(int)
tr, te = stratified_split(y, test_frac=0.3, seed=11)


class RiskPyfunc(mlflow.pyfunc.PythonModel):
    def __init__(self, model):
        self.model = model

    def predict(self, context, model_input: pd.DataFrame):
        return self.model.predict_proba(model_input[FEATURES].to_numpy(float))


with mlflow.start_run(run_name="segment_risk_logreg") as run:
    params = {"l2": 1.0, "lr": 0.1, "epochs": 3000, "test_frac": 0.3, "seed": 11}
    mlflow.log_params(params)
    model = RiskModel(l2=params["l2"], lr=params["lr"], epochs=params["epochs"]).fit(X[tr], y[tr])
    p = model.predict_proba(X[te])
    baselines = {"risk_model": p,
                 "baseline_last_ili_depth": gold.iloc[te]["ili18_max_depth"].to_numpy(float),
                 "baseline_age": gold.iloc[te]["age_at_2018"].fillna(0).to_numpy(float)}
    for name, s in baselines.items():
        b = budget_metrics(y[te], s, 0.10)
        mlflow.log_metric(f"{name}_roc_auc", roc_auc(y[te], s))
        mlflow.log_metric(f"{name}_recall_at_10pct_digs", b["recall"])
        mlflow.log_metric(f"{name}_precision_at_10pct_digs", b["precision"])
    sample = gold[FEATURES].head(5)
    mlflow.pyfunc.log_model(
        artifact_path="model", python_model=RiskPyfunc(model),
        code_paths=[os.path.abspath("../src/segment_risk.py"), os.path.abspath("../src/gold.py")],
        input_example=sample,
        signature=infer_signature(sample, model.predict_proba(sample.to_numpy(float))),
        registered_model_name=f"{catalog}.{schema}.segment_risk_model")
    print("run", run.info.run_id)

# COMMAND ----------
scored = gold[["segment_id"]].copy()
scored["risk_score"] = model.predict_proba(X)
scored["risk_rank"] = scored["risk_score"].rank(ascending=False, method="first").astype(int)
spark.createDataFrame(scored).write.mode("overwrite").option("overwriteSchema", True) \
     .saveAsTable("gold_segment_risk_scores")
display(spark.table("gold_segment_risk_scores").orderBy("risk_rank").limit(20))

# dbutils, spark, and display are provided by the Databricks runtime
# ruff: noqa: F821
