# Machine Learning Projects — From First Principles

A portfolio of machine learning projects where the core algorithms —
logistic regression, decision trees, random forests, k-means++, PCA,
anomaly detectors, and a neural network with backpropagation — are
**implemented from scratch in NumPy** and validated on real datasets.

The premise: anyone can call `model.fit()`. These projects demonstrate
what happens inside it — every gradient, split criterion, and distance
computation is written out, tested, and verified (the neural network's
backprop is checked against numerical gradients to ~1e-8 relative error).

## Projects

| Project | Task | Data | Headline result |
|---------|------|------|-----------------|
| [Diabetes risk prediction](diabetes-risk-prediction/) | Binary classification | Pima Indians Diabetes (768 patients, real) | Holdout AUC **0.836** (logistic regression), leakage-safe CV pipeline |
| [Sensor anomaly detection](sensor-anomaly-detection/) | Unsupervised fault detection | Simulated bearing vibration (physics-based generator) | AUC **0.976**, 88% detection at 0.7% false alarms |
| [Fuel efficiency regression](fuel-efficiency-regression/) | Regression | Auto MPG (398 cars, real) | 10-fold CV R² **0.817**, RMSE 3.27 vs 7.79 baseline |
| [Neural network from scratch](neural-network-from-scratch/) | Nonlinear classification | Two moons / two spirals (synthetic) | Spirals **100%** test acc vs 62% linear baseline; gradient check 6e-8 |
| [Customer segmentation](customer-segmentation/) | Clustering | Mall Customers (200 customers, real) | k=6 segments, silhouette 0.427, actionable profiles |
| [Student outcomes analysis](student-outcomes-analysis/) | SQL + causal-flavored efficacy analysis | Students Performance (1,000 students) | Test-prep effect +5.5 to +10.1 points (permutation p<0.001, bootstrap CIs); same analysis ported to SQLite, Snowflake, PySpark, and a live [Tableau dashboard](https://public.tableau.com/app/profile/ahmed.khaled5730/viz/StudentOutcomesDashboard_17844221900050/DoesTestPrepWorkStudentOutcomesDashboard); from-scratch gradient boosting |
| [Language model from scratch](language-model-from-scratch/) | Character-level language modeling | tiny-shakespeare (public domain) | Neural LM beats smoothed n-grams on held-out perplexity; embeddings, backprop, temperature/top-k sampling from scratch |
| [Data-quality verification](data-quality-verification/) | Automated QC with human-in-the-loop routing | 4,700 marketplace records, 10 injected failure modes | **99.3% defect recall, 0.13% leakage** at 8.5% review load — rules + robust statistics + MinHash dedup + LM perplexity filtering |
| [Model serving API](model-serving-api/) | REST API for real-time inference | Pima Indians Diabetes (768 patients, real) | FastAPI service (validation, `/predict`, automated tests, Dockerfile) wrapping the from-scratch logistic regression at holdout AUC **0.836** |
| [NoSQL product catalog](nosql-product-catalog/) | Document-store modeling + aggregation | Synthetic catalog (600 heterogeneous product docs, 1,555 embedded reviews) | **MongoDB** — embedded vs referenced modeling, aggregation-framework analytics (`$group`/`$unwind`/`$lookup`), multikey + compound indexes; CI runs it against a live Mongo service |
| [AWS data pipeline](aws-data-pipeline/) | Serverless-style cloud ETL | Synthetic sales events (2,000 raw, ~5% malformed) | **S3 → Lambda-style transform → DynamoDB + curated S3** via boto3; endpoint-portable across moto/LocalStack/real AWS; CI verifies end-to-end with `moto` and a LocalStack service |
| [LLM agent data analyst](llm-agent-data-analyst/) | AI agent (tool-use) + eval harness | Student exam scores (1,000, reused) | **Anthropic tool-use/function-calling** agent that answers NL questions via `get_schema`/`run_sql`; orchestration loop, injectable mock LLM (offline-testable), and evals scored against ground-truth baselines (**10/10** live) |
| [RAG document QA](rag-document-qa/) | Retrieval-augmented generation | 14 technical-notes corpus | From-scratch **TF-IDF embeddings + NumPy cosine vector store**, chunking, and grounded generation with citations; retrieval **recall@1 = 100%** measured locally, generation via mock/real Claude |
| [Marketing attribution & MMM](marketing-attribution/) | Marketing analytics + causal | Synthetic, known ground truth | **Multi-touch attribution** (Markov removal-effect), **media mix model** (adstock/saturation/ROAS, from-scratch ridge), and **causal campaign lift** (difference-in-differences); each validated by recovering injected effects (attribution MAE **0.004**, MMM R² **0.90**, lift CI covers truth) |
| [Financial data-health monitor](financial-data-health/) | Data-correctness + anomaly monitoring | Synthetic price panel, injected defects | Feed-health checks (missing/stale/gaps) + **robust anomaly detection** (MAD z-score bad ticks, variance change-point regime breaks); **100% recall** on injected defects, regime isolated with no false alarms; Python + a base-**R** report |
| [Rail network optimizer](rail-network-optimizer/) | Graph algorithms / network optimization | Synthetic rail network (22 stations, 30 segments) | **Java** (no dependencies): Dijkstra shortest path with distance-vs-time metrics and **disruption rerouting**; surfaces where the shortest route isn't the fastest; 23 assertion-based tests |
| [Geospatial rail analysis](geo-rail-analysis/) | Geospatial analysis / data validation | Real coordinates for 22 stations | From-scratch **haversine geodesy** (validated against published distances) + **GeoPandas/Shapely** (CRS reprojection, corridor buffers, nearest-terminal search); its circuity check **caught a segment tabulated shorter than a straight line** |
| [NCAA transfer portal analytics](ncaa-transfer-portal/) | Sports analytics / player valuation | Simulated player-seasons with latent talent | Pace-, role-, and schedule-adjusted efficiency vs raw scoring; projecting transfers into a new program improves RMSE **14.6% for transfers and 0% for stayers** — the signature a correct context adjustment should have; pandas + **polars** |
| [Plant sensor forecasting](plant-sensor-forecasting/) | Probabilistic time-series forecasting | Simulated process unit (mass balance, unmeasured disturbance, injected sensor faults) | **PyTorch** physics-hybrid quantile ensemble: out of the training regime keeps 90% coverage (**0.90** vs 0.43 for ARX) at **60% lower pinball**; robust input layer cuts fault error 24%; drift-triggered retraining monitor, champion/challenger gate with rollback, Docker |
| [MCP grants server](mcp-grants-server/) | AI integration: Model Context Protocol server | Synthetic multi-tenant research-administration DB (3 institutions, 60 proposals) | **MCP** server (official Python SDK) with API-key auth, role permissions, tenant isolation, audit log, prompt-injection labelling, and **hybrid AI validation** (LLM-proposed rules must parse, be grounded in a verbatim quote, and be human-approved before they run); in-memory protocol tests + stdio end-to-end smoke test in CI |
| [Trajectory prediction transformer](trajectory-prediction-transformer/) | Deep learning: multimodal motion forecasting | Simulated 3-lane highway (IDM car-following, stochastic lane changes, sensor noise) | **PyTorch transformer** (temporal + social attention, 6 learned mode queries, winner-takes-all, constant-velocity anchor); attention verified against a NumPy reference; miss rate **9.9%** vs 34.6% for the best single-path baseline (minFDE 0.85 m vs 2.06 m); documented limits: weak confidence head, little gain from social attention, partial mode collapse on lane changes |
| [Injection geomechanics](injection-geomechanics/) | Computational geomechanics + reduced-order modeling | Simulated reservoirs and faults (injection, closed boundaries, normal-faulting stress regime) | Coupled radial-flow FV solver (verified vs Theis to 0.1%, 2nd-order convergence) + Mohr-Coulomb fault stability with poroelastic stress path (raises median critical pressure 2.6x); POD+RBF reduced-order model (0.2% median error); physics surrogate vs black box out of range (0.1% vs 8.8% error); Monte Carlo safe rate 4,600x faster than simulation |
| [Bearing fault diagnostics](bearing-fault-diagnostics/) | Signal processing + predictive maintenance | Simulated vibration from 45 machines (outer/inner/ball faults, resonance, gear mesh, slip, noise) | Envelope analysis (FFT Hilbert), spectral kurtosis band selection, time-synchronous averaging, fault-frequency and sideband evidence; ablation shows demodulation is decisive (0.26 to 0.85 accuracy); physics features 0.873 vs generic 0.431 accuracy on unseen machines; 96-100% recall for moderate+ faults |
| [Well telemetry service](well-telemetry-service/) | Backend + time-series data engineering | Simulated well sensor data and gas-lift wells | **FastAPI + asyncpg + PostgreSQL/TimescaleDB** (hypertable, `time_bucket`, idempotent `unnest ... ON CONFLICT` ingest); API-key auth with roles and asset scoping; SCADA-style async connector with retry/backoff and cursors; physics-based nodal analysis (Vogel IPR, VLP with friction and lift gas) optimizing gas lift in a process pool; integration-tested in CI against a live TimescaleDB container |
| [Operations reporting in Power BI](operations-reporting-powerbi/) | BI: star schema, DAX, reconciliation | Simulated investigations firm (6,000 cases, billing extract with injected defects) | **Power BI** model (Power Query M, star schema, inactive relationship + `USERELATIONSHIP`, `TOTALYTD`/`SAMEPERIODLASTYEAR`, `RANKX`) with 27 DAX measures, each matched to an independently computed reference value; reconciliation measures recover all **40 unbilled, 15 double-billed, 25 mismatched** cases |
| [Lakehouse for asset integrity](lakehouse-asset-integrity/) | Data engineering + ML: medallion lakehouse | Simulated pipeline asset register, ILI anomalies, CP surveys (150 injected defects) | **Databricks**-style bronze → silver → gold with **data contracts compiled to SQLite and Spark SQL** (quarantine with failed-rule names, **150/150** defects caught); **Delta** tables, **MLflow** tracking, **Unity Catalog** model registry, **Asset Bundle** job; risk model AUC **0.887** vs 0.820 for re-digging the worst 2018 anomalies, **61% vs 48%** of future significant anomalies found with a 20% dig budget |

## Design principles

- **Core ML from scratch.** The modeling projects use only NumPy, pandas
  (data handling) and Matplotlib (plots) — models, metrics,
  cross-validation, and even TF-IDF embeddings are implemented in the
  repo. The data-engineering and AI-tooling projects use the appropriate
  SDKs as *infrastructure*, not modeling shortcuts (FastAPI to serve,
  boto3/pymongo for cloud/NoSQL, the Anthropic SDK for LLM calls,
  PyTorch for the deep probabilistic forecasters) — the
  logic around them is still the point.
- **Leakage-safe evaluation.** Imputation and scaling are always fit on
  training folds only. Every headline number is computed on data the
  model never saw.
- **Honest results.** Metrics come from running the code in this repo,
  and known limitations are documented in each project README.
- **Reproducible.** Fixed seeds; each project runs end-to-end in under
  ten seconds on a laptop.

## Setup

```bash
pip install numpy pandas matplotlib
cd diabetes-risk-prediction   # or any project folder
python src/train.py           # entry point named in each README
```

Python ≥ 3.10. Each project also lists its own `requirements.txt`.

## License

MIT — see [LICENSE](LICENSE).
