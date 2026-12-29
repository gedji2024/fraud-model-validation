# Azure Machine Learning run

Run once on December 29, 2026, on trial credit, with synthetic data. The endpoint was temporary and the resource group was deleted after the check. This is a personal exercise, not a production service.

**Pipeline** (`pipeline.yml`): prepare the data, run an 8-trial LightGBM sweep, score the best trial on the test months, register the model.

| Test metric | Azure ML run |
|---|---|
| PR-AUC (95% CI) | 0.1937 [0.1796, 0.2088] |
| ROC-AUC | 0.8922 |
| Recall at 5% false-positive rate | 0.5441 |
| Largest gap with the published local results | 0.0 |

The run repeats the published model on the same split: it checks reproducibility and is not new evidence of performance.

**Managed online endpoint**: 300 single-row requests returned the same scores as the local model (largest gap 0.0) and 52 alerts. Latency from Azure Cloud Shell: p50 273 ms, p95 286 ms, p99 299 ms, one request at a time on one Standard_DS2_v2 instance. This is not a load test. Requests with an extra field or an unknown category were rejected. See [`endpoint_check.json`](../results/azure_ml/endpoint_check.json), transcribed from the Cloud Shell screen.

**Problems fixed during the run**
- The training cluster still held the core quota, so the first deployment failed; it had to scale down first.
- The first inference server version did not install on Python 3.12; the version was changed.
- The scoring script could not import `serving` from the server's working directory; the path is now set in `score.py`.
- `az ml job download` failed with a TypeError; the registered model is downloaded instead.

Commands: `azure_ml/run.sh create`, `train`, `deploy`, `check`, then `delete`. An endpoint bills while it exists, so always run `delete`.
