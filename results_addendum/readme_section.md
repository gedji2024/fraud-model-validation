## Addendum: tabular foundation model, FT-Transformer and scoring service
Later and exploratory: months 6-7 were already known when this part was designed. Every "same sample" model learns from
the same 20,000 rows (2,000 frauds); all are scored on all 205,011 test rows.

| Model | PR-AUC | Recall at 5% FPR | ROC-AUC |
|---|---|---|---|
| Logistic regression, same sample | 0.173 [0.160, 0.187] | 52.3 [50.4, 54.1] % | 0.887 [0.881, 0.893] |
| LightGBM, same sample | 0.189 [0.175, 0.203] | 54.4 [52.5, 56.3] % | 0.891 [0.885, 0.897] |
| FT-Transformer, same sample | 0.189 [0.175, 0.203] | 54.1 [52.3, 56.1] % | 0.890 [0.884, 0.896] |
| TabICLv2, same sample | 0.192 [0.178, 0.207] | 54.6 [52.8, 56.6] % | 0.893 [0.887, 0.899] |
| LightGBM, full data (champion) | 0.194 [0.180, 0.209] | 54.4 [52.5, 56.4] % | 0.892 [0.886, 0.898] |

**No challenger beat LightGBM.** On PR-AUC, TabICLv2 minus LightGBM on the same sample is
0.0032 [-0.0022, 0.0086], and FT-Transformer minus LightGBM is 0.0000 [-0.0048, 0.0048]: both intervals
include 0. Both deep models beat logistic regression. TabICLv2 with 20,000 rows is not separable from the champion trained
on 547,975 rows (-0.0018 [-0.0077, 0.0040]), but it is much slower on CPU, and the age gap remains. The champion stays.

The FT-Transformer and LightGBM rely on nearly the same inputs: rank agreement between integrated gradients and SHAP is
0.94 (Spearman, 31 inputs).

The champion is also available as a local scoring service: FastAPI endpoint, batch command, input validation, SHAP reason
codes and PSI drift. API, batch and pipeline scores agree within 1.1e-16. One client over local HTTP: p50 14.5 ms,
p95 17.6 ms, p99 24.3 ms (4 vCPU, no GPU). It was never deployed.

```bash
python -m serving export                      # after training: writes artifacts/serving/
uvicorn serving.api:app --port 8000           # then POST /score, GET /drift, GET /health
python -m serving batch applications.csv scores.csv
docker build -t fraud-score-demo . && docker run --rm -p 8000:8000 fraud-score-demo
```
Detail: [addendum](docs/VALIDATION_ADDENDUM.md), [protocol](docs/ADDENDUM_PROTOCOL.md), [results](results_addendum/).
