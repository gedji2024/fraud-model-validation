## Addendum: tabular foundation model, FT-Transformer and scoring service
Later and exploratory: months 6-7 were already known when this part was designed. Every "same sample" model learns from
the same {{size}} rows ({{sub_frauds}} frauds); all are scored on all {{n_test}} test rows.

{{metrics_table}}

**No challenger beat LightGBM.** On PR-AUC, TabICLv2 minus LightGBM on the same sample is
{{d_tabicl_vs_lightgbm_sub}}, and FT-Transformer minus LightGBM is {{d_ft_transformer_vs_lightgbm_sub}}: both intervals
include 0. Both deep models beat logistic regression. TabICLv2 with {{size}} rows is not separable from the champion trained
on 547,975 rows ({{d_tabicl_vs_lightgbm_full}}), but it is much slower on CPU, and the age gap remains. The champion stays.

The FT-Transformer and LightGBM rely on nearly the same inputs: rank agreement between integrated gradients and SHAP is
{{rho_ft_integrated_gradients_vs_lightgbm_sub_shap}} (Spearman, 31 inputs).

The champion is also available as a local scoring service: FastAPI endpoint, batch command, input validation, SHAP reason
codes and PSI drift. API, batch and pipeline scores agree within {{gap_batch}}. One client over local HTTP: p50 {{api_p50}} ms,
p95 {{api_p95}} ms, p99 {{api_p99}} ms ({{cores}} vCPU, no GPU). It was never deployed.

```bash
python -m serving export                      # after training: writes artifacts/serving/
uvicorn serving.api:app --port 8000           # then POST /score, GET /drift, GET /health
python -m serving batch applications.csv scores.csv
docker build -t fraud-score-demo . && docker run --rm -p 8000:8000 fraud-score-demo
```
Detail: [addendum](docs/VALIDATION_ADDENDUM.md), [protocol](docs/ADDENDUM_PROTOCOL.md), [results](results_addendum/).
