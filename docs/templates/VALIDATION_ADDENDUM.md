# Validation addendum: deep and foundation models for tabular data, and a scoring service

Personal project, built with AI assistance. Synthetic public data. Every figure is generated from `results_addendum/`.

## 1. Conclusion: keep the published LightGBM
- **Equal data.** Neither primary comparison shows a gain over LightGBM trained on the same {{size}} rows: TabICLv2
  {{d_tabicl_vs_lightgbm_sub}} PR-AUC, FT-Transformer {{d_ft_transformer_vs_lightgbm_sub}}.
- **Against the champion** (547,975 training rows): TabICLv2 {{d_tabicl_vs_lightgbm_full}}, FT-Transformer
  {{d_ft_transformer_vs_lightgbm_full}}. No replacement is suggested under the rule written beforehand. An interval that includes
  0 is not proof that two models are equal.
- **What is worth noting.** TabICLv2, with no weight training here and only the context chosen, reads {{size}} rows and
  is not separated from the full-data champion by this test. Its cost is prediction time (section 7).
- **Fairness is not solved.** Every model flags honest applicants aged 50 and over more than twice as often as younger ones.

**Status of this evidence.** Months 6-7 were already opened for the [first report](VALIDATION_REPORT.md), so this is a later,
exploratory evaluation, not a fresh confirmation. The [protocol](ADDENDUM_PROTOCOL.md) and all model choices were committed
before the addendum models scored those months ({{access}} UTC, [log](../results_addendum/test_access_log.json)). The first
study's results and decision are unchanged. The same AI-assisted project built and reviewed the models: this is not an
independent validation.

## 2. Models and data
| Model | What it is | Licence |
|---|---|---|
| [TabICLv2](https://github.com/soda-inria/tabicl) | Pretrained transformer that reads labelled rows as context; its weights are not changed | BSD-3-Clause, code and [weights](https://huggingface.co/jingang/TabICL) |
| [FT-Transformer](https://github.com/yandex-research/rtdl-revisiting-models) | One token per input, self-attention between inputs, trained from scratch | Apache-2.0 |
| LightGBM, logistic regression | The first study's code | see [requirements](../requirements.txt) |

Split unchanged: train 0-3, tune 4, calibrate and set thresholds 5, test 6-7. Age is never an input.
The refitted champion gives a test PR-AUC of {{refitted}}; the first report's file holds {{published}}.

### Choice of the subsample (month 4 only)
{{grid_table}}

Chosen: {{size}} rows, {{fraud_share}} ({{sub_frauds}} frauds), the best TabICLv2 value. It is also the best for both baselines. The best size
is the largest tried, so a larger context might do better; it was not tried because of memory and time. In this table the
baselines use the first study's settings; they were then tuned again on the chosen sample.

{{config_table}}

## 3. Test performance, months 6-7
{{n_test}} applications, {{frauds_test}} frauds. Brackets: 95% bootstrap intervals, {{n_boot}} resamples of test rows.

{{metrics_table}}

{{paired_table}}

The first two lines are the primary comparisons. The others are secondary and not corrected for multiple comparisons.
Both deep models beat the logistic regression at equal data, and so does LightGBM.

### Three training subsamples
{{draw_table}}

PR-AUC on the test months. The bootstrap intervals do not include this source of variation.

## 4. Calibration
{{calibration_table}}

Training frauds were raised to 10% of the subsample; Platt scaling on month 5 brings probabilities back to the real rate.
TabICLv2 and LightGBM are well calibrated overall. The FT-Transformer and the logistic regression predict too few
frauds (predicted / observed below 0.9).

## 5. Threshold and fairness by age
Threshold frozen on month 5 for a 5% false-positive rate. Ratio: under 50 divided by 50 and over; 1 means equal.

{{fairness_table}}

- All ratios are far below the 0.80 criterion of the first study. A different model family does not fix the gap.
- TabICLv2 has the highest recall at its frozen threshold, but also a realised FPR of {{fpr_tabicl}}, outside the 4% to 6%
  band of the first study. Recall at exactly 5% FPR (section 3) is the fair comparison.

## 6. Explanations: FT-Transformer against LightGBM
{{explain_rows}} rows of month 5 ({{explain_frauds}} frauds), development data, computed after the test
evaluation and used for no choice. Integrated gradients are computed on the input tokens, from
the mean token to the actual one. Mean completeness error: {{ig_gap}} log-odds, for a mean change of {{ig_scale}}.

{{importance_table}}

{{agreement_table}}

- **Close ranking.** Integrated gradients and LightGBM SHAP agree strongly at equal data: Spearman
  {{rho_ft_integrated_gradients_vs_lightgbm_sub_shap}}. Two FT-Transformers trained on different subsamples agree at
  {{rho_ft_integrated_gradients_vs_ft_draw2_integrated_gradients}}, so the two model families differ no more than two runs of the same one.
- **One visible difference.** The FT-Transformer puts `current_address_months_count` first; LightGBM ranks it ninth.
- **The method also changes the ranking.** Inside one model, attribution and permutation agree less:
  {{rho_ft_integrated_gradients_vs_ft_transformer_permutation}} for the FT-Transformer, {{rho_lightgbm_sub_shap_vs_lightgbm_sub_permutation}} for LightGBM. With the same permutation method, the two models
  agree at {{rho_ft_transformer_permutation_vs_lightgbm_sub_permutation}}.
- TabICLv2 has permutation importance only, with one shuffle per input instead of three. It agrees less with LightGBM
  ({{rho_tabicl_permutation_vs_lightgbm_sub_permutation}}); part of this gap may be noise.

These methods say what a model uses, not what causes fraud. Permutation values rest on {{explain_frauds}} frauds and are noisy.

## 7. Prediction time
{{cpu}}, {{cores}} virtual CPUs, no GPU, {{threads}} PyTorch threads, Python {{python}}. Shared virtual machine: read orders of
magnitude, not exact speeds.

{{latency_table}}

TabICLv2 reads its {{size}} context rows at the first call and keeps the result in memory, several GB. A GPU would change this
picture; none was available.

## 8. Scoring service for the champion
`serving/` loads a LightGBM text file and one JSON file, without PyTorch or pickle.

| Part | Content |
|---|---|
| `POST /score` | One application: probability, alert, up to three SHAP reason codes, model version |
| `python -m serving batch` | CSV or Parquet; invalid rows go to a separate file with the reason |
| Validation | Types, ranges and categories; unknown fields are refused, including age |
| `GET /drift` | PSI of the last 5,000 applications against months 0-3, and alert rate |
| `Dockerfile` | One worker, non-root user |

**Same score everywhere** (month 5). Largest gap with the training pipeline: {{gap_batch}} over {{batch_rows}} rows in batch,
{{gap_api}} over {{calls}} HTTP calls. Rows rejected: {{rejected}}. The PSI values equal those of the first study's SQL within {{gap_psi}}.

{{api_table}}

{{calls}} calls per line over local HTTP, one worker, reason codes included. Throughput with 8 clients: {{rps}} requests per second.
Batch: {{batch_rows}} rows in {{batch_s}} s ({{batch_rps}} rows per second), including validation, reason codes and files.

## 9. Limits
- Synthetic data, two test months already known, one dataset. Nothing here says how the models behave on real applications.
- One subsample size and one CPU machine. TabICLv2 used 2 ensemble members instead of the default 8, which may understate it.
- The FT-Transformer was not trained on the full data (too slow here), and only 8 settings were tried.
- TabICLv2 was not fine-tuned. TabPFN was not tested.
- The subsample was chosen for TabICLv2, which can only favour it.
- The service was tested on one machine with local traffic: no authentication, no encryption, no deployment, no load
  balancing. The drift window is in memory and is lost at restart.
- The Docker image was not built on the development machine, where Docker is not installed. The CI workflow builds it with
  a small test model and calls it.
- SHAP reason codes are technical. They are not a legally reviewed explanation to an applicant.
