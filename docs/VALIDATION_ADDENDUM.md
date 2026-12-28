# Validation addendum: deep and foundation models for tabular data, and a scoring service

Personal project, built with AI assistance. Synthetic public data. Every figure is generated from `results_addendum/`.

## 1. Conclusion: keep the published LightGBM
- **Equal data.** Neither primary comparison shows a gain over LightGBM trained on the same 20,000 rows: TabICLv2
  0.0032 [-0.0022, 0.0086] PR-AUC, FT-Transformer 0.0000 [-0.0048, 0.0048].
- **Against the champion** (547,975 training rows): TabICLv2 -0.0018 [-0.0077, 0.0040], FT-Transformer
  -0.0050 [-0.0101, 0.0007]. No replacement is suggested under the rule written beforehand. An interval that includes
  0 is not proof that two models are equal.
- **What is worth noting.** TabICLv2, with no weight training here and only the context chosen, reads 20,000 rows and
  is not separated from the full-data champion by this test. Its cost is prediction time (section 7).
- **Fairness is not solved.** Every model flags honest applicants aged 50 and over more than twice as often as younger ones.

**Status of this evidence.** Months 6-7 were already opened for the [first report](VALIDATION_REPORT.md), so this is a later,
exploratory evaluation, not a fresh confirmation. The [protocol](ADDENDUM_PROTOCOL.md) and all model choices were committed
before the addendum models scored those months (2026-12-28T07:48:17+00:00 UTC, [log](../results_addendum/test_access_log.json)). The first
study's results and decision are unchanged. The same AI-assisted project built and reviewed the models: this is not an
independent validation.

## 2. Models and data
| Model | What it is | Licence |
|---|---|---|
| [TabICLv2](https://github.com/soda-inria/tabicl) | Pretrained transformer that reads labelled rows as context; its weights are not changed | BSD-3-Clause, code and [weights](https://huggingface.co/jingang/TabICL) |
| [FT-Transformer](https://github.com/yandex-research/rtdl-revisiting-models) | One token per input, self-attention between inputs, trained from scratch | Apache-2.0 |
| LightGBM, logistic regression | The first study's code | see [requirements](../requirements.txt) |

Split unchanged: train 0-3, tune 4, calibrate and set thresholds 5, test 6-7. Age is never an input.
The refitted champion gives a test PR-AUC of 0.193748; the first report's file holds 0.193748.

### Choice of the subsample (month 4 only)
| Rows | Fraud share | Frauds | TabICLv2, 1 member | LightGBM | Logistic regression |
|---|---|---|---|---|---|
| 5,000 | natural | 54 | 0.0943 | 0.0867 | 0.1090 |
| 10,000 | natural | 88 | 0.1331 | 0.0998 | 0.1178 |
| 20,000 | natural | 188 | 0.1430 | 0.1325 | 0.1343 |
| 5,000 | enriched | 500 | 0.1616 | 0.1334 | 0.1412 |
| 10,000 | enriched | 1,000 | 0.1689 | 0.1607 | 0.1480 |
| 20,000 | enriched | 2,000 | 0.1775 | 0.1696 | 0.1548 |

Chosen: 20,000 rows, frauds raised to 10% (2,000 frauds), the best TabICLv2 value. It is also the best for both baselines. The best size
is the largest tried, so a larger context might do better; it was not tried because of memory and time. In this table the
baselines use the first study's settings; they were then tuned again on the chosen sample.

| Model | Chosen settings | PR-AUC month 5, primary draw |
|---|---|---|
| Logistic regression, same sample | encoding=bins, C=0.01, class_weight=None | 0.1629 |
| LightGBM, same sample | learning_rate=0.05, num_leaves=15, min_data_in_leaf=200, feature_fraction=0.8, bagging_fraction=0.7, lambda_l2=10.0 | 0.1898 |
| FT-Transformer, same sample | blocks=3, dropout=0.3, lr=0.0003, weight_decay=1e-05 | 0.1910 |
| TabICLv2, same sample | members=2 | 0.1976 |

## 3. Test performance, months 6-7
205,011 applications, 2,878 frauds. Brackets: 95% bootstrap intervals, 1,000 resamples of test rows.

| Model | PR-AUC | Recall at 5% FPR | ROC-AUC |
|---|---|---|---|
| Logistic regression, same sample | 0.173 [0.160, 0.187] | 52.3 [50.4, 54.1] % | 0.887 [0.881, 0.893] |
| LightGBM, same sample | 0.189 [0.175, 0.203] | 54.4 [52.5, 56.3] % | 0.891 [0.885, 0.897] |
| FT-Transformer, same sample | 0.189 [0.175, 0.203] | 54.1 [52.3, 56.1] % | 0.890 [0.884, 0.896] |
| TabICLv2, same sample | 0.192 [0.178, 0.207] | 54.6 [52.8, 56.6] % | 0.893 [0.887, 0.899] |
| LightGBM, full data (champion) | 0.194 [0.180, 0.209] | 54.4 [52.5, 56.4] % | 0.892 [0.886, 0.898] |

| Difference | PR-AUC | PR-AUC, mean of 3 draws | Recall at 5% FPR (points) |
|---|---|---|---|
| TabICLv2, same sample minus LightGBM, same sample | 0.0032 [-0.0022, 0.0086] | 0.0032 [-0.0009, 0.0074] | 0.2 [-0.7, 1.5] |
| FT-Transformer, same sample minus LightGBM, same sample | 0.0000 [-0.0048, 0.0048] | 0.0011 [-0.0027, 0.0051] | -0.2 [-1.2, 0.9] |
| TabICLv2, same sample minus Logistic regression, same sample | 0.0187 [0.0128, 0.0255] | 0.0173 [0.0115, 0.0236] | 2.4 [1.2, 3.7] |
| FT-Transformer, same sample minus Logistic regression, same sample | 0.0156 [0.0100, 0.0216] | 0.0152 [0.0097, 0.0212] | 1.9 [0.8, 3.1] |
| LightGBM, same sample minus Logistic regression, same sample | 0.0156 [0.0098, 0.0216] | 0.0141 [0.0089, 0.0192] | 2.1 [1.0, 3.3] |
| TabICLv2, same sample minus LightGBM, full data (champion) | -0.0018 [-0.0077, 0.0040] | champion has one draw | 0.2 [-0.9, 1.4] |
| FT-Transformer, same sample minus LightGBM, full data (champion) | -0.0050 [-0.0101, 0.0007] | champion has one draw | -0.3 [-1.4, 0.9] |
| LightGBM, same sample minus LightGBM, full data (champion) | -0.0050 [-0.0098, 0.0002] | champion has one draw | 0.0 [-1.1, 1.0] |

The first two lines are the primary comparisons. The others are secondary and not corrected for multiple comparisons.
Both deep models beat the logistic regression at equal data, and so does LightGBM.

### Three training subsamples
| Model | Draw 11 | Draw 22 | Draw 33 | Mean | SD |
|---|---|---|---|---|---|
| Logistic regression, same sample | 0.1732 | 0.1740 | 0.1742 | 0.1738 | 0.0005 |
| LightGBM, same sample | 0.1888 | 0.1851 | 0.1898 | 0.1879 | 0.0025 |
| FT-Transformer, same sample | 0.1888 | 0.1891 | 0.1890 | 0.1890 | 0.0002 |
| TabICLv2, same sample | 0.1919 | 0.1880 | 0.1932 | 0.1911 | 0.0027 |

PR-AUC on the test months. The bootstrap intervals do not include this source of variation.

## 4. Calibration
| Model | Brier | ECE | Predicted / observed |
|---|---|---|---|
| Logistic regression, same sample | 0.01258 [0.01216, 0.01304] | 0.0021 [0.0017, 0.0027] | 0.86 [0.83, 0.89] |
| LightGBM, same sample | 0.01244 [0.01202, 0.01289] | 0.0010 [0.0008, 0.0016] | 0.97 [0.94, 1.01] |
| FT-Transformer, same sample | 0.01246 [0.01205, 0.01292] | 0.0020 [0.0016, 0.0026] | 0.89 [0.85, 0.92] |
| TabICLv2, same sample | 0.01240 [0.01199, 0.01285] | 0.0008 [0.0006, 0.0014] | 1.01 [0.98, 1.05] |
| LightGBM, full data (champion) | 0.01243 [0.01202, 0.01288] | 0.0014 [0.0010, 0.0019] | 0.97 [0.94, 1.01] |

Training frauds were raised to 10% of the subsample; Platt scaling on month 5 brings probabilities back to the real rate.
TabICLv2 and LightGBM are well calibrated overall. The FT-Transformer and the logistic regression predict too few
frauds (predicted / observed below 0.9).

## 5. Threshold and fairness by age
Threshold frozen on month 5 for a 5% false-positive rate. Ratio: under 50 divided by 50 and over; 1 means equal.

| Model | Realised FPR | Recall | FPR, under 50 | FPR, 50 and over | FPR ratio |
|---|---|---|---|---|---|
| Logistic regression, same sample | 5.12% | 52.6% | 4.08% | 10.49% | 0.39 [0.37, 0.40] |
| LightGBM, same sample | 5.90% | 57.7% | 4.79% | 11.60% | 0.41 [0.40, 0.43] |
| FT-Transformer, same sample | 5.13% | 54.6% | 4.11% | 10.38% | 0.40 [0.38, 0.41] |
| TabICLv2, same sample | 6.26% | 59.0% | 5.11% | 12.20% | 0.42 [0.40, 0.43] |
| LightGBM, full data (champion) | 5.81% | 57.1% | 4.79% | 11.09% | 0.43 [0.42, 0.45] |

- All ratios are far below the 0.80 criterion of the first study. A different model family does not fix the gap.
- TabICLv2 has the highest recall at its frozen threshold, but also a realised FPR of 6.26%, outside the 4% to 6%
  band of the first study. Recall at exactly 5% FPR (section 3) is the fair comparison.

## 6. Explanations: FT-Transformer against LightGBM
10,000 rows of month 5 (120 frauds), development data, computed after the test
evaluation and used for no choice. Integrated gradients are computed on the input tokens, from
the mean token to the actual one. Mean completeness error: 0.0053 log-odds, for a mean change of 1.35.

| Rank | LightGBM same sample, SHAP | LightGBM champion, SHAP | FT-Transformer, integrated gradients | TabICLv2, permutation |
|---|---|---|---|---|
| 1 | device_os | device_os | current_address_months_count | housing_status |
| 2 | housing_status | housing_status | phone_home_valid | device_os |
| 3 | phone_home_valid | phone_home_valid | has_other_cards | name_email_similarity |
| 4 | has_other_cards | prev_address_months_count | device_os | phone_home_valid |
| 5 | name_email_similarity | has_other_cards | housing_status | proposed_credit_limit |
| 6 | prev_address_months_count | keep_alive_session | income | keep_alive_session |
| 7 | keep_alive_session | current_address_months_count | velocity_24h | employment_status |
| 8 | income | name_email_similarity | keep_alive_session | has_other_cards |
| 9 | current_address_months_count | email_is_free | email_is_free | credit_limit_per_income |
| 10 | velocity_4w | income | prev_address_months_count | device_distinct_emails_8w |

| Pair | Spearman, 31 inputs | Shared in top 10 |
|---|---|---|
| FT-Transformer, integrated gradients / LightGBM same sample, SHAP | 0.94 | 8 |
| FT-Transformer, integrated gradients / LightGBM champion, SHAP | 0.90 | 9 |
| LightGBM same sample, SHAP / LightGBM champion, SHAP | 0.96 | 9 |
| FT-Transformer, integrated gradients / FT-Transformer trained on draw 2, integrated gradients | 0.91 | 8 |
| FT-Transformer, integrated gradients / FT-Transformer, permutation | 0.73 | 7 |
| LightGBM same sample, SHAP / LightGBM same sample, permutation | 0.77 | 7 |
| FT-Transformer, permutation / LightGBM same sample, permutation | 0.89 | 8 |
| TabICLv2, permutation / LightGBM same sample, permutation | 0.76 | 6 |

- **Close ranking.** Integrated gradients and LightGBM SHAP agree strongly at equal data: Spearman
  0.94. Two FT-Transformers trained on different subsamples agree at
  0.91, so the two model families differ no more than two runs of the same one.
- **One visible difference.** The FT-Transformer puts `current_address_months_count` first; LightGBM ranks it ninth.
- **The method also changes the ranking.** Inside one model, attribution and permutation agree less:
  0.73 for the FT-Transformer, 0.77 for LightGBM. With the same permutation method, the two models
  agree at 0.89.
- TabICLv2 has permutation importance only, with one shuffle per input instead of three. It agrees less with LightGBM
  (0.76); part of this gap may be noise.

These methods say what a model uses, not what causes fraud. Permutation values rest on 120 frauds and are noisy.

## 7. Prediction time
Intel(R) Xeon(R) Processor @ 2.90GHz, 4 virtual CPUs, no GPU, 4 PyTorch threads, Python 3.12.15. Shared virtual machine: read orders of
magnitude, not exact speeds.

| Model | First call (s) | One row p50 (ms) | p95 | p99 | Batch rows per second |
|---|---|---|---|---|---|
| Logistic regression, same sample | 0.1 | 6.9 | 9.3 | 11.1 | 149,746 |
| LightGBM, same sample | 0.0 | 4.2 | 5.9 | 12.0 | 181,684 |
| FT-Transformer, same sample | 0.0 | 13.4 | 15.0 | 17.7 | 1,840 |
| TabICLv2, same sample | 93.3 | 86.0 | 111.7 | 131.6 | 255 |
| LightGBM, full data (champion) | 0.0 | 4.3 | 4.8 | 11.1 | 85,447 |

TabICLv2 reads its 20,000 context rows at the first call and keeps the result in memory, several GB. A GPU would change this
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

**Same score everywhere** (month 5). Largest gap with the training pipeline: 1.1e-16 over 119,323 rows in batch,
2.8e-17 over 2,000 HTTP calls. Rows rejected: 0. The PSI values equal those of the first study's SQL within 5.6e-17.

| HTTP load | p50 (ms) | p95 (ms) | p99 (ms) |
|---|---|---|---|
| 1 client | 14.5 | 17.6 | 24.3 |
| 8 clients at once | 115.3 | 155.7 | 196.9 |

2,000 calls per line over local HTTP, one worker, reason codes included. Throughput with 8 clients: 68 requests per second.
Batch: 119,323 rows in 95.9 s (1,245 rows per second), including validation, reason codes and files.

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
