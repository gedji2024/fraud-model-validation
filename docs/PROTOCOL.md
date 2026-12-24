# Validation protocol (written before the test evaluation)

This file and `fraudval/config.py` were committed before months 6-7 were scored. Their SHA-256 are stored in
`results/test_access_log.json` when the test set is opened.

**Prior knowledge.** The BAF paper already reports that months 6-7 are its test period, that the dataset drifts and that
false-positive rates differ by age. This protocol was therefore not written blind to published results.

## Data and split (time-ordered)
| Role | Months | Used for |
|---|---|---|
| Train | 0-3 | fitting models and all preprocessing |
| Tune | 4 | hyperparameters, early stopping |
| Calibrate | 5 | Platt scaling, thresholds, champion choice, sensitivity tests |
| Test | 6-7 | one evaluation |

Full Base file, no subsampling. No refit on months 4-5. `customer_age` is not a model input; it is used only for the
fairness audit (income, employment and housing status remain inputs and may act as proxies).

## Models
Logistic regression, LightGBM, residual MLP (PyTorch). 8 random configurations each, chosen by PR-AUC on month 4, then
5 seeds. The deployable candidate of each family is the **first seed (11), fixed in advance**.

## Champion rule
Highest mean PR-AUC over seeds on month 5; a simpler family wins if the paired 95% bootstrap interval of the
difference includes 0 (order of simplicity: logistic regression, LightGBM, MLP).

## Test metrics
PR-AUC (primary), ROC-AUC, recall at 5% FPR, Brier, ECE (20 equal-count bins); 1,000 row-bootstrap replicates,
percentile 95% intervals, paired differences on the same replicates. Also realised FPR and recall at the threshold
frozen on month 5.

## Costs (assumptions, not bank data)
Missed fraud 2,000; review of any alert 50. Threshold minimises cost on month 5. Sensitivity: ratios 10 to 160.

## Acceptance criteria for the champion
| # | Criterion | Threshold |
|---|---|---|
| C1 | Discrimination: lower CI bound of PR-AUC / fraud rate | >= 5 |
| C2 | Stability in time: relative PR-AUC drop, month 5 to test | <= 20% |
| C3 | Calibration: mean predicted / observed fraud rate | 0.80 to 1.25 |
| C4 | Threshold transfer: realised FPR for a 5% target | 4% to 6% |
| C5 | Seed stability: SD of PR-AUC over seeds | <= 0.01 |
| C6 | Drift: largest PSI (inputs and score, months 6-7) | <= 0.25 |
| C7 | Fairness: FPR ratio, lower / higher of age <50 and >=50 | >= 0.80 |

**Decision.** Reject if C1 fails or if four or more criteria fail. Approve if all pass. Otherwise approve with
conditions, one condition per failed criterion. The thresholds are the author's judgement; they are not regulatory.

## One-time test access
`python -m fraudval evaluate` refuses to run if the access log exists. Re-running to reproduce needs `--reproduce`,
which is logged. No model, threshold or setting may change after the first access.
