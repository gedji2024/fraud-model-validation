# Addendum protocol: tabular foundation model, FT-Transformer and scoring service

Committed before any addendum model scored months 6-7. The SHA-256 of this file, of `challengers/config.py` and of the
training record are stored in `results_addendum/test_access_log.json` when the test months are read.

**This is a later, exploratory evaluation.** Months 6-7 were already opened for the first
[validation report](VALIDATION_REPORT.md), and its results were known when this addendum was designed. The first study's
models, thresholds, criteria and conclusions are not changed. Nothing here is a fresh confirmation.

## Question
With the same small training sample, does a pretrained tabular foundation model (TabICLv2) or an FT-Transformer rank
applications better than LightGBM? Does either approach the published LightGBM trained on all of months 0-3?

## Split (unchanged)
Train 0-3, tune 4, calibrate and set thresholds 5, test 6-7 (every row, no test subsample). `customer_age` is never an
input.

## Models
| Name | Training data | Settings |
|---|---|---|
| Logistic regression, same sample | subsample | 8 configurations of the first study, chosen on month 4 |
| LightGBM, same sample | subsample | 8 configurations of the first study, chosen on month 4, early stopping on month 4 |
| FT-Transformer | subsample | 8 random configurations, chosen on month 4, early stopping on 30,000 rows of month 4 |
| TabICLv2, frozen weights | subsample, read as context | none tuned; 2 ensemble members (library default 8) for CPU time |
| LightGBM, full data | 547,975 rows | published champion, seed 11, not retuned |

**Subsample.** Sizes 5,000, 10,000 and 20,000, with the natural fraud rate or with frauds raised to 10%. The choice is
the best month 4 PR-AUC of TabICL with one member. This favours TabICL if it favours anyone. The three draws use seeds 11,
22 and 33; seed 11 is the primary one, fixed in advance. Every "same sample" model gets exactly the same rows.
Platt scaling on month 5 corrects the effect of the raised fraud share on probabilities.

## Metrics
PR-AUC (main), recall at 5% FPR, ROC-AUC, Brier, ECE (20 equal-count bins), predicted / observed rate. Realised FPR and
recall at the threshold frozen on month 5. False-positive rate under 50 and from 50, and their ratio.
1,000 bootstrap resamples of test rows, percentile 95% intervals, paired differences on the same resamples.

Two primary comparisons, both on PR-AUC: TabICL minus LightGBM same sample, FT-Transformer minus LightGBM same sample. All
others are secondary. No correction for multiple comparisons. The spread over three draws is reported separately because
the bootstrap does not cover training variation.

**Dropped before any test access:** a secondary FT-Transformer on all of months 0-3. The settings chosen on month 4 have
three blocks, and training them on 547,975 rows would take hours on this CPU. The addendum therefore cannot say how an
FT-Transformer behaves with full data.

## Decision rule
- A challenger "beats LightGBM at equal data" only if the lower bound of the primary interval is above 0.
- Replacing the champion is suggested only if the lower bound against LightGBM full data is above 0.
- Otherwise the published LightGBM stays, whatever the point estimates say.

## Explanations (month 5, development data)
10,000 random rows. Integrated gradients for the FT-Transformer (baseline: mean token of its training sample, 32
steps, completeness error reported), TreeSHAP for LightGBM, and permutation importance on PR-AUC for
FT-Transformer and LightGBM (3 shuffles) and TabICL (1 shuffle, for CPU time). Agreement: Spearman correlation of the
ranks and overlap of the ten first inputs.

## Latency and service
Single-row and batch times on the machine used, hardware stated. The service must give the same score as the training
pipeline within 1e-9 on every month 5 row (batch) and on 2,000 rows sent over HTTP.
