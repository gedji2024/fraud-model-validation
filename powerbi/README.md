# Power BI dashboard

A Power BI project (PBIP) over the aggregated results of this repository: a TMDL semantic model and a three-page PBIR report.
Every figure comes from [`results/`](../results). No individual application is included.

**Status: tested in Power BI Desktop 2.161.851.0 (December 2026)**, on a GitHub-hosted Windows Server 2025 machine, without an
account. Desktop opened the project, "Refresh now" loaded the data, the 37 measures returned the expected values, and the three
pages were drawn without an error. See [what was tested](#tested-in-power-bi-desktop) and [the limits](#not-tested).

![Overview page in Power BI Desktop](screenshots/overview.png)

## Open it
1. Install a recent [Power BI Desktop](https://learn.microsoft.com/en-us/power-bi/fundamentals/desktop-get-the-desktop) (Windows).
2. Download or clone the whole repository, then open `powerbi/FraudModelValidation.pbip`.
3. Click **Refresh now** in the banner, or Home > Refresh. The report is empty before this first refresh, because a PBIP folder
   stores no data. No file path, account or network access is asked for.
4. Compare the pages with the screenshots and with the [validation report](../docs/VALIDATION_REPORT.md).

If Desktop rejects the format, update it first. On older versions, enable "Power BI Project (.pbip) save option", TMDL and PBIR
under Options > Preview features.

## Pages
| Page | Question | Content |
|---|---|---|
| 1 Overview | Is the champion acceptable? | Champion, PR-AUC of the three models with intervals, seven criteria |
| 2 Monitoring | What changes over time? | Monthly recall, FPR, alert rate and precision, PSI of the drifting inputs |
| 3 Fairness, costs, SHAP | Who is affected, and what drives it? | FPR by age, cost-ratio sensitivity, SHAP importance |

Screenshots taken in Power BI Desktop: [overview](screenshots/overview.png), [monitoring](screenshots/monitoring.png),
[fairness, costs, SHAP](screenshots/fairness_costs_shap.png).

## Data and model
- **Embedded data.** Each small table is a readable `#table(...)` literal in Power Query (234 rows in total), generated from
  `powerbi/data/*.csv`. A folder parameter would need a path on every computer. Public GitHub URLs would need a network and could
  drift from the committed report. The cost of embedding: after new results, rerun the script instead of only refreshing.
- **Star-like schema.** Models, months, inputs and cost ratios filter the fact tables through seven one-to-many relationships.
- **Rates are ratios of sums.** Recall, FPR, precision and alert rate are computed from counts, so they stay correct over several
  months or ages. The counts are recovered from the published rates; the script stops if one does not reproduce its rate.
- **PR-AUC and the other test metrics are not additive.** Their measures return blank when several models are selected.
- **Titles contain figures.** They are written at build time from `results/`, and the build stops if a stated finding is no
  longer true. They do not react to clicks in the report.

## Rebuild and check
```bash
python powerbi/build_project.py     # CSV files, semantic model, report (overwrites changes saved from Desktop)
pip install jsonschema && python powerbi/validate.py
```

| Check | Tool | Result |
|---|---|---|
| Semantic model loads, references resolve, round trip identical | `TmdlSerializer`, Microsoft.AnalysisServices 19.120.4 | 0 errors |
| Report and project files follow the published schemas | `validate.py`, schemas from developer.microsoft.com | 35 of 35 files |
| Visual types, field roles and formatting properties | `powerbi-report-author validate` 0.5.0 (Microsoft, preview) | 1 false alarm: it rejects the standard form of the label background colour, which Desktop draws |
| Power Query syntax | `@microsoft/powerquery-parser` 6.1.0 | 12 of 12 tables |
| Fields exist, no overlap, inside the page, data equal to the CSV files | `validate.py`, also run by `pytest` | pass |
| Totals reproduce the validation report | `tests/test_powerbi.py` | pass |

These checks run without Power BI.

## Tested in Power BI Desktop
The [workflow](../.github/workflows/powerbi.yml) installs Desktop from Microsoft on a disposable Windows machine, opens the
project and runs [desktop/verify.py](desktop/verify.py). It fails on any difference. [Runs and their
files](https://github.com/gedji2024/fraud-model-validation/actions/workflows/powerbi.yml) (kept 30 days).

| Step | What is compared | Result |
|---|---|---|
| Refresh | Click on "Refresh now", then a full refresh sent to the engine | data loaded |
| Row counts | 12 tables | equal |
| DAX | 37 measures: 17 queries with the fields and filters of each data visual, and 6 more for totals and blanks | 23 of 23 |
| Display | Text drawn in each visual; no error, scroll bar, cut text or split word | 3 of 3 pages |
| Negative controls | A wrong recall formula, an unknown measure, a wrong displayed value | all 3 detected |

The expected values come from [desktop/expected.py](desktop/expected.py), which reads `results/` only, not `powerbi/data/` or the
build code. Counts and text must be identical; other numbers must agree within 1e-9 (relative).

| Figure | From `results/` | Desktop |
|---|---|---|
| Champion PR-AUC with interval | 0.194 [0.180, 0.209] | 0.194 [0.180, 0.209] |
| Criteria passed | 5 of 7 | 5 of 7 |
| Recall, month 6 | 0.560690 | 0.560690 |
| Recall, month 7 | 0.580532 | 0.580532 |
| FPR, 50 and over | 0.110948 | 0.110948 |
| FPR, under 50 | 0.047885 | 0.047885 |
| FPR parity between age groups | 0.431597 | 0.431597 |
| FPR, months 6-7 together | 0.058115 | 0.058115 |
| Largest PSI (velocity_4w, month 6) | 4.504799 | 4.504799 |

### Not tested
- Windows 10 or 11, other versions of Desktop, and the Power BI service (publishing, web and mobile views).
- Clicks on the visuals (cross-filtering), tooltips and screen readers.
- Colours are checked as values returned by DAX, and by eye in the screenshots, not by the display check.

`theme/CY24SU10.json` is Microsoft's default theme, copied from [microsoft/fabric-cicd](https://github.com/microsoft/fabric-cicd)
(MIT licence).
