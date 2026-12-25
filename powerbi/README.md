# Power BI dashboard

A Power BI project (PBIP) over the aggregated results of this repository: a TMDL semantic model and a three-page PBIR report.
Every figure comes from [`results/`](../results). No individual application is included.

**Status: this project has not been opened in Power BI Desktop yet.** It was generated and checked on Linux, where Desktop does
not exist. The DAX measures have not been executed by the Power BI engine and the rendering has not been seen.

## Open it
1. Install a recent [Power BI Desktop](https://learn.microsoft.com/en-us/power-bi/fundamentals/desktop-get-the-desktop) (Windows).
2. Download or clone the whole repository, then open `powerbi/FraudModelValidation.pbip`.
3. Click **Refresh now** in the banner, or Home > Refresh. The report is empty before this first refresh, because a PBIP folder
   stores no data. No file path, account or network access is asked for.
4. Compare the pages with the preview below and with the [validation report](../docs/VALIDATION_REPORT.md).

If Desktop rejects the format, update it first. On older versions, enable "Power BI Project (.pbip) save option", TMDL and PBIR
under Options > Preview features.

## Pages
| Page | Question | Content |
|---|---|---|
| 1 Overview | Is the champion acceptable? | Champion, PR-AUC of the three models with intervals, seven criteria |
| 2 Monitoring | What changes over time? | Monthly recall, FPR, alert rate and precision, PSI of the drifting inputs |
| 3 Fairness, costs, SHAP | Who is affected, and what drives it? | FPR by age, cost-ratio sensitivity, SHAP importance |

The images are **previews drawn with matplotlib from the project files, not Power BI screenshots**:
[overview](preview/1_overview.png), [monitoring](preview/2_monitoring.png), [fairness, costs, SHAP](preview/3_fairness_costs_shap.png).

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
python powerbi/preview.py           # preview images, needs requirements.txt
pip install jsonschema && python powerbi/validate.py
```

| Check | Tool | Result |
|---|---|---|
| Semantic model loads, references resolve, round trip identical | `TmdlSerializer`, Microsoft.AnalysisServices 19.120.4 | 0 errors |
| Report and project files follow the published schemas | `validate.py`, schemas from developer.microsoft.com | 35 of 35 files |
| Visual types, field roles and formatting properties | `powerbi-report-author validate` 0.5.0 (Microsoft, preview) | 0 errors, 0 warnings |
| Power Query syntax | `@microsoft/powerquery-parser` 6.1.0 | 12 of 12 tables |
| Fields exist, no overlap, inside the page, data equal to the CSV files | `validate.py`, also run by `pytest` | pass |
| Totals reproduce the validation report | `tests/test_powerbi.py` | pass |

None of these runs DAX or draws a visual. Check first in Desktop: the interval whiskers and bar colours on page 1, the shaded
cells on page 2, and text wrapping everywhere.

`theme/CY24SU10.json` is Microsoft's default theme, copied from [microsoft/fabric-cicd](https://github.com/microsoft/fabric-cicd)
(MIT licence).
