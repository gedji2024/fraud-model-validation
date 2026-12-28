"""Builds docs/VALIDATION_ADDENDUM.md and the README section from results_addendum/. No figure is typed by hand."""
import pandas as pd

from fraudval import config as C
from fraudval.report import civ, pct, render, table

from . import config as A
from .data import load

LABEL = {"logreg_sub": "Logistic regression, same sample", "lightgbm_sub": "LightGBM, same sample",
         "ft_transformer": "FT-Transformer, same sample", "tabicl": "TabICLv2, same sample",
         "lightgbm_full": "LightGBM, full data (champion)"}
SOURCE = {"ft_integrated_gradients": "FT-Transformer, integrated gradients",
          "ft_draw2_integrated_gradients": "FT-Transformer trained on draw 2, integrated gradients",
          "lightgbm_sub_shap": "LightGBM same sample, SHAP", "lightgbm_full_shap": "LightGBM champion, SHAP",
          "ft_transformer_permutation": "FT-Transformer, permutation",
          "lightgbm_sub_permutation": "LightGBM same sample, permutation", "tabicl_permutation": "TabICLv2, permutation"}
DOCUMENTS = {"VALIDATION_ADDENDUM.md": C.ROOT / "docs" / "VALIDATION_ADDENDUM.md",
             "README_ADDENDUM.md": A.RESULTS / "readme_section.md"}


def interval(d: dict, scale: float = 1, k: int = 3) -> str:
    clean = lambda x: round(scale * x, k) + 0.0   # avoids "-0.0"
    return civ(dict(value=clean(d["value"]), ci95=[clean(x) for x in d["ci95"]]), k)


def ms(d: dict, k: int = 1) -> list[str]:
    return [f"{d[q]:,.{k}f}" for q in ("p50", "p95", "p99")]


def values() -> dict[str, object]:
    T, S, G = load("test_metrics.json"), load("training.json"), load("subsample_selection.json")
    X, L, V = load("explainability.json"), load("latency_models.json"), load("serving_check.json")
    M, P, order = T["models"], T["paired"], [n for n in LABEL if n in T["models"]]
    ch, v = G["chosen"], {}
    v.update(size=f"{ch['size']:,}", fraud_share=ch["fraud_share"], sub_frauds=f"{ch['frauds']:,}",
             n_test=f"{T['n_test']:,}", frauds_test=f"{T['frauds_test']:,}", n_boot=f"{T['n_boot']:,}",
             access=load("test_access_log.json")[0]["utc"], accesses=len(load("test_access_log.json")),
             published=f"{T['champion_check']['published_pr_auc']:.6f}", refitted=f"{T['champion_check']['refitted_pr_auc']:.6f}")
    v["fraud_share"] = "frauds raised to 10%" if ch["fraud_share"] == "enriched" else "natural fraud rate"
    v["grid_table"] = table(["Rows", "Fraud share", "Frauds", "TabICLv2, 1 member", "LightGBM", "Logistic regression"],
                            [[f"{r['size']:,}", r["fraud_share"], f"{r['frauds']:,}"]
                             + [f"{r[n]:.4f}" for n in ("tabicl", "lightgbm_sub", "logreg_sub")] for r in G["grid"]])
    v["config_table"] = table(["Model", "Chosen settings", "PR-AUC month 5, primary draw"],
                              [[LABEL[n], ", ".join(f"{a}={b}" for a, b in m["config"].items()),
                                f"{m['draws'][str(A.PRIMARY)]['cal_pr_auc']:.4f}"] for n, m in S["models"].items()])
    v["metrics_table"] = table(["Model", "PR-AUC", "Recall at 5% FPR", "ROC-AUC"],
                               [[LABEL[n], interval(M[n]["metrics"]["pr_auc"]),
                                 interval(M[n]["metrics"]["recall_at_5fpr"], 100, 1) + " %",
                                 interval(M[n]["metrics"]["roc_auc"])] for n in order])
    v["paired_table"] = table(["Difference", "PR-AUC", "PR-AUC, mean of 3 draws", "Recall at 5% FPR (points)"],
                              [[" minus ".join(LABEL[x] for x in k.split(" - ")), interval(d["pr_auc"], k=4),
                                interval(d["pr_auc_mean_of_draws"], k=4) if "pr_auc_mean_of_draws" in d else "champion has one draw",
                                interval(d["recall_at_5fpr"], 100, 1)] for k, d in P.items()])
    for k, d in P.items():
        v["d_" + k.replace(" - ", "_vs_")] = interval(d["pr_auc"], k=4)
        v["r_" + k.replace(" - ", "_vs_")] = interval(d["recall_at_5fpr"], 100, 1)
    v["draw_table"] = table(["Model"] + [f"Draw {s}" for s in A.DRAWS] + ["Mean", "SD"],
                            [[LABEL[n]] + [f"{x:.4f}" for x in M[n]["draws"].values()]
                             + [f"{pd.Series(M[n]['draws']).mean():.4f}", f"{pd.Series(M[n]['draws']).std():.4f}"]
                             for n in A.MODELS])
    v["calibration_table"] = table(["Model", "Brier", "ECE", "Predicted / observed"],
                                   [[LABEL[n], interval(M[n]["metrics"]["brier"], k=5), interval(M[n]["metrics"]["ece"], k=4),
                                     interval(M[n]["metrics"]["calibration_ratio"], k=2)] for n in order])
    v["fairness_table"] = table(["Model", "Realised FPR", "Recall", "FPR, under 50", "FPR, 50 and over", "FPR ratio"],
                                [[LABEL[n], pct(M[n]["frozen"]["fpr"], 2), pct(M[n]["frozen"]["recall"]),
                                  pct(M[n]["fairness"]["under_50"]["fpr"], 2), pct(M[n]["fairness"]["from_50"]["fpr"], 2),
                                  interval(M[n]["metrics"]["fpr_ratio_young_over_old"], k=2)] for n in order])
    imp = pd.read_csv(A.RESULTS / "importance.csv", index_col="input")
    shown = ["lightgbm_sub_shap", "lightgbm_full_shap", "ft_integrated_gradients", "tabicl_permutation"]
    v["importance_table"] = table(["Rank"] + [SOURCE[c] for c in shown],
                                  [[i + 1] + [imp[c].nlargest(10).index[i] for c in shown] for i in range(10)])
    v["agreement_table"] = table(["Pair", "Spearman, 31 inputs", "Shared in top 10"],
                                 [[" / ".join(SOURCE[x] for x in k.split(" ~ ")), f"{d['spearman']:.2f}", d["top10_overlap"]]
                                  for k, d in X["agreement"].items()])
    for k, d in X["agreement"].items():
        v["rho_" + k.replace(" ~ ", "_vs_")] = f"{d['spearman']:.2f}"
    v.update(explain_rows=f"{X['rows']:,}", explain_frauds=X["frauds"], ig_gap=f"{X['completeness_gap']:.4f}",
             ig_scale=f"{X['mean_abs_logit_change']:.2f}")
    v["latency_table"] = table(["Model", "First call (s)", "One row p50 (ms)", "p95", "p99", "Batch rows per second"],
                               [[LABEL[n], f"{d['first_call_s']:.1f}"] + ms(d["single_ms"]) + [f"{d['batch_rows_per_s']:,.0f}"]
                                for n, d in L["models"].items()])
    h, a, q, b = V["hardware"], V["api"], V["parity"], V["batch"]
    v.update(cpu=h["cpu"], cores=h["logical_cpus"], python=h["python"], calls=f"{a['calls']:,}",
             rps=f"{a['eight_clients_requests_per_s']:,.0f}", batch_rows=f"{b['rows']:,}", batch_s=f"{b['seconds']:.1f}",
             batch_rps=f"{b['rows_per_s']:,.0f}", rejected=q["rejected"], gap_batch=f"{q['batch_max_abs_gap']:.1e}",
             gap_api=f"{q['api_max_abs_gap']:.1e}", gap_psi=f"{q['psi_max_abs_gap']:.1e}", threads=L["torch_threads"])
    v["api_table"] = table(["HTTP load", "p50 (ms)", "p95 (ms)", "p99 (ms)"],
                           [["1 client", *ms(a["one_client_ms"])], ["8 clients at once", *ms(a["eight_clients_ms"])]])
    v.update({f"api_{k}": f"{x:.1f}" for k, x in a["one_client_ms"].items()})
    for n in order:
        v[f"pr_{n}"] = interval(M[n]["metrics"]["pr_auc"])
        v[f"fr_{n}"] = f"{M[n]['metrics']['fpr_ratio_young_over_old']['value']:.2f}"
        v[f"fpr_{n}"] = pct(M[n]["frozen"]["fpr"], 2)
    return v


def document(name: str, v: dict[str, object]) -> str:
    return render((C.ROOT / "docs" / "templates" / name).read_text(), v)


def report() -> None:
    v = values()
    for name, target in DOCUMENTS.items():
        target.write_text(document(name, v))
        print("written:", target.relative_to(C.ROOT) if target.is_relative_to(C.ROOT) else target)
    from fraudval.report import document as first_study, values as first_values
    (C.ROOT / "README.md").write_text(first_study("README.md", first_values()[0]))
