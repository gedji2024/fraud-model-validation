"""Which inputs matter: integrated gradients for the FT-Transformer against TreeSHAP for LightGBM. Month 5 only."""
import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

from fraudval import config as C
from fraudval import metrics as M
from fraudval.data import split

from . import config as A
from .data import save
from .evaluate import artifact
from .models import FTT


def token_logit(net: torch.nn.Module, tokens: torch.Tensor) -> torch.Tensor:
    """FT-Transformer output from the input tokens (one per input), i.e. everything after the embeddings."""
    return net.backbone(torch.cat([net.cls_embedding(tokens.shape[:1]), tokens], 1)).squeeze(1)


def tokens_of(model: FTT, df: pd.DataFrame) -> torch.Tensor:
    x, cat = model.tensors(df)
    return torch.cat([model.m.cont_embeddings(x), model.m.cat_embeddings(cat)], 1).detach()


def input_names(model: FTT) -> list[str]:
    """Input behind each token; a 'missing' flag counts towards the input it describes."""
    num = model.enc.named_transformers_["num"].get_feature_names_out(model.numeric)
    return [n.removeprefix("missingindicator_") for n in num] + C.CATEGORICAL


def integrated_gradients(model: FTT, df: pd.DataFrame, baseline: torch.Tensor,
                         steps: int = 32) -> tuple[pd.DataFrame, float]:
    """Attributions in log-odds per row and input, and the mean absolute gap to f(x) - f(baseline)."""
    net, out, gaps = model.m.eval(), [], []
    for tok in tokens_of(model, df).split(1000):
        grad = torch.zeros_like(tok)
        for k in range(steps):   # midpoint rule along the straight line from baseline to input
            z = (baseline + (k + 0.5) / steps * (tok - baseline)).requires_grad_(True)
            grad += torch.autograd.grad(token_logit(net, z).sum(), z)[0] / steps
        att = ((tok - baseline) * grad).sum(2)
        with torch.no_grad():
            gaps.append((att.sum(1) - (token_logit(net, tok) - token_logit(net, baseline[None]))).abs())
        out.append(att)
    att = pd.DataFrame(torch.cat(out).numpy(), columns=input_names(model))
    return att.T.groupby(level=0).sum().T[C.FEATURES], float(torch.cat(gaps).mean())


def permutation(model, df: pd.DataFrame, repeats: int = 3) -> dict[str, float]:
    """Mean loss of PR-AUC when one input is shuffled."""
    y, rng = df[C.TARGET].to_numpy(), np.random.default_rng(0)
    base, drops = M.Ranker(y, model.predict(df))()["pr_auc"], {}
    for f in C.FEATURES:
        d = []
        for _ in range(repeats):
            x = df.copy(deep=False)
            x[f] = df[f].to_numpy()[rng.permutation(len(df))]
            d.append(base - M.Ranker(y, model.predict(x))()["pr_auc"])
        drops[f] = float(np.mean(d))
    return drops


def agreement(a: pd.Series, b: pd.Series) -> dict[str, float]:
    b = b[a.index]
    top = lambda s: set(s.nlargest(10).index)
    return dict(spearman=float(spearmanr(a, b).statistic), top10_overlap=len(top(a) & top(b)))


def explain() -> None:
    rows = split("cal").sample(A.EXPLAIN_ROWS, random_state=0).reset_index(drop=True)
    ftt, lgb_sub, lgb_full = (artifact(n, A.PRIMARY).model for n in ("ft_transformer", "lightgbm_sub", A.CHAMPION))
    context = artifact("tabicl", A.PRIMARY).model
    train_rows = context.x   # the primary subsample, shared by all models
    att, gap = integrated_gradients(ftt, rows, tokens_of(ftt, train_rows).mean(0))
    att2, _ = integrated_gradients(artifact("ft_transformer", A.DRAWS[1]).model, rows,
                                   tokens_of(artifact("ft_transformer", A.DRAWS[1]).model, train_rows).mean(0))
    imp = pd.DataFrame({"ft_integrated_gradients": att.abs().mean(), "ft_draw2_integrated_gradients": att2.abs().mean()})
    for name, m in (("lightgbm_sub", lgb_sub), ("lightgbm_full", lgb_full)):
        values, x = m.shap(rows)
        imp[f"{name}_shap"] = pd.Series(np.abs(values).mean(0), index=x.columns)
    pairs = [("ft_integrated_gradients", "lightgbm_sub_shap"), ("ft_integrated_gradients", "lightgbm_full_shap"),
             ("lightgbm_sub_shap", "lightgbm_full_shap"), ("ft_integrated_gradients", "ft_draw2_integrated_gradients"),
             ("ft_integrated_gradients", "ft_transformer_permutation"), ("lightgbm_sub_shap", "lightgbm_sub_permutation"),
             ("ft_transformer_permutation", "lightgbm_sub_permutation"), ("tabicl_permutation", "lightgbm_sub_permutation")]
    for name, m in (("ft_transformer", ftt), ("lightgbm_sub", lgb_sub), ("tabicl", context)):   # TabICL last: it is slow
        imp[f"{name}_permutation"] = pd.Series(permutation(m, rows, repeats=1 if name == "tabicl" else 3))
        imp.rename_axis("input").sort_values("lightgbm_sub_shap", ascending=False).to_csv(A.RESULTS / "importance.csv")
        save(dict(rows=len(rows), month=C.CAL_MONTH, frauds=int(rows[C.TARGET].sum()), completeness_gap=gap,
                  mean_abs_logit_change=float(att.sum(1).abs().mean()),
                  agreement={f"{a} ~ {b}": agreement(imp[a], imp[b]) for a, b in pairs if {a, b} <= set(imp)}),
             "explainability.json")
        print("done:", name, flush=True)
    print(imp.round(4), gap)
