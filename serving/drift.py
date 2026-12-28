"""Population Stability Index against months 0-3. Same bins and floor as sql/psi.sql."""
import numpy as np
import pandas as pd

FLOOR = 1e-4


def shares(x: pd.Series | np.ndarray, edges: list[float]) -> np.ndarray:
    """Share of values in: missing, then each interval (a value equal to an edge goes to the lower interval)."""
    x = np.asarray(x, float)
    bins = np.where(np.isnan(x), 0, 1 + np.searchsorted(edges, x, side="left"))
    return np.bincount(bins, minlength=len(edges) + 2) / len(x)


def reference(df: pd.DataFrame) -> dict[str, dict[str, list[float]]]:
    out = {}
    for c in df:
        edges = np.unique(np.quantile(df[c].dropna(), np.arange(1, 10) / 10)).tolist()
        out[c] = dict(edges=edges, shares=shares(df[c], edges).tolist())
    return out


def psi(df: pd.DataFrame, ref: dict[str, dict[str, list[float]]]) -> dict[str, float]:
    """0 = same distribution. Usual reading: above 0.25, the input has moved a lot."""
    out = {}
    for c, r in ref.items():
        if c in df:
            q, p = np.maximum(r["shares"], FLOOR), np.maximum(shares(df[c], r["edges"]), FLOOR)
            out[c] = float(np.sum((p - q) * np.log(p / q)))
    return out
