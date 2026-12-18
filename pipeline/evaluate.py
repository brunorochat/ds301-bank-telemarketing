"""Metrics and the paper's two evaluation phases.

1. Modeling phase (paper Table 3): R runs of a random 2/3 train, 1/3 validation
   split of the older data. Each model is tuned and scored on every run.
2. Rolling window phase (paper Table 5): on the most recent year, train on the
   previous W contacts, predict the next K, slide the window by K and repeat.
   AUC and ALIFT are computed on all predictions together.
"""
from ast import literal_eval
from statistics import median_low

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import mannwhitneyu, wilcoxon
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from pipeline.model import MODELS, PARAM_GRIDS, make_model, score, tune

SLOWEST_FIRST = {"SVM": 0, "NN+": 1, "NN": 2}  # for better load balancing across cores


# --- Metrics ---

def lift_curve(y_true, y_score):
    """Cumulative lift curve: share of contacts called (x) against share of subscribers reached (y).

    Contacts are called in decreasing order of score. Tied scores are treated as one
    group, so the curve does not depend on how ties happen to be ordered.
    """
    y_true, y_score = np.asarray(y_true), np.asarray(y_score)
    order = np.argsort(-y_score, kind="mergesort")
    sorted_score, sorted_true = y_score[order], y_true[order]
    group_ends = np.r_[np.flatnonzero(np.diff(sorted_score)), len(y_true) - 1]
    called = np.r_[0, (group_ends + 1) / len(y_true)]
    reached = np.r_[0, np.cumsum(sorted_true)[group_ends] / sorted_true.sum()]
    return called, reached


def alift(y_true, y_score) -> float:
    """Area under the cumulative lift curve. Random ranking gives 0.5.

    A perfect ranking gives 1 - p/2, where p is the share of subscribers
    (about 0.94 when p = 11%), not 1.0.
    """
    called, reached = lift_curve(y_true, y_score)
    return float(np.trapezoid(reached, called))


def metrics(y_true, y_score) -> dict:
    return {"auc": roc_auc_score(y_true, y_score), "alift": alift(y_true, y_score)}


# --- Phase 1: modeling, R random holdout runs ---

def _holdout_run(name, X, y, run):
    # Same split for every model in a run (seeded by run), so models are compared on equal terms.
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=1 / 3, stratify=y, random_state=run)
    model, params = tune(name, X_train, y_train, random_state=run)
    return {"run": run, "model": name, **params, **metrics(y_val, score(model, X_val))}


def holdout_runs(X, y, runs: int = 20, models=MODELS, n_jobs: int = -1,
                 verbose: int = 0) -> pd.DataFrame:
    """One row per (run, model): chosen hyperparameter, validation AUC and ALIFT."""
    jobs = [(name, run) for name in models for run in range(runs)]
    jobs.sort(key=lambda job: SLOWEST_FIRST.get(job[0], 9))
    rows = Parallel(n_jobs=n_jobs, verbose=verbose)(
        delayed(_holdout_run)(name, X, y, run) for name, run in jobs)
    rows.sort(key=lambda r: (list(models).index(r["model"]), r["run"]))
    return pd.DataFrame(rows)


def read_holdout(path) -> pd.DataFrame:
    """Read saved holdout results; NN+ layer sizes come back from CSV as text like "(6,)"."""
    results = pd.read_csv(path)
    if "layers" in results:
        results["layers"] = results["layers"].map(
            lambda v: literal_eval(v) if isinstance(v, str) else v)
    return results


def chosen_params(results: pd.DataFrame) -> dict:
    """The hyperparameters to use in the rolling window phase, per model.

    One tuned value (the paper's models): the median over runs, as the paper reports
    it, using the lower median so it is always a grid value. Several tuned values
    (NN+): the combination chosen most often, so the values belong together.
    """
    params = {}
    for name, group in results.groupby("model", sort=False):
        keys = list(PARAM_GRIDS[name])
        if not keys:
            params[name] = {}
        elif len(keys) == 1:
            value = median_low(group[keys[0]].tolist())
            params[name] = {keys[0]: int(value) if keys[0] == "hidden_nodes" else float(value)}
        else:
            combo = group[keys].apply(tuple, axis=1).value_counts().idxmax()
            params[name] = dict(zip(keys, combo))
    return params


def choice_counts(results: pd.DataFrame, name: str = "NN+") -> dict:
    """How often each value of each hyperparameter was chosen across runs."""
    group = results[results["model"] == name]
    return {key: group[key].astype(str).value_counts() for key in PARAM_GRIDS[name]}


def compare_runs(results: pd.DataFrame, a: str = "NN+", b: str = "NN") -> pd.DataFrame:
    """Paired comparison of two models over the same holdout runs (Wilcoxon signed-rank test)."""
    rows = {}
    for metric in ("auc", "alift"):
        wide = results.pivot(index="run", columns="model", values=metric)
        diff = wide[a] - wide[b]
        rows[metric] = {"mean_difference": diff.mean(), "runs_better": int((diff > 0).sum()),
                        "runs": len(diff), "p_value": wilcoxon(wide[a], wide[b]).pvalue}
    return pd.DataFrame(rows).T


def summarize_holdout(results: pd.DataFrame) -> pd.DataFrame:
    """Mean and standard deviation per model, plus a Mann-Whitney test against the best model."""
    summary = results.groupby("model", sort=False)[["auc", "alift"]].agg(["mean", "std"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    for metric in ("auc", "alift"):
        best = summary[f"{metric}_mean"].idxmax()
        best_values = results.loc[results["model"] == best, metric]
        summary[f"{metric}_p_vs_best"] = [
            np.nan if name == best else
            mannwhitneyu(best_values, results.loc[results["model"] == name, metric]).pvalue
            for name in summary.index]
    return summary


# --- Phase 2: rolling window over the most recent data ---

def rolling_splits(n_rows: int, test_start: int, window: int, step: int):
    """(train rows, test rows) for each update: the window always ends where the test starts."""
    for start in range(test_start, n_rows, step):
        yield np.arange(start - window, start), np.arange(start, min(start + step, n_rows))


def _rolling_update(name, params, X, y, train_rows, test_rows, seed):
    model = make_model(name, random_state=seed, **params).fit(X.iloc[train_rows], y[train_rows])
    return pd.DataFrame({"row": test_rows, "model": name, "y": y[test_rows],
                         "score": score(model, X.iloc[test_rows])})


def rolling_window(X, y, test_start: int, params: dict, window: int = 20000,
                   step: int = 10, models=MODELS, n_jobs: int = -1,
                   verbose: int = 0) -> pd.DataFrame:
    """Predictions for every test row from every model, retrained at each update.

    params gives each model's fixed hyperparameters (from the modeling phase), as in the paper.
    Scores from different updates are pooled: consecutive windows share all but
    `step` of their `window` rows, so their scores are on the same scale.
    """
    if test_start < window:
        raise ValueError(f"Need {window} rows before the test set, got {test_start}")
    y = np.asarray(y)
    splits = list(rolling_splits(len(X), test_start, window, step))
    jobs = [(name, i, train, test) for name in models for i, (train, test) in enumerate(splits)]
    jobs.sort(key=lambda job: SLOWEST_FIRST.get(job[0], 9))
    parts = Parallel(n_jobs=n_jobs, verbose=verbose)(
        delayed(_rolling_update)(name, params.get(name, {}), X, y, train, test, seed=i)
        for name, i, train, test in jobs)
    return pd.concat(parts, ignore_index=True).sort_values(["model", "row"], ignore_index=True)


def summarize_rolling(predictions: pd.DataFrame, models=MODELS) -> pd.DataFrame:
    """AUC and ALIFT per model over all rolling-window predictions."""
    return pd.DataFrame({name: metrics(g["y"], g["score"])
                         for name, g in predictions.groupby("model")}).T.loc[models]


def bootstrap_difference(predictions: pd.DataFrame, a: str = "NN+", b: str = "NN",
                         n_boot: int = 2000, seed: int = 0) -> pd.DataFrame:
    """Difference in AUC and ALIFT between two models on the same test rows, with a 95% CI.

    Paired bootstrap: each resample draws test rows with replacement and scores both
    models on the same rows.
    """
    wide = predictions.pivot(index="row", columns="model", values="score")
    y = predictions.drop_duplicates("row").set_index("row")["y"].loc[wide.index].to_numpy()
    sa, sb = wide[a].to_numpy(), wide[b].to_numpy()
    rng = np.random.default_rng(seed)
    rows = {}
    for metric, fn in (("auc", roc_auc_score), ("alift", alift)):
        diffs = []
        for _ in range(n_boot):
            i = rng.integers(0, len(y), len(y))
            diffs.append(fn(y[i], sa[i]) - fn(y[i], sb[i]))
        low, high = np.percentile(diffs, [2.5, 97.5])
        rows[metric] = {"difference": fn(y, sa) - fn(y, sb), "ci_low": low, "ci_high": high}
    return pd.DataFrame(rows).T
