"""Export one tidy CSV per slide into presentation/data/, for rebuilding the deck's charts.

Uses only the raw data, the saved results in outputs/ and the paper's published tables,
so it runs in seconds and never retrains a model:

    python presentation/export_slide_data.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pipeline import analyze, evaluate  # noqa: E402
from pipeline.clean import clean, contact_year  # noqa: E402
from pipeline.load import load_raw  # noqa: E402

OUT = ROOT / "outputs"
DATA = Path(__file__).resolve().parent / "data"
MODELS = ["LR", "DT", "SVM", "NN", "NN+"]

# Moro, Cortez & Rita (2014). Table 3: modeling phase. Table 5: rolling window on the last year.
PAPER = pd.DataFrame({
    "model": ["LR", "DT", "SVM", "NN"],
    "validation_auc": [0.900, 0.833, 0.891, 0.929],
    "validation_alift": [0.849, 0.756, 0.844, 0.878],
    "last_year_auc": [0.715, 0.757, 0.767, 0.794],
    "last_year_alift": [0.626, 0.651, 0.656, 0.672],
})
PAPER_REACH_AT_HALF = 0.79

# Table 2: AUC of the paper's NN as each group of features was added, in order.
PAPER_FEATURE_STEPS = [
    # factor, paper attributes, AUC after adding, in the public data?, public equivalent
    ("Interest rate offered", "nat.avg.rate, suited.rate, dif.best.rate.avg", 0.781, "no", ""),
    ("Agent gender", "ag.sex", 0.793, "no", ""),
    ("Agent experience", "ag.generic, ag.created", 0.799, "no", ""),
    ("Client-bank relationship", "cli.house.loan, cli.affluent, cli.indiv.credit, cli.salary.account",
     0.805, "partial", "housing, loan"),
    ("Phone call context", "call.dir, call.nr.schedules, call.prev.durations", 0.809, "partial",
     "campaign (calls in this campaign); no call direction"),
    ("Date and time", "call.month", 0.810, "yes", "month"),
    ("Bank profiling indicators", "cli.sec.group, cli.agreggate, cli.profile", 0.927, "no", ""),
    ("Social and economic indicators", "emp.var.rate, cons.price.idx, cons.conf.idx, euribor3m, nr.employed",
     0.929, "yes", "same five indicators"),
]


def save(df: pd.DataFrame, name: str) -> None:
    df.to_csv(DATA / f"{name}.csv", index=False)
    print(f"  {name}.csv  ({len(df)} rows)")


def slide_02(raw):
    tb = analyze.target_balance(raw)
    df = pd.DataFrame({"outcome": ["subscribed", "did not subscribe"],
                       "contacts": [int(tb["counts"]["yes"]), int(tb["counts"]["no"])]})
    df["share"] = (df["contacts"] / df["contacts"].sum()).round(4)
    save(df, "02_target_balance")


def slide_03(raw):
    cols = ["age", "job", "marital", "education", "contact", "month", "campaign",
            "poutcome", "euribor3m", "y"]
    rng = np.random.default_rng(7)
    yes = raw.index[raw["y"] == "yes"]
    no = raw.index[raw["y"] == "no"]
    picks = np.sort(np.r_[rng.choice(yes, 3, replace=False), rng.choice(no, 5, replace=False)])
    sample = raw.loc[picks, cols].rename(columns={"campaign": "calls_this_campaign",
                                                  "poutcome": "previous_outcome",
                                                  "y": "subscribed"})
    save(sample, "03_sample_rows")

    year = contact_year(raw)
    public = {
        "contacts": len(raw),
        "first_contact": "2008-05",
        "last_contact": "2010-11",
        "years_covered": 2.5,
        "features_available": raw.shape[1] - 1,
        "features_used": len(clean(raw).columns) - 1,
        "subscription_rate": round(float((raw["y"] == "yes").mean()), 4),
        "test_period_contacts": int((year == 2010).sum()),
    }
    paper = {
        "contacts": 52944,
        "first_contact": "2008-05",
        "last_contact": "2013-06",
        "years_covered": 5.1,
        "features_available": 150,
        "features_used": 22,
        "subscription_rate": round(6557 / 52944, 4),
        "test_period_contacts": 1293,
    }
    df = pd.DataFrame({"metric": list(paper), "paper": list(paper.values()),
                       "public_data": [public[k] for k in paper]})
    save(df, "03_paper_vs_public")


# The UCI documentation groups the 20 input columns into four families (bank-additional-names.txt).
COLUMN_GROUPS = {
    "Client": ["age", "job", "marital", "education", "default", "housing", "loan"],
    "Last contact": ["contact", "month", "day_of_week", "duration"],
    "Campaign history": ["campaign", "pdays", "previous", "poutcome"],
    "Economy": ["emp.var.rate", "cons.price.idx", "cons.conf.idx", "euribor3m", "nr.employed"],
    "Target": ["y"],
}

# Plain-English meaning of the column names that are not self-explanatory (from bank-additional-names.txt).
# "|" splits a meaning over two lines on the slide; clear names (age, job, ...) have none.
COLUMN_MEANINGS = {
    "default": "has credit in default?|unpaid debt",
    "housing": "has a home loan?",
    "loan": "has a personal loan?",
    "contact": "mobile or landline",
    "day_of_week": "weekday of the call",
    "duration": "call length (seconds)|known only after the call",
    "campaign": "calls to this client|in this campaign",
    "pdays": "days since a call in|the last campaign",
    "previous": "calls before|this campaign",
    "poutcome": "result of the|last campaign",
    "emp.var.rate": "change in employment|quarterly",
    "cons.price.idx": "consumer price index|inflation, monthly",
    "cons.conf.idx": "consumer confidence|monthly survey",
    "euribor3m": "3-month interest rate|banks lend each other",
    "nr.employed": "number of people|employed, quarterly",
    "y": "did the client|subscribe?",
}


def slide_03_duplicates(raw):
    """One real pair of exact duplicate rows (original + copy), for the data-at-a-glance slide."""
    cols = ["age", "job", "marital", "education", "contact", "month", "campaign",
            "poutcome", "euribor3m", "y"]
    dup = raw[raw.duplicated(keep=False)]
    first = dup.groupby(list(raw.columns), dropna=False).head(2)
    key = first.iloc[0]
    pair = first[(first == key).all(axis=1)].head(2)
    out = pair[cols].rename(columns={"campaign": "calls_this_campaign", "poutcome": "previous_outcome",
                                     "y": "subscribed"})
    out.insert(0, "row", pair.index + 1)
    out["is_copy"] = [0, 1]
    out["copies_removed"] = len(raw) - len(raw.drop_duplicates())
    out["columns_identical"] = raw.shape[1]
    save(out, "03_duplicate_pair")


def slide_03_columns(raw):
    """One row per raw column: its family, type, distinct values and share of 'unknown'."""
    rows = []
    for group, cols in COLUMN_GROUPS.items():
        for c in cols:
            x = raw[c]
            rows.append({"column": c, "group": group,
                         "kind": "numeric" if pd.api.types.is_numeric_dtype(x) else "categorical",
                         "distinct": int(x.nunique()),
                         "unknown_share": round(float((x.astype(str) == "unknown").mean()), 4),
                         "meaning": COLUMN_MEANINGS.get(c, "")})
    assert len(rows) == raw.shape[1], "every raw column must be listed once"
    save(pd.DataFrame(rows), "03_columns")


def slide_04(raw):
    year = contact_year(raw)
    yes = (raw["y"] == "yes")
    df = (pd.DataFrame({"year": year, "subscribed": yes})
          .groupby("year")["subscribed"].agg(contacts="size", subscribers="sum", rate="mean")
          .reset_index())
    df["rate"] = df["rate"].round(4)
    save(df, "04_rate_by_year")

    drift = analyze.drift_over_time(raw)["blocks"].reset_index()
    drift["rate"] = drift["rate"].round(4)
    drift["euribor3m"] = drift["euribor3m"].round(3)
    drift = drift.rename(columns={"block": "time_block_1_to_10", "euribor3m": "euribor3m_avg"})
    save(drift, "04_rate_by_time_block")

    rows = []
    cats = analyze.rate_by_category(raw, ["poutcome", "contact"])
    nums = analyze.rate_by_numeric(raw)
    labels = {"poutcome": "Previous campaign outcome", "contact": "Contact type",
              "age_group": "Age group", "campaign": "Calls in this campaign",
              "previous_contact": "Contacted before"}
    for key, table in {**cats, **nums}.items():
        for group, r in table.iterrows():
            rows.append({"signal": labels[key], "group": str(group),
                         "contacts": int(r["contacts"]), "rate": round(float(r["rate"]), 4)})
    save(pd.DataFrame(rows), "04_strongest_signals")


def slide_05(raw, cleaned):
    deduped = raw.drop_duplicates()
    steps = [
        (1, "Drop exact duplicate rows", "Copies add no information", len(deduped), 20),
        (2, "Drop duration", "Known only after the call ends: leaks the outcome", len(deduped), 19),
        (3, "pdays to was_contacted_before (0/1)", "999 is a code for never contacted, not a number",
         len(deduped), 19),
        (4, "default to default_unknown (0/1)", "Only 3 clients said yes; the signal is not answering",
         len(deduped), 19),
        (5, "campaign to log(1 + campaign)", "Heavily skewed: skewness 4.76 to 1.35", len(deduped), 19),
        (6, "y to 1/0", "Models need a numeric target", len(cleaned), cleaned.shape[1] - 1),
    ]
    df = pd.DataFrame(steps, columns=["step", "change", "reason", "rows_after", "features_after"])
    save(df, "05_cleaning_steps")

    d = raw.groupby("y")["duration"].agg(median_seconds="median", mean_seconds="mean", contacts="size")
    d = d.rename(index={"yes": "subscribed", "no": "did not subscribe"}).reset_index()
    d = d.rename(columns={"y": "outcome"})
    d["mean_seconds"] = d["mean_seconds"].round(0).astype(int)
    d["median_seconds"] = d["median_seconds"].astype(int)
    save(d, "05_duration_by_outcome")


def slide_06():
    df = PAPER.copy()
    df["paper_reach_calling_top_half"] = np.where(df["model"] == "NN", PAPER_REACH_AT_HALF, np.nan)
    save(df, "06_paper_results")


def slide_07(holdout):
    params = evaluate.chosen_params(holdout)
    counts = {m: evaluate.choice_counts(holdout, m) for m in ["DT", "SVM", "NN", "NN+"]}

    def share(m):
        if m not in counts:
            return ""
        key = next(iter(counts[m]))
        top = counts[m][key]
        return f"{top.iloc[0]} of {top.sum()} runs" if len(counts[m]) == 1 else ""

    gamma = params["SVM"]["gamma"]
    df = pd.DataFrame([
        ("LR", "Logistic regression", "LogisticRegression", "none", ""),
        ("DT", "CART decision tree (rpart defaults)", "DecisionTreeClassifier, min split 20, min leaf 7",
         f"ccp_alpha = {params['DT']['ccp_alpha']}", share("DT")),
        ("SVM", "Gaussian kernel, C = 3, gamma tuned", "SVC, RBF kernel, C = 3, same gamma grid",
         f"gamma = 2^{np.log2(gamma):.1f} (paper median: 2^-7.8)", share("SVM")),
        ("NN", "1 hidden layer, 7 averaged networks, H tuned", "7 averaged MLPClassifiers, same H grid",
         f"H = {params['NN']['hidden_nodes']} hidden nodes (paper: 6)", share("NN")),
        ("NN+", "(my contribution)", "NN + feature selection, deeper/wider layers, weight decay",
         f"{params['NN+']['features']} features, layers {params['NN+']['layers']}, alpha = {params['NN+']['alpha']}",
         ""),
    ], columns=["model", "paper_setting", "my_setting", "chosen_hyperparameter", "how_often_chosen"])
    save(df, "07_models")

    n_old = int(holdout.attrs.get("n_rows", 39118))
    phases = pd.DataFrame([
        ("Modeling phase", "2008-2009", n_old, "20 random splits: 2/3 train, 1/3 validation",
         "20 runs x 5 models"),
        ("Rolling window", "2010", 2058, "Train on the previous 20,000 contacts, predict the next 10, slide",
         "206 retrainings per model"),
    ], columns=["phase", "period", "contacts", "procedure", "scale"])
    save(phases, "07_method_phases")


def slide_08(holdout_summary, rolling_summary, holdout):
    df = pd.DataFrame({"model": MODELS})
    df["validation_auc_mine"] = df["model"].map(holdout_summary["auc_mean"]).round(3)
    df["validation_auc_sd_mine"] = df["model"].map(holdout_summary["auc_std"]).round(3)
    df["last_year_auc_mine"] = df["model"].map(rolling_summary["auc"]).round(3)
    df["validation_alift_mine"] = df["model"].map(holdout_summary["alift_mean"]).round(3)
    df["last_year_alift_mine"] = df["model"].map(rolling_summary["alift"]).round(3)
    df = df.merge(PAPER.rename(columns=lambda c: c if c == "model" else f"{c}_paper"), how="left")
    df["validation_auc_gap"] = (df["validation_auc_mine"] - df["validation_auc_paper"]).round(3)
    df["last_year_auc_gap"] = (df["last_year_auc_mine"] - df["last_year_auc_paper"]).round(3)
    order = ["model", "validation_auc_mine", "validation_auc_paper", "validation_auc_gap",
             "last_year_auc_mine", "last_year_auc_paper", "last_year_auc_gap",
             "validation_auc_sd_mine", "validation_alift_mine", "validation_alift_paper",
             "last_year_alift_mine", "last_year_alift_paper"]
    save(df[order], "08_results_vs_paper")

    long = []
    for _, r in df.iterrows():
        for phase, col in [("validation", "validation_auc"), ("last_year", "last_year_auc")]:
            long.append({"model": r["model"], "phase": phase, "source": "mine", "auc": r[f"{col}_mine"]})
            if pd.notna(r[f"{col}_paper"]):
                long.append({"model": r["model"], "phase": phase, "source": "paper", "auc": r[f"{col}_paper"]})
    save(pd.DataFrame(long), "08_results_vs_paper_long")

    runs = holdout[["model", "run", "auc", "alift"]].copy()
    runs[["auc", "alift"]] = runs[["auc", "alift"]].round(4)
    save(runs, "08_validation_runs")


def slide_08_pairs(holdout):
    """NN against each other model on the same 20 splits: paired, so a Wilcoxon signed-rank test."""
    from scipy.stats import wilcoxon
    auc = holdout.pivot(index="run", columns="model", values="auc")
    rows = []
    for m in ["LR", "DT", "SVM", "NN+"]:
        diff = auc["NN"] - auc[m]
        rows.append({"model": m, "nn_minus_model": round(float(diff.mean()), 4),
                     "nn_better_in_runs": int((diff > 0).sum()), "runs": len(diff),
                     "wilcoxon_p": float(f"{wilcoxon(auc['NN'], auc[m]).pvalue:.3g}")})
    save(pd.DataFrame(rows), "08_nn_vs_each_model")


def slide_09():
    df = pd.DataFrame(PAPER_FEATURE_STEPS, columns=["feature_group", "paper_attributes", "paper_auc_after_adding",
                                                    "in_public_data", "public_equivalent"])
    df.insert(0, "step", range(1, len(df) + 1))
    df["auc_gain"] = df["paper_auc_after_adding"].diff().fillna(df["paper_auc_after_adding"].iloc[0]).round(3)
    save(df, "09_paper_feature_steps")

    ref = pd.DataFrame([
        ("My best model (NN), validation", 0.754),
        ("Paper's NN, all features, validation", 0.929),
        ("Paper's NN before bank profiling features", 0.810),
        ("Paper's interest-rate features alone", 0.781),
    ], columns=["reference", "auc"])
    save(ref, "09_reference_lines")


def slide_10(predictions):
    grid = np.linspace(0, 1, 101)
    rows = {"share_called": grid.round(2), "random": grid.round(4)}
    reach = []
    for m in MODELS:
        g = predictions[predictions["model"] == m]
        called, reached = evaluate.lift_curve(g["y"], g["score"])
        rows[m] = np.interp(grid, called, reached).round(4)
        reach.append({"source": f"{m} (mine)", "reach_calling_top_half": round(float(np.interp(0.5, called, reached)), 4)})
    save(pd.DataFrame(rows), "10_lift_curve_2010")
    reach += [{"source": "NN (paper)", "reach_calling_top_half": PAPER_REACH_AT_HALF},
              {"source": "Random calling", "reach_calling_top_half": 0.5}]
    save(pd.DataFrame(reach), "10_reach_at_half")


def slide_11(holdout):
    runs = pd.read_csv(OUT / "contribution_holdout.csv", index_col=0)
    test = pd.read_csv(OUT / "contribution_test.csv", index_col=0)
    df = pd.DataFrame([
        {"comparison": "Validation, same 20 splits", "metric": "AUC",
         "nn_plus_minus_nn": round(runs.loc["auc", "mean_difference"], 4),
         "ci_low": None, "ci_high": None, "p_value": round(runs.loc["auc", "p_value"], 4),
         "nn_plus_better_in_runs": f"{int(runs.loc['auc', 'runs_better'])} of {int(runs.loc['auc', 'runs'])}",
         "test": "Wilcoxon signed-rank"},
        {"comparison": "2010 rolling window", "metric": "AUC",
         "nn_plus_minus_nn": round(test.loc["auc", "difference"], 4),
         "ci_low": round(test.loc["auc", "ci_low"], 4), "ci_high": round(test.loc["auc", "ci_high"], 4),
         "p_value": None, "nn_plus_better_in_runs": "", "test": "Paired bootstrap, 95% CI"},
    ])
    save(df, "11_nn_vs_nn_plus")

    pair = holdout[holdout["model"].isin(["NN", "NN+"])].pivot(index="run", columns="model", values="auc")
    pair = pair.round(4).reset_index().rename(columns={"NN": "nn_auc", "NN+": "nn_plus_auc"})
    pair["difference"] = (pair["nn_plus_auc"] - pair["nn_auc"]).round(4)
    save(pair, "11_nn_vs_nn_plus_by_run")

    rows = []
    names = {"features": "Feature set", "layers": "Hidden layers", "alpha": "Weight decay (alpha)"}
    for key, counts in evaluate.choice_counts(holdout, "NN+").items():
        for option, n in counts.items():
            rows.append({"choice": names[key], "option": option, "runs": int(n)})
    save(pd.DataFrame(rows), "11_nn_plus_choices")


def main():
    DATA.mkdir(exist_ok=True)
    raw = load_raw()
    cleaned = clean(raw)
    holdout = evaluate.read_holdout(OUT / "holdout_runs.csv")
    holdout_summary = pd.read_csv(OUT / "holdout_summary.csv", index_col=0)
    rolling_summary = pd.read_csv(OUT / "rolling_summary.csv", index_col=0)
    predictions = pd.read_csv(OUT / "rolling_predictions.csv")

    print(f"Writing slide data to {DATA.relative_to(ROOT)}/")
    slide_02(raw)
    slide_03(raw)
    slide_03_columns(raw)
    slide_03_duplicates(raw)
    slide_04(raw)
    slide_05(raw, cleaned)
    slide_06()
    slide_07(holdout)
    slide_08(holdout_summary, rolling_summary, holdout)
    slide_08_pairs(holdout)
    slide_09()
    slide_10(predictions)
    slide_11(holdout)


if __name__ == "__main__":
    main()
