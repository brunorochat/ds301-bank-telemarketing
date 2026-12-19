"""Run the pipeline: load -> clean -> analyze -> model -> visualize.

    python main.py                       # everything (modeling takes about 100 minutes on 10 cores)
    python main.py --skip-models         # exploratory analysis only, a few seconds
    python main.py --runs 3 --step 200   # quick check of the modeling stage
    python main.py --jobs 8              # use 8 cores instead of all
    python main.py --resume              # after a crash: reuse the saved modeling phase

Prints the answer to each analytical question and the model comparison, and saves
the charts and result tables in outputs/.
"""
import argparse
import time

import matplotlib
import numpy as np

matplotlib.use("Agg")  # write files only, no windows

from pipeline import analyze, evaluate, visualize  # noqa: E402
from pipeline.clean import FEATURES, TARGET, clean, contact_year  # noqa: E402
from pipeline.load import load_raw  # noqa: E402
from pipeline.model import MODELS  # noqa: E402

TEST_YEAR = 2010  # the most recent year is kept for the rolling window phase, as in the paper


# --- Exploratory analysis ---

def run_analysis(raw, cleaned) -> dict:
    """Answer every analytical question."""
    return {
        "quality": analyze.data_quality(raw),
        "balance": analyze.target_balance(raw),
        "distributions": analyze.numeric_distributions(raw),
        "categories": analyze.rate_by_category(raw),
        "numeric": analyze.rate_by_numeric(raw),
        "correlations": analyze.correlations(raw),
        "leakage": analyze.duration_leakage(raw),
        "drift": analyze.drift_over_time(raw),
        "cleaning": analyze.cleaning_summary(raw, cleaned),
    }


def make_charts(results: dict) -> dict:
    """One chart per question, keyed by the file name it is saved under."""
    base = results["balance"]["rate"]
    categories = results["categories"]
    return {
        "01_target_balance": visualize.plot_target_balance(results["balance"]),
        "02_numeric_distributions": visualize.plot_numeric_distributions(results["distributions"]),
        "03_rate_by_client_profile": visualize.plot_rate_by_category(
            {c: categories[c] for c in analyze.CLIENT_COLUMNS}, base, "Client profile"),
        "04_rate_by_campaign": visualize.plot_rate_by_category(
            {c: categories[c] for c in analyze.CAMPAIGN_COLUMNS}, base, "Campaign", ncols=4),
        "05_rate_by_numeric": visualize.plot_rate_by_numeric(results["numeric"], base),
        "06_correlations": visualize.plot_correlations(results["correlations"]),
        "07_duration_leakage": visualize.plot_duration_leakage(results["leakage"]),
        "08_drift_over_time": visualize.plot_drift_over_time(results["drift"], base),
    }


def print_report(r: dict) -> None:
    q, b, c, d = r["quality"], r["balance"], r["cleaning"], r["drift"]
    corr, leak = r["correlations"], r["leakage"]
    pairs = ", ".join(f"{a}/{b_} {v:.2f}" for (a, b_), v in corr["redundant_pairs"].items())
    print(f"""
Data quality: {q['rows']:,} rows, {q['features']} features, {q['missing']} NaN,
  {q['duplicates']} duplicates, {q['rows_with_unknown']:,} rows with an 'unknown' value
Target: {b['rate']:.1%} subscribed; always predicting 'no' scores {b['always_no_accuracy']:.1%} accuracy
Leakage: duration correlates {leak['correlation']:.2f} with the target \
(median {leak['median_seconds']['no']:.0f}s for no, {leak['median_seconds']['yes']:.0f}s for yes)
Redundant features (|r| >= 0.9): {pairs}
Drift: {d['blocks']['rate'].iloc[0]:.0%} subscribed in the oldest block, \
{d['blocks']['rate'].iloc[-1]:.0%} in the newest; first 80% {d['train_rate']:.1%}, last 20% {d['test_rate']:.1%}
Cleaning: {c['rows_before']:,} x {c['features_before']} -> {c['rows_after']:,} x {c['features_after']}, \
dropped {c['dropped_columns']}, added {c['new_columns']}""")


# --- Modeling ---

def run_models(cleaned, runs: int, window: int, step: int, jobs: int, resume: bool) -> dict:
    """The paper's two phases: holdout runs on the older years, then a rolling window on the last.

    The modeling phase is saved as soon as it ends; with resume=True it is read back
    instead of rerun, so a crash during the rolling window loses only that phase.
    """
    year = contact_year(cleaned).to_numpy()
    X, y = cleaned[FEATURES], cleaned[TARGET].to_numpy()
    older = year < TEST_YEAR
    checkpoint = visualize.OUTPUT_DIR / "holdout_runs.csv"

    start = time.time()
    if resume and checkpoint.exists():
        holdout = evaluate.read_holdout(checkpoint)
        print(f"\nModeling phase loaded from {checkpoint.name} ({holdout['run'].nunique()} runs)",
              flush=True)
    else:
        print(f"\nModeling phase: {runs} runs x {len(MODELS)} models...", flush=True)
        holdout = evaluate.holdout_runs(X[older], y[older], runs=runs, n_jobs=jobs, verbose=5)
        checkpoint.parent.mkdir(exist_ok=True)
        holdout.to_csv(checkpoint, index=False)
        print(f"Modeling phase done in {time.time() - start:.0f}s, saved to {checkpoint.name}", flush=True)
    params = evaluate.chosen_params(holdout)

    start = time.time()
    test_start = int(np.argmax(~older))  # first row of the test year
    print(f"Rolling window phase: window {window:,}, step {step}...", flush=True)
    predictions = evaluate.rolling_window(X, y, test_start, params, window=window, step=step,
                                          n_jobs=jobs, verbose=5)
    print(f"Rolling window phase done in {time.time() - start:.0f}s", flush=True)

    return {
        "holdout": holdout,
        "holdout_summary": evaluate.summarize_holdout(holdout),
        "contribution_runs": evaluate.compare_runs(holdout, "NN+", "NN"),
        "contribution_test": evaluate.bootstrap_difference(predictions, "NN+", "NN"),
        "choices": evaluate.choice_counts(holdout, "NN+"),
        "params": params,
        "predictions": predictions,
        "rolling_summary": evaluate.summarize_rolling(predictions),
        "n_older": int(older.sum()),
        "settings": {"runs": runs, "window": window, "step": step,
                     "updates": int(np.ceil((len(X) - test_start) / step))},
    }


def print_model_report(m: dict) -> None:
    s = m["settings"]
    print(f"\nModeling phase: {s['runs']} runs on {m['n_older']:,} contacts from 2008-2009 "
          "(validation scores)")
    print(m["holdout_summary"].round(3).to_string())
    print("\nChosen hyperparameters (median, or most frequent combination for NN+):", m["params"])
    print(f"\nRolling window phase on {TEST_YEAR}: window {s['window']:,}, step {s['step']}, "
          f"{s['updates']} updates per model")
    print(m["rolling_summary"].round(3).to_string())
    print("\nContribution, NN+ minus NN over the same holdout runs (Wilcoxon signed-rank):")
    print(m["contribution_runs"].round(4).to_string())
    print(f"\nContribution, NN+ minus NN on {TEST_YEAR} (paired bootstrap, 95% CI):")
    print(m["contribution_test"].round(4).to_string())


def save_model_results(m: dict) -> None:
    out = visualize.OUTPUT_DIR
    out.mkdir(exist_ok=True)
    m["holdout"].to_csv(out / "holdout_runs.csv", index=False)
    m["holdout_summary"].to_csv(out / "holdout_summary.csv")
    m["predictions"].to_csv(out / "rolling_predictions.csv", index=False)
    m["rolling_summary"].to_csv(out / "rolling_summary.csv")
    m["contribution_runs"].to_csv(out / "contribution_holdout.csv")
    m["contribution_test"].to_csv(out / "contribution_test.csv")


# --- Entry point ---

def parse_args():
    parser = argparse.ArgumentParser(description="Bank telemarketing pipeline")
    parser.add_argument("--skip-models", action="store_true", help="exploratory analysis only")
    parser.add_argument("--runs", type=int, default=20, help="holdout runs (paper: 20)")
    parser.add_argument("--window", type=int, default=20000, help="rolling window size W (paper: 20000)")
    parser.add_argument("--step", type=int, default=10, help="contacts predicted per update K (paper: 10)")
    parser.add_argument("--jobs", type=int, default=-1, help="CPU cores to use (-1 = all)")
    parser.add_argument("--resume", action="store_true",
                        help="reuse outputs/holdout_runs.csv instead of rerunning the modeling phase")
    return parser.parse_args()


def show(name: str, fig) -> None:
    print(f"  {visualize.save(fig, name).relative_to(visualize.OUTPUT_DIR.parent).as_posix()}")


def main() -> None:
    args = parse_args()
    raw = load_raw()
    cleaned = clean(raw)
    results = run_analysis(raw, cleaned)
    print_report(results)
    print("\nCharts:")
    for name, fig in make_charts(results).items():
        show(name, fig)

    if args.skip_models:
        return
    models = run_models(cleaned, args.runs, args.window, args.step, args.jobs, args.resume)
    print_model_report(models)
    save_model_results(models)
    print("\nCharts and tables:")
    show("09_holdout_results", visualize.plot_holdout_results(models["holdout"], models["n_older"]))
    show("10_rolling_curves",
         visualize.plot_rolling_curves(models["predictions"], models["rolling_summary"]))
    show("11_nn_plus_choices", visualize.plot_nn_plus_choices(models["choices"]))
    show("12_vs_paper", visualize.plot_vs_paper(models["holdout_summary"], models["rolling_summary"]))
    print("  outputs/holdout_runs.csv, holdout_summary.csv, rolling_predictions.csv, rolling_summary.csv,")
    print("  outputs/contribution_holdout.csv, contribution_test.csv")


if __name__ == "__main__":
    main()
