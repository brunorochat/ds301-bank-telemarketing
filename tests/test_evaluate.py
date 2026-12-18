import numpy as np
import pandas as pd
import pytest

from pipeline.evaluate import (alift, bootstrap_difference, chosen_params, compare_runs,
                               lift_curve, rolling_splits)


# --- ALIFT and the lift curve ---

def test_lift_curve_runs_from_origin_to_one():
    called, reached = lift_curve([0, 1, 0, 1], [0.1, 0.9, 0.3, 0.6])
    assert (called[0], reached[0]) == (0, 0)
    assert (called[-1], reached[-1]) == (1, 1)


def test_alift_perfect_ranking():
    # 2 subscribers out of 10, ranked first: the area is 1 - p/2 = 0.9 with p = 0.2.
    y = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
    assert alift(y, -np.arange(10)) == pytest.approx(0.9)


def test_alift_worst_ranking():
    # Subscribers ranked last: the area is p/2 = 0.1.
    y = np.array([0, 0, 0, 0, 0, 0, 0, 0, 1, 1])
    assert alift(y, -np.arange(10)) == pytest.approx(0.1)


def test_alift_random_ranking_is_about_half():
    rng = np.random.default_rng(0)
    y = rng.random(20000) < 0.11
    assert alift(y, rng.random(20000)) == pytest.approx(0.5, abs=0.01)


def test_alift_ties_do_not_depend_on_row_order():
    # A constant score ranks nobody ahead, whatever the row order: the curve is the diagonal.
    assert alift([1, 0, 0, 0], np.zeros(4)) == pytest.approx(0.5)
    assert alift([0, 0, 0, 1], np.zeros(4)) == pytest.approx(0.5)


# --- Rolling window ---

def test_rolling_splits_never_train_on_the_future():
    splits = list(rolling_splits(n_rows=130, test_start=100, window=50, step=10))
    assert len(splits) == 3
    for train, test in splits:
        assert len(train) == 50
        assert train[-1] + 1 == test[0]       # the window ends where the test starts
        assert np.all(np.diff(train) == 1)    # consecutive rows


def test_rolling_splits_predict_every_test_row_once():
    tested = np.concatenate([test for _, test in rolling_splits(127, 100, 50, 10)])
    assert tested.tolist() == list(range(100, 127))  # the last step is shorter


# --- Choosing hyperparameters and comparing models ---

def test_chosen_params_median_and_most_frequent_combination():
    results = pd.DataFrame([
        {"model": "NN", "run": 0, "hidden_nodes": 2.0},
        {"model": "NN", "run": 1, "hidden_nodes": 6.0},
        {"model": "NN", "run": 2, "hidden_nodes": 12.0},
        {"model": "NN", "run": 3, "hidden_nodes": 8.0},
        {"model": "NN+", "run": 0, "features": "all", "layers": (6,), "alpha": 10.0},
        {"model": "NN+", "run": 1, "features": "all", "layers": (6,), "alpha": 10.0},
        {"model": "NN+", "run": 2, "features": "no_redundant", "layers": (24,), "alpha": 0.0001},
        {"model": "LR", "run": 0},
    ])
    params = chosen_params(results)
    assert params["NN"] == {"hidden_nodes": 6}        # lower median of 2, 6, 8, 12: a grid value
    assert isinstance(params["NN"]["hidden_nodes"], int)
    assert params["NN+"] == {"features": "all", "layers": (6,), "alpha": 10.0}
    assert params["LR"] == {}


def test_compare_runs_pairs_by_run():
    results = pd.DataFrame(
        [{"model": "NN", "run": r, "auc": 0.70 + r / 100, "alift": 0.60} for r in range(6)]
        + [{"model": "NN+", "run": r, "auc": 0.72 + r / 100, "alift": 0.61} for r in range(6)])
    table = compare_runs(results, "NN+", "NN")
    assert table.loc["auc", "mean_difference"] == pytest.approx(0.02)
    assert table.loc["auc", "runs_better"] == 6


def test_bootstrap_difference_of_identical_models_is_zero():
    rng = np.random.default_rng(0)
    y = (rng.random(300) < 0.3).astype(int)
    s = rng.random(300) + y
    predictions = pd.concat([pd.DataFrame({"row": range(300), "model": m, "y": y, "score": s})
                             for m in ("NN", "NN+")])
    table = bootstrap_difference(predictions, "NN+", "NN", n_boot=50)
    assert (table.abs() < 1e-12).all().all()
