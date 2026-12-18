import numpy as np
import pandas as pd
import pytest

from pipeline.clean import (BINARY, CATEGORICAL, FEATURES, NUMERIC, TARGET,
                            clean, make_preprocessor)
from pipeline.load import EXPECTED_COLUMNS, load_raw


def make_row(**overrides):
    """One raw contact with typical values; override any column."""
    row = {
        "age": 40, "job": "admin.", "marital": "married", "education": "high.school",
        "default": "no", "housing": "yes", "loan": "no", "contact": "cellular",
        "month": "may", "day_of_week": "mon", "duration": 200, "campaign": 1,
        "pdays": 999, "previous": 0, "poutcome": "nonexistent", "emp.var.rate": 1.1,
        "cons.price.idx": 93.994, "cons.conf.idx": -36.4, "euribor3m": 4.857,
        "nr.employed": 5191.0, "y": "no",
    }
    row.update(overrides)
    return row


def frame(*rows):
    return pd.DataFrame(list(rows), columns=EXPECTED_COLUMNS)


# --- Each cleaning rule, on small hand-made data ---

def test_exact_duplicates_are_dropped():
    out = clean(frame(make_row(), make_row(), make_row(age=50)))
    assert len(out) == 2


def test_rows_differing_only_in_duration_are_kept():
    # Separate calls: duplicates must be checked before duration is dropped.
    out = clean(frame(make_row(duration=100), make_row(duration=300)))
    assert len(out) == 2


def test_duration_is_dropped():
    assert "duration" not in clean(frame(make_row())).columns


def test_pdays_becomes_contact_flag():
    out = clean(frame(make_row(pdays=999), make_row(pdays=6)))
    assert out["was_contacted_before"].tolist() == [0, 1]
    assert "pdays" not in out.columns


def test_default_becomes_unknown_flag():
    out = clean(frame(make_row(default="no"), make_row(default="unknown"),
                      make_row(default="yes")))
    assert out["default_unknown"].tolist() == [0, 1, 0]
    assert "default" not in out.columns


def test_campaign_is_log_transformed():
    out = clean(frame(make_row(campaign=1), make_row(campaign=56)))
    np.testing.assert_allclose(out["campaign_log"], np.log1p([1, 56]))
    assert "campaign" not in out.columns


def test_target_is_binary():
    out = clean(frame(make_row(y="yes"), make_row(y="no")))
    assert out[TARGET].tolist() == [1, 0]


def test_unknown_category_is_kept():
    out = clean(frame(make_row(job="unknown")))
    assert out.loc[0, "job"] == "unknown"


def test_input_is_not_modified():
    raw = frame(make_row(), make_row())
    before = raw.copy()
    clean(raw)
    pd.testing.assert_frame_equal(raw, before)


# --- The real dataset ---

@pytest.fixture(scope="module")
def cleaned():
    return clean(load_raw())


def test_real_data_shape(cleaned):
    assert cleaned.shape == (41176, 20)
    assert list(cleaned.columns) == FEATURES + [TARGET]


def test_real_data_has_no_missing_values(cleaned):
    assert cleaned.isna().sum().sum() == 0


def test_real_data_keeps_date_order(cleaned):
    # Rows are in date order; the subscription rate rises sharply in the last fifth.
    cut = int(len(cleaned) * 0.8)
    assert cleaned[TARGET].iloc[cut:].mean() > 3 * cleaned[TARGET].iloc[:cut].mean()


def test_preprocessor_output(cleaned):
    X = make_preprocessor().fit_transform(cleaned[FEATURES])
    n_categories = sum(cleaned[c].nunique() for c in CATEGORICAL)
    assert X.shape == (len(cleaned), n_categories + len(NUMERIC) + len(BINARY))
    scaled = X[:, n_categories:n_categories + len(NUMERIC)]
    np.testing.assert_allclose(scaled.mean(axis=0), 0, atol=1e-9)
    np.testing.assert_allclose(scaled.std(axis=0), 1, atol=1e-9)
