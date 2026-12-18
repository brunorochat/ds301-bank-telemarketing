import pandas as pd
import pytest

from pipeline.load import EXPECTED_COLUMNS, load_raw


@pytest.fixture(scope="module")
def raw():
    return load_raw()


def test_shape(raw):
    assert raw.shape == (41188, 21)


def test_expected_columns(raw):
    assert list(raw.columns) == EXPECTED_COLUMNS


def test_target_values(raw):
    assert set(raw["y"]) == {"yes", "no"}
    assert (raw["y"] == "yes").sum() == 4640


def test_no_nan(raw):
    # Missing values are coded as "unknown", not NaN.
    assert raw.isna().sum().sum() == 0


def test_numeric_columns_are_numeric(raw):
    for col in ["age", "duration", "campaign", "pdays", "previous", "euribor3m", "nr.employed"]:
        assert pd.api.types.is_numeric_dtype(raw[col]), col


def test_wrong_separator_is_rejected(tmp_path):
    path = tmp_path / "comma.csv"
    pd.DataFrame({c: [1] for c in EXPECTED_COLUMNS}).to_csv(path, index=False)  # commas, not ;
    with pytest.raises(ValueError, match="missing columns"):
        load_raw(path)
