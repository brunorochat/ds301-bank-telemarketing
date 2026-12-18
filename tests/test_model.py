import numpy as np
import pytest
from sklearn.model_selection import train_test_split

from pipeline.clean import FEATURES, TARGET, clean, make_preprocessor
from pipeline.load import load_raw
from pipeline.model import (FEATURE_SETS, MODELS, PARAM_GRIDS, NNEnsemble, make_model,
                            score, tune)


@pytest.fixture(scope="module")
def sample():
    """A small stratified sample of the cleaned data, split into train and test."""
    df = clean(load_raw())
    small, _ = train_test_split(df, train_size=1500, stratify=df[TARGET], random_state=0)
    X, y = small[FEATURES], small[TARGET].to_numpy()
    return train_test_split(X, y, test_size=0.3, stratify=y, random_state=0)


@pytest.mark.parametrize("name", MODELS)
def test_every_model_fits_and_scores(sample, name):
    X_train, X_test, y_train, _ = sample
    s = score(make_model(name, random_state=0).fit(X_train, y_train), X_test)
    assert s.shape == (len(X_test),)
    assert np.isfinite(s).all()


def test_unknown_model_is_rejected():
    with pytest.raises(ValueError, match="Unknown model"):
        make_model("RandomForest")


def test_ensemble_averages_its_networks(sample):
    X_train, X_test, y_train, _ = sample
    prep = make_preprocessor().fit(X_train)
    A, B = prep.transform(X_train), prep.transform(X_test)
    ensemble = NNEnsemble(hidden_nodes=2, n_networks=3, random_state=0).fit(A, y_train)
    assert len(ensemble.networks_) == 3
    expected = np.mean([net.predict_proba(B) for net in ensemble.networks_], axis=0)
    np.testing.assert_allclose(ensemble.predict_proba(B), expected)


def test_zero_hidden_nodes_means_no_hidden_layer(sample):
    X_train, _, y_train, _ = sample
    A = make_preprocessor().fit_transform(X_train)
    ensemble = NNEnsemble(hidden_nodes=0, n_networks=1, random_state=0).fit(A, y_train)
    assert ensemble.networks_[0].n_layers_ == 2  # input and output only


def test_layers_override_hidden_nodes(sample):
    X_train, _, y_train, _ = sample
    A = make_preprocessor().fit_transform(X_train)
    ensemble = NNEnsemble(hidden_nodes=6, layers=(12, 6), n_networks=1, random_state=0).fit(A, y_train)
    assert ensemble.networks_[0].hidden_layer_sizes == (12, 6)


def test_feature_set_drops_columns(sample):
    X_train, _, y_train, _ = sample
    full = make_model("NN+", features="all").named_steps["prep"].fit_transform(X_train)
    reduced = make_model("NN+", features="no_redundant").named_steps["prep"].fit_transform(X_train)
    assert full.shape[1] - reduced.shape[1] == len(FEATURE_SETS["no_redundant"])


@pytest.mark.parametrize("name", ["DT", "NN"])
def test_tune_picks_a_grid_value(sample, name):
    X_train, _, y_train, _ = sample
    model, params = tune(name, X_train, y_train, random_state=0)
    (key, value), = params.items()
    assert value in PARAM_GRIDS[name][key]
    assert hasattr(model, "predict_proba")
