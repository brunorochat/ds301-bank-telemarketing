"""The four models from Moro, Cortez & Rita (2014), rebuilt with scikit-learn, plus NN+.

| Paper (R, rminer)                          | Here (scikit-learn)                                  |
|--------------------------------------------|------------------------------------------------------|
| LR, fitted with BFGS                       | LogisticRegression, lbfgs (a quasi-Newton BFGS)      |
| DT, CART via rpart defaults                | DecisionTreeClassifier, CART; rpart's minsplit=20,   |
|                                            | minbucket=7; pruning strength tuned (see DT_GRID)    |
| NN, 1 hidden layer of H logistic nodes,    | NNEnsemble: 7 MLPClassifier networks, logistic       |
| BFGS 100 epochs, ensemble of Nr=7 networks | activation, lbfgs, 100 iterations, averaged          |
| SVM, Gaussian kernel, C=3, SMO             | SVC, RBF kernel, C=3 (libsvm, an SMO solver)         |

NN+ is this project's contribution: the same 7-network ensemble, but its tuning
also searches the feature set, a second hidden layer and L2 weight decay.

Hyperparameters are chosen the paper's way: an internal holdout inside the
training set (2/3 fit, 1/3 score by AUC), then the best value is refit on the
whole training set.
"""
import warnings

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import ParameterGrid, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from pipeline.clean import make_preprocessor

PAPER_MODELS = ["LR", "DT", "SVM", "NN"]
MODELS = PAPER_MODELS + ["NN+"]

# Grids from the paper (Section 3.1).
NN_GRID = [0, 2, 6, 8, 10, 12]                                     # hidden nodes H
SVM_GRID = [2.0 ** k for k in (-15, -11.4, -7.8, -4.2, -0.6, 3)]   # gamma
# Not in the paper: rpart prunes with cp=0.01, which has no exact scikit-learn
# equivalent, so the pruning strength is tuned the same way as H and gamma.
DT_GRID = [0.0, 0.0001, 0.0002, 0.0005, 0.001, 0.002]               # ccp_alpha

# NN+ (contribution). Feature sets come from the exploratory analysis:
# emp.var.rate and nr.employed correlate at 0.91-0.97 with euribor3m, and
# housing, loan and day_of_week barely change the subscription rate.
FEATURE_SETS = {
    "all": (),
    "no_redundant": ("emp.var.rate", "nr.employed"),
    "no_redundant_weak": ("emp.var.rate", "nr.employed", "housing", "loan", "day_of_week"),
}
NN_PLUS_GRID = {
    "features": list(FEATURE_SETS),
    "layers": [(6,), (24,), (12, 6)],
    "alpha": [0.0001, 10.0],   # L2 weight decay; scikit-learn's default is 0.0001
}

PARAM_GRIDS = {"LR": {}, "DT": {"ccp_alpha": DT_GRID}, "SVM": {"gamma": SVM_GRID},
               "NN": {"hidden_nodes": NN_GRID}, "NN+": NN_PLUS_GRID}


class NNEnsemble(ClassifierMixin, BaseEstimator):
    """Average of n_networks perceptrons that differ only in their starting weights.

    hidden_nodes sets one hidden layer of that size, as in the paper; 0 means no
    hidden layer, which is a logistic regression. layers, if given, overrides it
    with any tuple of layer sizes. Training stops after max_iter iterations, as in
    the paper, so convergence warnings are expected and silenced.
    """

    def __init__(self, hidden_nodes=6, layers=None, alpha=0.0001, n_networks=7,
                 max_iter=100, random_state=None):
        self.hidden_nodes = hidden_nodes
        self.layers = layers
        self.alpha = alpha
        self.n_networks = n_networks
        self.max_iter = max_iter
        self.random_state = random_state

    def _layer_sizes(self):
        if self.layers is not None:
            return tuple(int(n) for n in self.layers)
        hidden = int(self.hidden_nodes)
        return (hidden,) if hidden > 0 else ()

    def fit(self, X, y):
        seeds = np.random.default_rng(self.random_state).integers(0, 2**31 - 1, self.n_networks)
        self.networks_ = []
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            for seed in seeds:
                net = MLPClassifier(self._layer_sizes(), activation="logistic", solver="lbfgs",
                                    alpha=self.alpha, max_iter=self.max_iter,
                                    random_state=int(seed))
                self.networks_.append(net.fit(X, y))
        self.classes_ = self.networks_[0].classes_
        return self

    def predict_proba(self, X):
        return np.mean([net.predict_proba(X) for net in self.networks_], axis=0)


def make_model(name: str, random_state=None, **params) -> Pipeline:
    """A Pipeline: one-hot encoding and scaling (fitted on training data only), then the model.

    For NN+, params may include features (a key of FEATURE_SETS) to drop columns.
    """
    features = params.pop("features", "all")
    if name == "LR":
        model = LogisticRegression(max_iter=1000)
    elif name == "DT":
        model = DecisionTreeClassifier(min_samples_split=20, min_samples_leaf=7,
                                       random_state=random_state)
    elif name == "SVM":
        model = SVC(kernel="rbf", C=3, cache_size=300)  # MB per process; 12 run in parallel
    elif name == "NN":
        model = NNEnsemble(random_state=random_state)
    elif name == "NN+":
        model = NNEnsemble(max_iter=200, random_state=random_state)
    else:
        raise ValueError(f"Unknown model {name!r}; choose from {MODELS}")
    model.set_params(**params)
    return Pipeline([("prep", make_preprocessor(exclude=FEATURE_SETS[features])),
                     ("model", model)])


def score(model, X) -> np.ndarray:
    """A ranking score: higher means more likely to subscribe.

    The SVM gives its decision value. The paper turned it into a probability with
    Platt scaling, but that transformation keeps the order, so AUC and ALIFT are the same.
    """
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


def tune(name: str, X, y, random_state=None):
    """Pick the best hyperparameters on an internal 2/3-1/3 holdout, then refit on all of X.

    Returns (fitted model, chosen parameters).
    """
    candidates = list(ParameterGrid(PARAM_GRIDS[name]))
    if candidates == [{}]:
        return make_model(name, random_state).fit(X, y), {}
    X_fit, X_val, y_fit, y_val = train_test_split(
        X, y, test_size=1 / 3, stratify=y, random_state=random_state)
    aucs = [roc_auc_score(y_val, score(make_model(name, random_state, **dict(c))
                                       .fit(X_fit, y_fit), X_val))
            for c in candidates]
    best = candidates[int(np.argmax(aucs))]
    return make_model(name, random_state, **dict(best)).fit(X, y), best
