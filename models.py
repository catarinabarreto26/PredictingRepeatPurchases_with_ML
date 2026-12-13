"""
models.py - Helper File

This helper file contains the code shared by the model notebooks (4.x) and by notebook 5,
where the models are compared and the final one is deployed. Every model is evaluated in
exactly the same way, so the code that does it lives in one file:

1. Loading the data: 
    - the cleaned data and the preprocessing recipe of notebook 2;
    - the features selected in notebook 3.
2. The model pipeline: preprocessing of notebook 2 -> features of notebook 3 -> model.
3. Hyperparameter search on the 5 folds.
4. Out-of-fold probabilities:
    - for each fold, the model is fitted on the training part only and gives a probability to every row of the validation part.
5. The decision threshold, chosen on those probabilities.
6. The metrics of each fold.
7. Saving and loading the results of each model, so that notebook 5 can compare them.

Everything that learns from the data stays inside the pipeline, so in every fold the
validation part never influences what is learned (as in preprocessing.py).
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.metrics import (balanced_accuracy_score, f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, ParameterGrid, RandomizedSearchCV
from sklearn.pipeline import Pipeline

import preprocessing as pp

OUT = Path("artifacts")

# Same search budget for every model: a complete search is performed on a grid with up to 60 combinations and a larger one is sampled with 60 random combinations.
# With the same budget, no model wins only because it was given more combinations to try.
SEARCH_BUDGET = 60

# Candidate decision thresholds
THRESHOLDS = np.round(np.arange(0.05, 0.951, 0.01), 2)


#########################################################################################
# 1. Loading the data
#########################################################################################
def load_data(out=OUT):
    """
    Loads everything the model notebooks need from notebooks 2 and 3.

    Returns a dictionary with:
    - recipe and features: preprocessing options and selected features;
    - X_dev, y_dev and folds: the development subset, sorted by date, and its 5 folds (the same
    5 folds used in notebooks 2 and 3);
    - X_final, y_final: the final validation subset, used only once in notebook 5;
    - X_all, y_all: development + gap + final validation, for the final training in notebook 5.
    """
    train = pp.load_clean(out / "train_clean.csv").sort_values(pp.DATE, kind="stable")
    
    with open(out / "preprocessing_recipe.json") as f:
        recipe = json.load(f)
    with open(out / "selected_features.json") as f:
        features = json.load(f)

    dev = train[train["set"] == "Development"]
    final = train[train["set"] == "Final validation"]
    X_dev, y_dev = pp.features_and_target(dev)
    X_final, y_final = pp.features_and_target(final)
    X_all, y_all = pp.features_and_target(train)

    tscv, _ = pp.time_series_cv(dev[pp.DATE], n_splits=5)
    folds = list(tscv.split(X_dev))

    return {"recipe": recipe, "features": features,
            "X_dev": X_dev, "y_dev": y_dev, "folds": folds,
            "X_final": X_final, "y_final": y_final,
            "X_all": X_all, "y_all": y_all}

    
#########################################################################################
# 2. The model pipeline
#########################################################################################
class SelectFeatures(BaseEstimator, TransformerMixin):
    """
    Fits the preprocessing of notebook 2 and keeps only the features selected in notebook 3.

    The features were selected after the preprocessing, so the whole preprocessing is fitted
    first and only then the selected columns are kept (same order used in notebook 3 to
    evaluate the final feature set).
    """
    def __init__(self, preprocessor, features):
        self.preprocessor = preprocessor
        self.features = features

    def fit(self, X, y=None):
        self.preprocessor_ = clone(self.preprocessor).fit(X, y)
        names = list(self.preprocessor_.get_feature_names_out())
        missing = [c for c in self.features if c not in names]
        if missing:
            raise ValueError(f"Selected features not produced by the preprocessing: {missing}")
        self.positions_ = [names.index(c) for c in self.features]
        return self

    def transform(self, X):
        return np.asarray(self.preprocessor_.transform(X))[:, self.positions_]

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.features, dtype=object)

def make_model_pipeline(model, recipe, features):
    """
    Full pipeline: 
    feature engineering -> preprocessing -> selected features -> model.
    """
    return Pipeline([
        ("feature_eng", pp.FeatureEngineer(active=recipe["feature_engineering"])),
        ("pre", SelectFeatures(pp.make_preprocessor(recipe), features)),
        ("model", model),
    ])

    
#########################################################################################
# 3. Hyperparameter search
#########################################################################################
def run_search(pipeline, space, X, y, folds, budget=SEARCH_BUDGET):
    """
    Searches the hyperparameters on the 5 folds.

    - Up to 60 combinations: GridSearchCV tries all of them.
    - More than 60: RandomizedSearchCV tries 60 of them, drawn at random.

    F1-Score chooses the winner and ROC-AUC is recorded beside it. 
    The training scores are kept to check overfitting.
    The winner is refitted on the whole development subset.
    """
    n_combinations = len(ParameterGrid(space))
    settings = dict(scoring={"f1": "f1", "roc_auc": "roc_auc"}, refit="f1", cv=folds,
                    return_train_score=True, n_jobs=-1, error_score="raise")
    if n_combinations <= budget:
        search = GridSearchCV(pipeline, space, **settings)
    else:
        search = RandomizedSearchCV(pipeline, space, n_iter=budget,
                                    random_state=pp.RANDOM_STATE, **settings)
    print(f"{type(search).__name__}: {min(n_combinations, budget)} of {n_combinations} combinations, each on {len(folds)} folds")
    return search.fit(X, y)

def search_table(search, top=10):
    """The `top` combinations of a search, from the best mean validation F1 down."""
    results = pd.DataFrame(search.cv_results_)
    n_folds = sum(c.startswith("split") and c.endswith("_test_f1") for c in results.columns)
    val_f1 = results[[f"split{k}_test_f1" for k in range(n_folds)]]
    table = pd.DataFrame({
        "Hyperparameters": results["params"].map(
            lambda p: ", ".join(f"{k.split('__')[-1]}={v}" for k, v in p.items())),
        "Train F1": results["mean_train_f1"],
        "Val F1": val_f1.mean(axis=1),
        "Val F1 std": val_f1.std(axis=1, ddof=1),
        "Gap (train - val)": results["mean_train_f1"] - val_f1.mean(axis=1),
        "Val ROC-AUC": results["mean_test_roc_auc"],
    })
    return table.sort_values("Val F1", ascending=False, kind="stable").head(top)

    
#########################################################################################
# 4. Out-of-fold probabilities
#########################################################################################
def oof_probabilities(pipeline, X, y, folds):
    """
    In each fold, the model is trained on the training part only and then gives a probability
    to each row of the validation part.

    These rows were not used to train it, so these are honest probabilities: the out-of-fold
    probabilities. They are used to choose the threshold (Section 5 of this file) and to
    compare the models (notebook 5).
    
    Training-part probabilities are also kept, only to check overfitting (fold_metrics).
    """
    fold_probs = []
    for k, (train_idx, val_idx) in enumerate(folds, start=1):
        model = clone(pipeline).fit(X.iloc[train_idx], y.iloc[train_idx])
        fold_probs.append({
            "fold": k,
            "y_train": y.iloc[train_idx].to_numpy(),
            "p_train": model.predict_proba(X.iloc[train_idx])[:, 1],
            "y_val": y.iloc[val_idx].to_numpy(),
            "p_val": model.predict_proba(X.iloc[val_idx])[:, 1],
            "pred_val_default": model.predict(X.iloc[val_idx]),
            "val_index": X.index[val_idx],
        })
    return fold_probs

    
#########################################################################################
# 5. The decision threshold
#########################################################################################
def threshold_curve(fold_probs, thresholds=THRESHOLDS):
    """For every candidate threshold, the mean validation F1 over the 5 folds."""
    rows = []
    for t in thresholds:
        f1_per_fold = []
        for f in fold_probs:
            pred = (f["p_val"] >= t).astype(int)
            f1_per_fold.append(f1_score(f["y_val"], pred, zero_division=0))
        rows.append({"Threshold": t, "Mean F1": np.mean(f1_per_fold)})
    return pd.DataFrame(rows)

def best_threshold(fold_probs, thresholds=THRESHOLDS):
    """
    Decision rule for the threshold: the one with the highest mean validation F1 over the
    5 folds. When several thresholds tie, the one closest to 0.5 (the default) is kept.

    Only the out-of-fold probabilities of the development subset are used. The final
    validation never chooses the threshold.

    Returns the threshold and the whole curve.
    """
    curve = threshold_curve(fold_probs, thresholds)
    best = curve[np.isclose(curve["Mean F1"], curve["Mean F1"].max())]
    chosen = best.loc[(best["Threshold"] - 0.5).abs().idxmin(), "Threshold"]
    return float(chosen), curve

    
#########################################################################################
# 6. Metrics of each fold
#########################################################################################
def fold_metrics(fold_probs, threshold):
    """
    Metrics per fold:
    - F1 (threshold 0.5): F1 with scikit-learn's default rule (predict);
    - At the chosen threshold:
        Train F1
        F1 (chosen threshold)
        Precision
        Recall
        Balanced accuracy
        Predicted positive rate;
    - ROC-AUC;
    - Floor F1: F1 of predicting 1 for every purchase (no model).
    """ 
    rows = []
    for f in fold_probs:
        pred = (f["p_val"] >= threshold).astype(int)
        rows.append({
            "Fold": f["fold"],
            "Train F1": f1_score(f["y_train"], (f["p_train"] >= threshold).astype(int)),
            "F1 (threshold 0.5)": f1_score(f["y_val"], f["pred_val_default"]),
            "F1 (chosen threshold)": f1_score(f["y_val"], pred),
            "Precision": precision_score(f["y_val"], pred, zero_division=0),
            "Recall": recall_score(f["y_val"], pred),
            "Balanced accuracy": balanced_accuracy_score(f["y_val"], pred),
            "ROC-AUC": roc_auc_score(f["y_val"], f["p_val"]),
            "Predicted positive rate": pred.mean(),
            "Floor F1": f1_score(f["y_val"], np.ones_like(f["y_val"])),
        })
    return pd.DataFrame(rows).set_index("Fold")


def summary(metrics):
    """Mean and standard deviation of each metric over the folds."""
    return pd.DataFrame({"Mean": metrics.mean(), "Std": metrics.std(ddof=1)})


def check_against_search(search, metrics):
    """
    Consistency check: oof_probabilities trained the same model, on the same folds, as
    run_search?

    run_search already gave the best model and its F1 per fold, but it does not keep the
    probabilities, so oof_probabilities trains the best model again. Both must give the same 5
    F1 values.
    """
    expected = [search.cv_results_[f"split{k}_test_f1"][search.best_index_]
                for k in range(len(metrics))]
    assert np.allclose(expected, metrics["F1 (threshold 0.5)"].to_numpy()), \
        "The recomputed F1 differs from the search: different folds or model"
    print("Same F1 per fold as the search")

    
#########################################################################################
# 7. Saving and loading the results of each model
#########################################################################################
def save_results(name, pipeline, threshold, metrics, fold_probs, out=OUT):
    """
    Saves what notebook 5 needs from each model notebook:
    - models/<name>.joblib: the chosen model, unfitted (notebook 5 refits it);
    - models/<name>.json: the model, the threshold and the metrics of each fold;
    - oof/<name>.csv: the out-of-fold probabilities (ID, fold, target, probability).
    """
    (out / "models").mkdir(parents=True, exist_ok=True)
    (out / "oof").mkdir(parents=True, exist_ok=True)

    model = clone(pipeline.named_steps["model"])
    joblib.dump(model, out / "models" / f"{name}.joblib")

    with open(out / "models" / f"{name}.json", "w") as f:
        json.dump({"name": name,
                   "model": repr(model),
                   "threshold": threshold,
                   "folds": json.loads(metrics.reset_index().to_json(orient="records"))}, f, indent=2)

    oof = pd.concat([pd.DataFrame({"ID": fp["val_index"], "fold": fp["fold"],
                                   "y": fp["y_val"], "proba": fp["p_val"]}) for fp in fold_probs])
    oof.to_csv(out / "oof" / f"{name}.csv", index=False)
    print(f"Saved: models/{name}.joblib, models/{name}.json, oof/{name}.csv")

def load_results(out=OUT):
    """
    Loads the results saved by every model notebook (used in notebook 5).
    """
    results = {}
    for path in sorted((out / "models").glob("*.json")):
        with open(path) as f:
            saved = json.load(f)
        name = saved["name"]
        results[name] = {
            "model": joblib.load(out / "models" / f"{name}.joblib"),
            "threshold": saved["threshold"],
            "metrics": pd.DataFrame(saved["folds"]).set_index("Fold"),
            "oof": pd.read_csv(out / "oof" / f"{name}.csv"),
        }
    return results
