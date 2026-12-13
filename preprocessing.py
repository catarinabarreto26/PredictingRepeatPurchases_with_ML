"""
preprocessing.py - Helper File

This helper file contains the code shared by the notebooks:
- 2 that cleans the data and benchmarks the preprocessing options;
- 3 that selects the features
- 4.x where the models are implemented
- 5 compares them and deploys the final one. 
All of them must work with exactly the same setup, so the shared code lives in one file.

The sections follow the order of notebook 2:
1. Constants and column groups
2. Cleaning (notebook 2, Section 3), also applied to the test data in the deployment
3. Splitting the data and creating the TimeSeriesSplit folds (notebook 2, Section 5)
4. Custom transformers (notebook 2, Section 6)
5. Pipeline builder (notebook 2, Sections 6 and 7)
6. Evaluation and benchmarking (notebook 2, Section 7)
7. Loading the cleaned data saved by notebook 2 (Section 9), used from notebook 3 on

This also prevents data leakage because anything that learns from the data is placed inside one pipeline. When a model is evaluated, a new copy of this pipeline is fitted on the training part of each fold only and then applied to the validation part, so the validation data never influences what the pipeline learns.
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, OneToOneFeatureMixin, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer, KNNImputer, MissingIndicator, SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import KFold, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from scipy import stats
from category_encoders import CountEncoder
from sklearn.preprocessing import (FunctionTransformer, MinMaxScaler, OneHotEncoder, PowerTransformer, RobustScaler, StandardScaler, TargetEncoder)


#########################################################################################
# 1. Constants and column groups by attribute
#########################################################################################
RANDOM_STATE = 42
TARGET = "repeat_purchase_90d"
DATE = "purchase_date"
GAP_DAYS = 90 # the target looks 90 days ahead, so training and validation must be at least 90 days apart

# Attribute groups
CURRENT_MONETARY = ["Total Bruto", "Total Liquido", "Total a Pagar", "Total Imp_", "Total Portes", "Total Desc_ Global", "Total Desc_ Linha", "Custo"]
CURRENT_DETAIL = ["N_ Detalhes"]
HISTORICAL_TIMING = ["days_since_previous_purchase", "customer_tenure_days", "prior_purchase_count", "prior_mean_gap_days", "prior_std_gap_days"]
HISTORICAL_VALUE = ["prior_total_spend", "prior_mean_purchase_value", "prior_std_purchase_value", "prior_min_purchase_value", "prior_max_purchase_value"]
ROLLING = ([f"purchase_count_{w}d" for w in (30, 90, 180, 365)] + [f"spend_{w}d" for w in (30, 90, 180, 365)])

# Skewed, non-negative variables. They can be transformed, clipped and scaled
SKEWED = CURRENT_MONETARY + CURRENT_DETAIL + HISTORICAL_TIMING + HISTORICAL_VALUE + ROLLING

# Variables with mostly zeros (concluded in the EDA). They can't be clipped because it would shrink or erase their rare non-zero values
NO_WINSOR = ["Total Portes", "Total Desc_ Global"]

# Features created by FeatureEngineer
ENGINEERED = ["recency_ratio", "purchases_per_year", "discount_rate"]

# random_noise is kept as the reference for feature selection
NOISE = ["random_noise"]

# Binary flags created in the cleaning (never missing, no transformation needed)
FLAGS = ["is_new_customer", "has_one_prior_purchase"]

# Categorical variables
CATEGORICAL = ["payment_type", "salesperson", "commercial_zone", "transport_method", "warehouse", "document_series", "invoice_count_current_purchase", "country_group", "island", "customer_since_year"]

# Columns of the cleaned files that are not features
NOT_FEATURES = [TARGET, DATE, "set"]

#########################################################################################
# 2. Cleaning (notebook 2, Section 3), also applied to the test data in the deployment
#########################################################################################
EXTREME_VALUE = 1_000_000_000
TOL = 1e-6 # ignores floating-point rounding differences
CLIENTES_COLS = ["customer_id", "customer_since_year", "country_or_region", "island"]

# Domain rules (Step 3): True where the value is impossible
EXTREME_VALUE_RULES = {
    "prior_mean_purchase_value": lambda values: values == EXTREME_VALUE,
    "spend_365d": lambda values: values == EXTREME_VALUE,
}
NEGATIVE_RULES = {
    "days_since_previous_purchase": lambda values: values < 0,
    "prior_mean_gap_days": lambda values: values < 0,
    "prior_mean_purchase_value": lambda values: values < 0,
}
SPEND_RULES = {"spend_365d": lambda values: values < 0}

# Structural missing values (Step 6): number of prior purchases -> variables that cannot exist
STRUCTURAL_RULES = {
    0: ["prior_mean_purchase_value", "prior_std_purchase_value", "prior_min_purchase_value", "prior_max_purchase_value", "prior_mean_gap_days", "prior_std_gap_days", "days_since_previous_purchase"],
    1: ["prior_std_purchase_value", "prior_mean_gap_days", "prior_std_gap_days"],
    2: ["prior_std_gap_days"],
}

# Columns no longer needed (Step 9)
COLUMNS_TO_DROP = [
    "country_or_region", # replaced by country_group (Step 8)
    "customer_id", # identifier, only needed for the merge (Step 2)
]

def drop_empty_rows(frame):
    """Step 1 - Removes the rows where every feature is missing."""
    features = frame.drop(columns=["customer_id", TARGET], errors="ignore")
    return frame.loc[~features.isna().all(axis=1)].copy()

def merge_clientes(frame, clientes):
    """Step 2 - Adds the selected customer attributes to each purchase."""
    merged = frame.join(clientes[CLIENTES_COLS].set_index("customer_id"), on="customer_id", how="left", validate="m:1")
    assert len(merged) == len(frame), "The merge changed the number of rows"
    return merged

def domain_flags(frame, rules):
    """Step 3 - One boolean column per rule, True where the value is impossible."""
    return pd.concat({column: rule(frame[column]) for column, rule in rules.items()}, axis=1)

def fix_invalid(frame, rules):
    """Step 3 - Every impossible value becomes NaN."""
    out = frame.copy()
    columns = list(rules)
    out[columns] = out[columns].mask(domain_flags(frame, rules))
    return out

def inconsistent_flags(frame):
    """Step 4 - True where a value breaks a consistency rule."""
    mean = frame["prior_mean_purchase_value"]
    return pd.DataFrame({
        "prior_mean_purchase_value": (mean < frame["prior_min_purchase_value"] - TOL) | (mean > frame["prior_max_purchase_value"] + TOL),
        "spend_365d": frame["spend_365d"] > frame["prior_total_spend"] + TOL,
    })

def fix_inconsistent(frame):
    """Step 4 - Every inconsistent value becomes NaN."""
    out = frame.copy()
    flags = inconsistent_flags(frame)
    out[flags.columns] = out[flags.columns].mask(flags)
    return out

def recalculate_mean(frame):
    """Step 5 - Recalculates prior_mean_purchase_value as prior_total_spend / prior_purchase_count."""
    out = frame.copy()
    fix = out["prior_purchase_count"] > 0
    out.loc[fix, "prior_mean_purchase_value"] = out.loc[fix, "prior_total_spend"] / out.loc[fix, "prior_purchase_count"]
    return out

def fill_structural(frame):
    """Step 6 - Adds the two flags and writes 0 in the structural missing cells."""
    out = frame.copy()
    out["is_new_customer"] = (out["prior_purchase_count"] == 0).astype(int)
    out["has_one_prior_purchase"] = (out["prior_purchase_count"] == 1).astype(int)
    for n_purchases, columns in STRUCTURAL_RULES.items():
        rows = out["prior_purchase_count"] == n_purchases
        for column in columns:
            out.loc[rows & out[column].isna(), column] = 0
    return out

def group_island(frame):
    """Step 7 - Two categories: 'Island' and 'No island'."""
    out = frame.copy()
    out["island"] = np.where(out["island"].isna(), "No island", "Island")
    return out

def eda_groupings(frame):
    """Step 8 - Groupings decided in the EDA."""
    out = frame.copy()
    out["invoice_count_current_purchase"] = np.where(out["invoice_count_current_purchase"] >= 2, "2+", "1")
    country = out["country_or_region"].str.split(":").str[0]
    out["country_group"] = np.where(country == "Country CT10", "CT10", "Other")
    out["customer_since_year"] = out["customer_since_year"].astype(int).astype(str)
    return out

def drop_columns(frame):
    """Step 9 - Drops the columns that are no longer needed."""
    return frame.drop(columns=[c for c in COLUMNS_TO_DROP if c in frame.columns])

def clean(frame, clientes):
    """Applies every cleaning step of notebook 2, in the same order. Used in the deployment."""
    out = drop_empty_rows(frame)
    out = merge_clientes(out, clientes)
    for rules in (EXTREME_VALUE_RULES, NEGATIVE_RULES, SPEND_RULES):
        out = fix_invalid(out, rules)
    out = fix_inconsistent(out)
    out = recalculate_mean(out)
    out = fill_structural(out)
    out = group_island(out)
    out = eda_groupings(out)
    out = drop_columns(out)
    out[DATE] = pd.to_datetime(out[DATE])
    return out

#########################################################################################
# 3. Splitting the data and creating the TimeSeriesSplit folds (notebook 2, Section 5)
#########################################################################################
def split_holdout(dates, holdout_frac=0.15, gap_days=GAP_DAYS):
    """
    Splits the rows, already sorted by date, into 3 subsets:
    - development;
    - gap;
    - final validation.

    Returns three arrays of positions.
    """
    dates = pd.to_datetime(pd.Series(dates)).reset_index(drop=True)
    final_start = dates.quantile(1 - holdout_frac)
    gap_start = final_start - pd.Timedelta(days=gap_days)

    dev = np.where(dates < gap_start)[0]
    gap = np.where((dates >= gap_start) & (dates < final_start))[0]
    final = np.where(dates >= final_start)[0]
    return dev, gap, final

def time_series_cv(dates, n_splits=5, gap_days=GAP_DAYS):
    """
    Creates 5 time-ordered folds, with at least 90 days between the training and the
    validation part of each fold.
    
    How it works: TimeSeriesSplit trains on the first rows and validates on the next block.
    
    But, its `gap` is a number of rows, not days, so it's set to the largest number of 
    purchases found in any `gap_days`. Whatever the cut-off, skipping that many rows always 
    covers at least `gap_days` days.

    Returns the TimeSeriesSplit object and the gap in rows.
    """
    dates = pd.to_datetime(pd.Series(dates)).reset_index(drop=True).to_numpy()
    # For each purchase: position of the first purchase that is gap_days (or more) later
    window_end = np.searchsorted(dates, dates + np.timedelta64(gap_days, "D"), side="left")
    # Purchases inside each gap_days window and keep the largest
    gap_rows = int((window_end - np.arange(len(dates))).max())
    return TimeSeriesSplit(n_splits=n_splits, gap=gap_rows), gap_rows

#########################################################################################
# 4. Custom transformers (notebook 2, Section 6)
#########################################################################################
def as_text(X):
    """Categorical values as text, keeping NaN as NaN."""
    X = pd.DataFrame(X)
    return X.astype("string").astype(object).where(X.notna(), np.nan)

def safe_log1p(X):
    """
    log1p for non-negative variables. 
    
    To prevent errors: log1p is undefined below -1, so negatives go to 0 first.
    """
    return np.log1p(np.clip(np.asarray(X, dtype=float), 0, None))


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Creating the new features."""

    def __init__(self, active=True):
        self.active = active

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        if not self.active:
            return X

        gap = X["prior_mean_gap_days"]

        # New feature 1 - recency_ratio
        # Function: measures how late (or early) the customer is compared with his own usual.
        # Only strictly positive gaps are valid denominators
        X["recency_ratio"] = np.where(gap.isna(), np.nan, np.where(gap > 0, X["days_since_previous_purchase"] / gap.where(gap > 0), 0.0)) # > 1: customer is taking longer than usual to come back; < 1 means he is buying faster than usual

        # New feature 2 - purchases_per_year
        # Function: measures how often the customer buys per year (purchases / years as customer).
        # 0 for new customers.
        X["purchases_per_year"] = X["prior_purchase_count"] / (X["customer_tenure_days"].clip(lower=1) / 365)

        # New feature 3 - discount_rate
        # Function: measures the share of the gross invoice value that was given away as discount.
        X["discount_rate"] = (X["Total Desc_ Linha"] + X["Total Desc_ Global"]) / X["Total Bruto"] # separates purchases pushed by promotions from full-price purchases

        # A division by 0 -> inf -> NaN -> imputed afterwards like any other missing value
        X[ENGINEERED] = X[ENGINEERED].replace([np.inf, -np.inf], np.nan)
        return X


class Winsorizer(OneToOneFeatureMixin, BaseEstimator, TransformerMixin):
    """Clips each column to the [lower, upper] quantiles learned in fit()."""

    def __init__(self, lower=0.01, upper=0.99):
        self.lower = lower
        self.upper = upper

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.n_features_in_ = X.shape[1]
        if self.lower is not None:
            self.lo_ = np.nanquantile(X, self.lower, axis=0)
            self.hi_ = np.nanquantile(X, self.upper, axis=0)
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        if self.lower is None:
            return X
        return np.clip(X, self.lo_, self.hi_)


class ScaledKNNImputer(OneToOneFeatureMixin, BaseEstimator, TransformerMixin):
    """KNN imputation on standardised columns, then back to the original units."""

    def __init__(self, n_neighbors=5):
        self.n_neighbors = n_neighbors

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.n_features_in_ = X.shape[1]
        self.scaler_ = StandardScaler().fit(X) # StandardScaler ignores NaN when fitting
        self.knn_ = KNNImputer(n_neighbors=self.n_neighbors).fit(self.scaler_.transform(X))
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        filled = self.knn_.transform(self.scaler_.transform(X))
        return self.scaler_.inverse_transform(filled)


class ProportionalImputer(OneToOneFeatureMixin, BaseEstimator, TransformerMixin):
    """
    Fills each missing category with a level drawn at random, in the proportions
    of that column in the training part. 
    
    Unlike the mode, it does not inflate the most frequent level.
    """

    def __init__(self, random_state=RANDOM_STATE):
        self.random_state = random_state

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.n_features_in_ = X.shape[1]
        self.shares_ = [X[c].value_counts(normalize=True) for c in X.columns]
        return self

    def transform(self, X):
        X = pd.DataFrame(X).copy()
        rng = np.random.default_rng(self.random_state)
        for position, shares in enumerate(self.shares_):
            column = X.columns[position]
            missing = X[column].isna()
            if missing.any():
                X.loc[missing, column] = rng.choice(shares.index.to_numpy(), size=missing.sum(),
                                                    p=shares.to_numpy())
        return X

#########################################################################################
# 5. Pipeline builder (notebook 2, Sections 6 and 7)
#########################################################################################
# Starting configuration of Section 7: the reference every option is compared against.
# Each key is one decision of Section 7, in the order of the pipeline.
BASE_CONFIG = {                    # Values each key accepts:
    "num_imputer": "median",       # 7.1.1 numerical imputer: median | mean | knn | iterative
    "cat_imputer": "mode",         # 7.1.2 categorical imputer: mode | missing | proportional
    "missing_flags": False,        # 7.1.3 add a binary column for each variable with missing values
    "transform": None,             # 7.2.1 transformation: None | log | yeo-johnson
    "winsor": None,                # 7.2.2 clipping percentiles: None | (0.01, 0.99) | (0.05, 0.95)
    "scaler": "standard",          # 7.3.1 scaler: standard | robust | minmax | None
    "cat_encoder": "onehot",       # 7.3.2 encoder of the categorical variables: onehot | count
    "ohe_drop": None,              # 7.3.2 one-hot only: None (all levels) | "first" (dummy)
    "min_frequency": 30,           # 7.3.3 one-hot only: levels with fewer training rows are grouped as 'infrequent'
    "transport_encoder": "same",   # 7.3.4 encoding of transport_method: same (as the other variables) | target
    "drop_document_series": False, # 7.4.1 drop document_series
    "feature_engineering": False,  # 7.4.2 add the three engineered features
}

def _num_imputer(name):
    """Imputer of the numerical missing values."""
    if name == "knn":
        return ScaledKNNImputer(n_neighbors=5)
    if name == "iterative":  # predicts each missing value from the other columns
        return IterativeImputer(max_iter=10, random_state=RANDOM_STATE)
    return SimpleImputer(strategy=name)  # median | mean

def _cat_imputer(name):
    """Imputer of the categorical missing values."""
    if name == "missing":  # a missing value becomes its own level
        return SimpleImputer(strategy="constant", fill_value="Missing")
    if name == "proportional":
        return ProportionalImputer(random_state=RANDOM_STATE)
    return SimpleImputer(strategy="most_frequent")  # mode

def _transformer(name):
    """Transformation of the skewed variables."""
    if name == "log":
        return FunctionTransformer(safe_log1p, feature_names_out="one-to-one")
    if name == "yeo-johnson":
        return PowerTransformer(method="yeo-johnson", standardize=False) # the scaler comes next
    return "passthrough"

def _scaler(name):
    """Scaler of the numerical variables."""
    if name is None:
        return "passthrough"
    return {"standard": StandardScaler(), "robust": RobustScaler(), "minmax": MinMaxScaler()}[name]

def _cat_encoder(config):
    """Encoder of the categorical variables."""
    if config["cat_encoder"] == "count":
        # Each level -> its share of the training rows; a level never seen in training -> 0 (as in Week 4)
        return CountEncoder(normalize=True, handle_unknown=0, handle_missing="value")
    return OneHotEncoder(drop=config["ohe_drop"], min_frequency=config["min_frequency"],
                         handle_unknown="infrequent_if_exist", sparse_output=False)

def _target_encoder():
    """TargetEncoder with a reproducible internal cross-fitting."""
    import sklearn
    major, minor = (int(v) for v in sklearn.__version__.split(".")[:2])
    if (major, minor) >= (1, 9):
        return TargetEncoder(target_type="binary", cv=KFold(5, shuffle=True, random_state=RANDOM_STATE))
    return TargetEncoder(target_type="binary", random_state=RANDOM_STATE)

def make_preprocessor(config):
    """ColumnTransformer for one configuration: one block per group of columns."""
    config = {**BASE_CONFIG, **config}

    # Which columns go to which block
    skewed = SKEWED + (ENGINEERED if config["feature_engineering"] else [])
    skewed_clip = [c for c in skewed if c not in NO_WINSOR]
    categorical = list(CATEGORICAL)
    if config["drop_document_series"]:
        categorical.remove("document_series")
    if config["transport_encoder"] == "target":
        categorical.remove("transport_method")  # gets its own block below

    # Numerical block: clip -> impute -> transform -> scale
    def numeric_pipe(clip):
        steps = []
        if clip and config["winsor"] is not None:
            steps.append(("clip", Winsorizer(*config["winsor"])))
        steps += [("impute", _num_imputer(config["num_imputer"])),
                  ("transform", _transformer(config["transform"])),
                  ("scale", _scaler(config["scaler"]))]
        return Pipeline(steps)

    # Categorical block: as text -> impute -> encode (-> scale, for encoders that output numbers)
    def categorical_pipe(encoder):
        steps = [("text", FunctionTransformer(as_text, feature_names_out="one-to-one")),
                 ("impute", _cat_imputer(config["cat_imputer"])),
                 ("encode", encoder)]
        if isinstance(encoder, (CountEncoder, TargetEncoder)):  # these encoders turn a category into a number, so it is scaled like the numerical variables (Week 4)
            steps.append(("scale", _scaler(config["scaler"])))
        return Pipeline(steps)

    blocks = [
        ("skewed", numeric_pipe(clip=True), skewed_clip),
        ("zero_inflated", numeric_pipe(clip=False), NO_WINSOR),
        ("noise", Pipeline([("impute", _num_imputer(config["num_imputer"])), ("scale", _scaler(config["scaler"]))]), NOISE),
        ("flags", "passthrough", FLAGS),
        ("cat", categorical_pipe(_cat_encoder(config)), categorical),
    ]

    if config["transport_encoder"] == "target":
        blocks.append(("transport", categorical_pipe(_target_encoder()), ["transport_method"]))

    if config["missing_flags"]:
        flagged = skewed + NOISE + categorical
        if config["transport_encoder"] == "target":
            flagged = flagged + ["transport_method"]
        blocks.append(("missing_flags", MissingIndicator(features="missing-only", error_on_new=False),
                       flagged))

    return ColumnTransformer(blocks, remainder="drop", verbose_feature_names_out=True)

def make_pipeline(config, model=None):
    """
    Full pipeline: feature engineering -> preprocessing -> model

    `model` defaults to the Logistic Regression used as measuring instrument in notebook 2
    """
    config = {**BASE_CONFIG, **config}
    if model is None:
        model = LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)
    return Pipeline([
        ("feature_eng", FeatureEngineer(active=config["feature_engineering"])),
        ("pre", make_preprocessor(config)),
        ("model", model),
    ])

#########################################################################################
# 6. Evaluation and benchmarking (notebook 2, Section 7)
#########################################################################################
def evaluate(pipeline, X, y, folds, threshold=0.5):
    """Pipeline per fold: a fresh copy is fitted on the training part only and scored on
    the validation part. Returns one row per fold (F1-Score and ROC-AUC)."""
    rows = []
    for k, (train_idx, val_idx) in enumerate(folds, start=1):
        model = clone(pipeline) # nothing learned in previous folds
        model.fit(X.iloc[train_idx], y.iloc[train_idx]) # learns from the training part only
        proba = model.predict_proba(X.iloc[val_idx])[:, 1] # applied to the validation part
        rows.append({"fold": k,
                     "F1": f1_score(y.iloc[val_idx], (proba >= threshold).astype(int)),
                     "ROC-AUC": roc_auc_score(y.iloc[val_idx], proba)})
    return pd.DataFrame(rows)


def benchmark_step(options, current, X, y, folds, step_name="", model=None, alpha=0.05):
    """
    Compares several values of one configuration key, keeping all the others fixed.

    Decision rule: all options are evaluated on the same folds, so they are compared fold by fold
    with a paired t-test against the current option. The option with the highest mean F1-Score
    replaces the current one only if its improvement is significant (p < alpha). Otherwise the
    current option, already tested, is kept.

    Returns the results table and the chosen label.
    """
    fold_scores, rows = {}, []
    for label, change in options.items():
        scores = evaluate(make_pipeline({**current, **change}, model=model), X, y, folds)
        fold_scores[label] = scores["F1"].to_numpy()
        rows.append({"Step": step_name, "Option": label,
                     "F1 mean": scores["F1"].mean(), "F1 std": scores["F1"].std(ddof=1),
                     "ROC-AUC mean": scores["ROC-AUC"].mean(),
                     "is_current": all(current.get(k) == v for k, v in change.items())})
    table = pd.DataFrame(rows)
    current_label = table.loc[table["is_current"], "Option"].iloc[0]

    # Paired t-test of each option against the current one (same folds -> one difference per fold)
    p_values = []
    for label in table["Option"]:
        diff = fold_scores[label] - fold_scores[current_label]
        if label == current_label or np.allclose(diff, 0):
            p_values.append(np.nan)
        else:
            p_values.append(stats.ttest_rel(fold_scores[label], fold_scores[current_label]).pvalue)
    table["p-value vs current"] = p_values

    best = table.loc[table["F1 mean"].idxmax()]
    if best["Option"] != current_label and best["p-value vs current"] < alpha:
        chosen = best["Option"] # significantly better -> replaces the current option
    else:
        chosen = current_label # not significantly better -> keep the current option

    table["Chosen"] = np.where(table["Option"] == chosen, "<--", "")
    table = table.drop(columns="is_current").sort_values("F1 mean", ascending=False)
    return table.reset_index(drop=True), chosen

#########################################################################################
# 7. Loading the cleaned data saved by notebook 2
#########################################################################################
def load_clean(path):
    """
    Reads a cleaned CSV saved by notebook 2 and restores the dtypes the CSV loses. A CSV  
    doesn't store the types.
    
    So, purchase_date comes back as text and customer_since_year comes back as a number.
    """
    frame = pd.read_csv(path, index_col="ID")
    frame[DATE] = pd.to_datetime(frame[DATE])
    for column in CATEGORICAL:
        if column in frame:
            frame[column] = as_text(frame[[column]])[column]
    return frame

def features_and_target(frame):
    """Splits a frame into X (features only) and y (target)."""
    X = frame.drop(columns=[c for c in NOT_FEATURES if c in frame.columns])
    y = frame[TARGET] if TARGET in frame.columns else None
    return X, y
