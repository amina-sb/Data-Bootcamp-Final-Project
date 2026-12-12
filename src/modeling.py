"""Model pipelines and evaluation helpers.

Every model predicts log(price). Metrics are reported both on the log scale and
back in tenge, because "off by 4 million tenge" is easier to understand than an RMSE in logs.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_validate
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
TARGET = "log_price"

# Features about the apartment, its building and the listing (nothing computed from price -> no leakage)
NUMERIC = ["area_m2", "log_area", "rooms", "area_per_room", "floor", "floors_total", "floor_ratio",
           "year_built", "ceiling_m"]
BINARY = ["in_complex", "is_first_floor", "is_top_floor", "mortgaged", "urgent_sale"]
CATEGORICAL = ["district", "era", "building_type", "condition", "bathroom", "furniture", "seller_type"]
ALL_FEATURES = NUMERIC + BINARY + CATEGORICAL


def linear_preprocessor(numeric, binary, categorical):
    """Impute, scale numbers and one-hot encode categories for linear models."""
    num_steps = [("impute", SimpleImputer(strategy="median", add_indicator=True)),
                 ("scale", StandardScaler())]
    return ColumnTransformer([
        ("num", Pipeline(num_steps), numeric),
        ("bin", SimpleImputer(strategy="most_frequent"), binary),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="constant", fill_value="unknown")),
                          ("onehot", OneHotEncoder(drop="first", handle_unknown="ignore",
                                                   sparse_output=False))]), categorical),
    ], verbose_feature_names_out=False)


def tree_preprocessor(numeric, binary, categorical):
    """Trees do not need scaling; categories are one-hot encoded, NaNs left as is."""
    return ColumnTransformer([
        ("num", "passthrough", numeric + binary),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="constant", fill_value="unknown")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]),
         categorical),
    ], verbose_feature_names_out=False)


def make_models(numeric=NUMERIC, binary=BINARY, categorical=CATEGORICAL):
    """The models compared in the project, simplest first."""
    lin = lambda: linear_preprocessor(numeric, binary, categorical)
    tree = lambda: tree_preprocessor(numeric, binary, categorical)
    return {
        "Baseline (predict the mean)": make_pipeline(lin(), DummyRegressor()),
        "Linear regression": make_pipeline(lin(), LinearRegression()),
        "Ridge (alpha by CV)": make_pipeline(lin(), RidgeCV(alphas=np.logspace(-3, 3, 13))),
        "Random forest": make_pipeline(tree(), RandomForestRegressor(
            n_estimators=300, min_samples_leaf=2, max_features=0.5, n_jobs=-1, random_state=SEED)),
        "Gradient boosting": make_pipeline(tree(), HistGradientBoostingRegressor(
            learning_rate=0.05, max_iter=400, max_leaf_nodes=15, min_samples_leaf=15,
            l2_regularization=1.0, random_state=SEED)),
    }


def regression_report(y_true_log, y_pred_log) -> dict:
    """Metrics on the log scale and in tenge."""
    y_true, y_pred = np.exp(y_true_log), np.exp(y_pred_log)
    ape = np.abs(y_pred - y_true) / y_true
    return {
        "R2 (log price)": float(r2_score(y_true_log, y_pred_log)),
        "RMSE (log price)": float(np.sqrt(mean_squared_error(y_true_log, y_pred_log))),
        "MAE (mln ₸)": float(mean_absolute_error(y_true, y_pred) / 1e6),
        "Median abs. % error": float(100 * np.median(ape)),
        "Share within ±10%": float(100 * np.mean(ape <= 0.10)),
    }


def cv_scores(models: dict, X, y, cv=None, groups=None) -> pd.DataFrame:
    """5-fold cross-validation on the training set: mean and SD of R² and RMSE (log)."""
    cv = cv or KFold(n_splits=5, shuffle=True, random_state=SEED)
    rows = []
    for name, model in models.items():
        res = cross_validate(model, X, y, cv=cv, groups=groups,
                             scoring=("r2", "neg_root_mean_squared_error"), n_jobs=1)
        rows.append({"model": name,
                     "CV R2 mean": res["test_r2"].mean(),
                     "CV R2 sd": res["test_r2"].std(),
                     "CV RMSE mean": -res["test_neg_root_mean_squared_error"].mean(),
                     "CV RMSE sd": res["test_neg_root_mean_squared_error"].std()})
    return pd.DataFrame(rows).set_index("model")


def linear_coefficients(fitted_pipeline) -> pd.DataFrame:
    """Coefficients of a fitted linear pipeline as % price effects.

    For a one-hot category the effect is versus the dropped reference category.
    For a yes/no feature it is "yes" versus "no".
    For a scaled number it is the effect of a one-standard-deviation increase.
    """
    pre, reg = fitted_pipeline[0], fitted_pipeline[-1]
    names = pre.get_feature_names_out()
    coefs = pd.Series(reg.coef_, index=names)
    out = pd.DataFrame({"coef_log": coefs, "pct_effect": 100 * (np.exp(coefs) - 1)})
    return out.sort_values("coef_log")


FEATURE_GROUPS = {
    "Size (area, rooms)": ["area_m2", "log_area", "rooms", "area_per_room"],
    "Location (district)": ["district"],
    "Building (year, type, height, complex, ceiling)": ["year_built", "era", "building_type",
                                                        "floors_total", "in_complex", "ceiling_m"],
    "Condition & interior (renovation, bathroom, furniture)": ["condition", "bathroom", "furniture"],
    "Floor position": ["floor", "floor_ratio", "is_first_floor", "is_top_floor"],
    "Listing (seller, urgent tag, mortgage)": ["seller_type", "urgent_sale", "mortgaged"],
}


def grouped_permutation_importance(model, X, y, groups=FEATURE_GROUPS, n_repeats=5, seed=SEED):
    """Shuffle a whole group of related columns together and measure how much RMSE (log) grows.

    Shuffling one column at a time understates related features (area and log_area carry the
    same information), so I shuffle each group as a block.
    """
    rng = np.random.default_rng(seed)
    base = np.sqrt(mean_squared_error(y, model.predict(X)))
    rows = []
    for name, cols in groups.items():
        cols = [c for c in cols if c in X.columns]
        increases = []
        for _ in range(n_repeats):
            Xp = X.copy()
            idx = rng.permutation(len(X))
            Xp[cols] = X[cols].iloc[idx].to_numpy()
            increases.append(np.sqrt(mean_squared_error(y, model.predict(Xp))) - base)
        rows.append({"feature group": name, "RMSE increase": np.mean(increases),
                     "sd": np.std(increases)})
    return pd.DataFrame(rows).sort_values("RMSE increase", ascending=False).reset_index(drop=True)


def building_groups(df: pd.DataFrame) -> pd.Series:
    """An ID for the building: the residential complex name if given, else the address."""
    return df["complex_name"].where(df["complex_name"].notna(), df["address"]).str.lower().str.strip()
