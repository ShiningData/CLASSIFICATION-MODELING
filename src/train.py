"""Model training: build pipelines, run hyperparameter search, fit models."""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from preprocessing import build_preprocessor

RANDOM_STATE = 42


def train_baseline(X_train, y_train, num_features, cat_features):
    """Logistic Regression baseline (no class weighting)."""
    pipe = Pipeline([
        ("preprocessor", build_preprocessor(num_features, cat_features)),
        ("classifier", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
    ])
    pipe.fit(X_train, y_train)
    return pipe


def train_weighted_logreg(X_train, y_train, num_features, cat_features):
    """Logistic Regression with class_weight='balanced'."""
    pipe = Pipeline([
        ("preprocessor", build_preprocessor(num_features, cat_features)),
        ("classifier", LogisticRegression(
            class_weight="balanced", max_iter=1000, random_state=RANDOM_STATE,
        )),
    ])
    pipe.fit(X_train, y_train)
    return pipe


def train_model_zoo(X_train, y_train, num_features, cat_features):
    """Train RF, GradientBoosting, and XGBoost; return dict of fitted pipelines."""
    neg_pos = (y_train == 0).sum() / (y_train == 1).sum()

    specs = {
        "RandomForest": RandomForestClassifier(
            n_estimators=200, class_weight="balanced",
            random_state=RANDOM_STATE, n_jobs=-1,
        ),
        "GradientBoosting": GradientBoostingClassifier(
            n_estimators=200, learning_rate=0.1, random_state=RANDOM_STATE,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=200, learning_rate=0.1,
            scale_pos_weight=neg_pos,
            use_label_encoder=False, eval_metric="logloss",
            random_state=RANDOM_STATE, n_jobs=-1,
        ),
    }

    pipelines = {}
    for name, clf in specs.items():
        pipe = Pipeline([
            ("preprocessor", build_preprocessor(num_features, cat_features)),
            ("classifier", clf),
        ])
        pipe.fit(X_train, y_train)
        pipelines[name] = pipe
    return pipelines


def tune_xgboost(X_train, y_train, num_features, cat_features, n_iter=20):
    """RandomizedSearchCV over XGBoost hyperparameters. Returns best pipeline."""
    neg_pos = (y_train == 0).sum() / (y_train == 1).sum()

    pipe = Pipeline([
        ("preprocessor", build_preprocessor(num_features, cat_features)),
        ("classifier", XGBClassifier(
            use_label_encoder=False, eval_metric="logloss",
            scale_pos_weight=neg_pos,
            random_state=RANDOM_STATE, n_jobs=-1,
        )),
    ])

    param_dist = {
        "classifier__n_estimators": [100, 200, 300, 500],
        "classifier__max_depth": [3, 5, 7, 9],
        "classifier__learning_rate": [0.01, 0.05, 0.1, 0.2],
        "classifier__subsample": [0.7, 0.8, 0.9, 1.0],
        "classifier__colsample_bytree": [0.7, 0.8, 0.9, 1.0],
        "classifier__min_child_weight": [1, 3, 5],
    }

    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
    search = RandomizedSearchCV(
        pipe, param_dist, n_iter=n_iter, scoring="f1",
        cv=cv, random_state=RANDOM_STATE, n_jobs=-1, verbose=1,
    )
    search.fit(X_train, y_train)

    print(f"Best CV F1: {search.best_score_:.4f}")
    print(f"Best params: {search.best_params_}")
    return search.best_estimator_, search
