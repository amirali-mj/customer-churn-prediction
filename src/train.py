"""Run the grouped benchmark, tune two candidates and evaluate a locked decision rule."""

import json

import joblib
import numpy as np
import optuna
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from xgboost import XGBClassifier

from .data import MODEL, REPORTS, SEED, engineer, load, split
from .evaluate import choose_threshold, evaluate

MODELS = {
    "Prior": DummyClassifier(strategy="prior"),
    "Logistic regression": LogisticRegression(max_iter=1500, random_state=SEED),
    "Random forest": RandomForestClassifier(
        n_estimators=200, random_state=SEED, n_jobs=1
    ),
    "XGBoost": XGBClassifier(
        n_estimators=160, max_depth=4, learning_rate=0.08, random_state=SEED, n_jobs=1
    ),
    "LightGBM": LGBMClassifier(
        n_estimators=160,
        learning_rate=0.08,
        verbosity=-1,
        random_state=SEED,
        n_jobs=1,
        deterministic=True,
        force_col_wise=True,
    ),
    "CatBoost": CatBoostClassifier(
        iterations=160,
        learning_rate=0.08,
        depth=5,
        verbose=False,
        random_seed=SEED,
        thread_count=1,
        allow_writing_files=False,
    ),
}


def build(name, params):
    model = clone(MODELS[name]).set_params(**params)
    scale = StandardScaler() if name == "Logistic regression" else "passthrough"
    return Pipeline(
        [
            ("features", FunctionTransformer(engineer, validate=False)),
            ("scale", scale),
            ("classifier", model),
        ]
    )


def suggest(name, trial):
    if name == "Logistic regression":
        return {
            "C": trial.suggest_float("C", 0.01, 100, log=True),
            "class_weight": trial.suggest_categorical(
                "class_weight", [None, "balanced"]
            ),
        }
    if name == "Random forest":
        return {
            "max_depth": trial.suggest_int("max_depth", 5, 20),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 8),
        }
    param = "depth" if name == "CatBoost" else "max_depth"
    return {
        param: trial.suggest_int(param, 3, 8),
        "learning_rate": trial.suggest_float("learning_rate", 0.025, 0.19, log=True),
    }


def cross_validate(pipe, X, y, folds):
    """Each score is produced by a model that never saw the row's group."""
    oof = np.full(len(y), np.nan)
    ap = []
    for a, b in folds:
        model = clone(pipe).fit(X.iloc[a], y.iloc[a])
        oof[b] = model.predict_proba(X.iloc[b])[:, 1]
        ap.append(average_precision_score(y.iloc[b], oof[b]))
    if not np.isfinite(oof).all():
        raise RuntimeError("Incomplete out-of-fold predictions.")
    return float(np.mean(ap)), float(np.std(ap)), oof


def train():
    X, test, y, target, groups = split(load())
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED + 1)
    folds = list(cv.split(X, y, groups))
    trials = []
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def record(name, params, stage):
        mean, sd, _ = cross_validate(build(name, params), X, y, folds)
        trials.append(
            {"model": name, "stage": stage, "ap": mean, "sd": sd, "params": params}
        )
        return mean

    for name in MODELS:
        print(name, record(name, {}, "base"), flush=True)
    shortlist = sorted(
        (r for r in trials if r["model"] != "Prior"), key=lambda r: -r["ap"]
    )[:2]
    for row in shortlist:
        name = row["model"]
        study = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=SEED, n_startup_trials=4),
        )
        study.optimize(
            lambda t, name=name: record(name, suggest(name, t), "search"), n_trials=10
        )
        print("Best search", name, study.best_value, flush=True)

    best = max((r for r in trials if r["model"] != "Prior"), key=lambda r: r["ap"])
    pipe = build(best["model"], best["params"])
    _, _, scores = cross_validate(pipe, X, y, folds)
    threshold = choose_threshold(y, scores)
    # Keep the pipeline fixed and measure sensitivity to two operational fields.
    columns = ["status", "customer_value"]
    reduced_ap, _, _ = cross_validate(pipe, X.drop(columns=columns), y, folds)
    pipe.fit(X, y)
    prob = pipe.predict_proba(test)[:, 1]
    result = {
        "winner": best,
        "train_rows": len(X),
        "test_rows": len(test),
        "train_positives": int(y.sum()),
        "test_positives": int(target.sum()),
        "threshold": threshold,
        "without_status_and_value_ap": reduced_ap,
        "test": evaluate(target, prob, threshold),
    }
    MODEL.parent.mkdir(exist_ok=True)
    REPORTS.mkdir(exist_ok=True)
    joblib.dump(
        {"pipeline": pipe, "threshold": threshold, "name": best["model"]},
        MODEL,
        compress=3,
    )
    (REPORTS / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    pd.DataFrame(trials).to_csv(
        REPORTS / "validation.csv", index=False, float_format="%.7f"
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    train()
