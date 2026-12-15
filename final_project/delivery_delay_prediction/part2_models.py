"""Model training and the locked comparison for Part 2 of the Olist project."""

from dataclasses import asdict, dataclass, replace
from importlib.metadata import version
import json
from pathlib import Path
import platform
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

import common as cm


DAILY_LIMIT = 0.10
DERIVED_FEATURES = ("required_km_per_day", "freight_per_item")
FAMILY_ORDER = ("LR", "RF", "HGB")
GRIDS = {"LR": (0.1, 1, 10), "RF": (8, 16, None), "HGB": (15, 31, 63)}
OUTPUT_DIR = Path(__file__).resolve().parent / "data" / "part2"


@dataclass(frozen=True)
class Candidate:
    family: str
    setting: float | int | None
    with_derived: bool = False
    class_weight: str | None = None


@dataclass
class ValidationResult:
    candidate: Candidate
    pipeline: Pipeline
    fit_seconds: float
    metrics: dict


def add_order_features(X):
    return X.assign(
        required_km_per_day=(
            X["mean_distance_km"] / X["promised_days_from_approval"].clip(lower=1)
        ),
        freight_per_item=X["total_freight"] / X["item_count"].clip(lower=1),
    )


def derived_feature_names(transformer, input_features):
    return np.r_[input_features, DERIVED_FEATURES]


def make_preprocessor(*, scale_numeric=False, dense=False, numeric=cm.NUMERIC):
    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))
    categories = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="__missing__")),
        ("one_hot", OneHotEncoder(handle_unknown="ignore", sparse_output=not dense)),
    ])
    return ColumnTransformer(
        [("num", Pipeline(numeric_steps), list(numeric)),
         ("cat", categories, cm.CATEGORICAL)],
        sparse_threshold=0 if dense else 1,
    )


def make_pipeline(candidate):
    if candidate.family == "LR":
        model = LogisticRegression(
            C=candidate.setting, class_weight=candidate.class_weight,
            max_iter=1000, random_state=cm.SEED,
        )
    elif candidate.family == "RF":
        model = RandomForestClassifier(
            max_depth=candidate.setting, n_estimators=100, min_samples_leaf=10,
            random_state=cm.SEED, n_jobs=1,
        )
    elif candidate.family == "HGB":
        model = HistGradientBoostingClassifier(
            max_leaf_nodes=candidate.setting, max_iter=100, learning_rate=0.1,
            early_stopping=False, random_state=cm.SEED,
        )
    else:
        raise ValueError(f"Unknown family: {candidate.family}")

    numeric = list(cm.NUMERIC)
    steps = []
    if candidate.with_derived:
        numeric.extend(DERIVED_FEATURES)
        steps.append(("derive", FunctionTransformer(
            add_order_features, feature_names_out=derived_feature_names,
        )))
    steps.extend([
        ("preprocess", make_preprocessor(
            scale_numeric=candidate.family == "LR", dense=candidate.family == "HGB", numeric=numeric,
        )),
        ("model", model),
    ])
    return Pipeline(steps)


def fit_pipeline(candidate, X, y):
    pipeline = make_pipeline(candidate)
    with threadpool_limits(limits=1):
        start = perf_counter()
        pipeline.fit(X, y)
        fit_seconds = perf_counter() - start
    return pipeline, fit_seconds


def score_orders(pipeline, X):
    positive = list(pipeline.classes_).index(1)
    with threadpool_limits(limits=1):
        scores = pipeline.predict_proba(X)[:, positive]
    return pd.Series(scores, index=X.index, name="score")


def ranking_metrics(cohort, scores, *, is_ml=True):
    result = cm.evaluate(cohort, scores, budget=DAILY_LIMIT, is_ml=is_ml)
    scores = scores.reindex(cohort.index)
    keys = ("checked", "TP", "recall", "precision", "checks_per_late", "saving_vs_no_control_BRL")
    return {
        **{key: result[key] for key in keys},
        "AP": average_precision_score(cohort.is_late, scores),
        "ROC_AUC": roc_auc_score(cohort.is_late, scores),
    }


def validate_candidate(candidate, X_train, y_train, X_val, val):
    pipeline, fit_seconds = fit_pipeline(candidate, X_train, y_train)
    metrics = ranking_metrics(val, score_orders(pipeline, X_val))
    return ValidationResult(candidate, pipeline, fit_seconds, metrics)


def selection_key(result):
    c = result.candidate
    return (
        -result.metrics["recall"], -result.metrics["AP"],
        FAMILY_ORDER.index(c.family), c.with_derived, c.class_weight is not None,
        GRIDS[c.family].index(c.setting),
    )


def initial_candidates():
    return [Candidate(family, setting) for family in FAMILY_ORDER for setting in GRIDS[family]]


def improvement_candidates(base_champions):
    logistic = next(result.candidate for result in base_champions if result.candidate.family == "LR")
    return [replace(result.candidate, with_derived=True) for result in base_champions] + [
        replace(logistic, class_weight="balanced"),
    ]


def best_by_family(results):
    return [
        min((r for r in results if r.candidate.family == family), key=selection_key)
        for family in FAMILY_ORDER
    ]


def parameter_label(candidate):
    name = {"LR": "C", "RF": "max_depth", "HGB": "max_leaf_nodes"}[candidate.family]
    extra = ", class_weight=balanced" if candidate.class_weight else ""
    return f"{name}={candidate.setting}{extra}"


def validation_row(result):
    candidate = result.candidate
    return {
        "model": candidate.family,
        "settings": parameter_label(candidate),
        "input_features": len(cm.FEATURES) + len(DERIVED_FEATURES) * candidate.with_derived,
        "fit_train_s": result.fit_seconds,
        **result.metrics,
    }


def save_validation_handoff(champions, winner, X_train, X_val, comparison, output_dir=OUTPUT_DIR):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for label, X in (("train", X_train), ("val", X_val)):
        scores = score_orders(winner.pipeline, X)
        scores.to_csv(output_dir / f"{label}_scores.csv", index_label="order_id")

    selected = winner.pipeline
    input_features = cm.FEATURES + (list(DERIVED_FEATURES) if winner.candidate.with_derived else [])
    feature_names = selected[:-1].get_feature_names_out().tolist()
    pd.Series(feature_names, name="feature").to_csv(output_dir / "feature_names.csv", index=False)
    joblib.dump(selected, output_dir / "train_pipeline.joblib", compress=3)
    comparison.to_csv(output_dir / "validation_comparison.csv", index=False)
    selection = {
        "data_sha256": cm.DATA_SHA256,
        "seed": cm.SEED,
        "comparison_budget": DAILY_LIMIT,
        "winner": asdict(winner.candidate),
        "candidates": [asdict(r.candidate) for r in champions],
        "estimator_parameters": {
            r.candidate.family: r.pipeline.named_steps["model"].get_params() for r in champions
        },
        "input_features": input_features,
        "encoded_features": feature_names,
        "versions": {"python": platform.python_version(), **{
            name: version(name) for name in ("pandas", "numpy", "scikit-learn", "scipy", "joblib", "threadpoolctl", "matplotlib")
        }},
    }
    (output_dir / "selection.json").write_text(json.dumps(selection, indent=2) + "\n", encoding="utf-8")
    return selection


def evaluate_frozen(parts, selection, comparison, *, rule_budget, ml_budget, scenario, output_dir=OUTPUT_DIR):
    """Use validation-frozen model specs and team-confirmed budgets in one test pass."""
    if rule_budget not in cm.BUDGETS or ml_budget not in cm.BUDGETS:
        raise ValueError("Both finalized budgets must come from common.BUDGETS")
    if set(scenario) != set(cm.SCENARIO):
        raise ValueError("Provide the complete, finalized financial scenario")
    if selection["data_sha256"] != cm.DATA_SHA256 or selection["seed"] != cm.SEED:
        raise ValueError("Dataset or seed differs from the frozen selection")
    if selection["comparison_budget"] != DAILY_LIMIT:
        raise ValueError("The fixed-budget comparison must use the validation limit")

    candidates = [Candidate(**spec) for spec in selection["candidates"]]
    winner = Candidate(**selection["winner"])
    if tuple(c.family for c in candidates) != FAMILY_ORDER or winner not in candidates:
        raise ValueError("The selection must contain one candidate per family and the validation winner")
    if set(comparison["model"]) != {"Правило", *FAMILY_ORDER} or not comparison["model"].is_unique:
        raise ValueError("The frozen comparison must have the rule and one row per family")
    for candidate in candidates:
        parameters = make_pipeline(candidate).named_steps["model"].get_params()
        if parameters != selection["estimator_parameters"][candidate.family]:
            raise ValueError(f"The estimator configuration changed for {candidate.family}")

    refit, test = parts["refit"], parts["test"]
    X_refit, X_test = cm.features(refit), cm.features(test)
    rule_scores = cm.baseline_score(refit, test)
    results = [{"model": "Правило", "fit_refit_s": np.nan, **ranking_metrics(test, rule_scores, is_ml=False)}]
    for candidate in candidates:
        pipeline, fit_seconds = fit_pipeline(candidate, X_refit, refit.is_late)
        scores = score_orders(pipeline, X_test)
        results.append({"model": candidate.family, "fit_refit_s": fit_seconds, **ranking_metrics(test, scores)})
        if candidate == winner:
            winner_scores = scores

    metrics = pd.DataFrame(results).rename(columns={
        key: f"test_{key}" for key in results[0] if key not in ("model", "fit_refit_s")
    }).drop(columns="test_saving_vs_no_control_BRL")
    final = comparison.merge(metrics, on="model", validate="one_to_one")
    policies = pd.DataFrame([
        {"model": "Без контроля", **cm.evaluate(test, rule_scores, 0, scenario, is_ml=False)},
        {"model": "Правило", **cm.evaluate(test, rule_scores, rule_budget, scenario, is_ml=False)},
        {"model": winner.family, **cm.evaluate(test, winner_scores, ml_budget, scenario, is_ml=True)},
    ])
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    winner_scores.to_csv(output_dir / "test_scores.csv", index_label="order_id")
    final.to_csv(output_dir / "final_comparison.csv", index=False)
    policies.to_csv(output_dir / "test_policies.csv", index=False)
    return final, policies
