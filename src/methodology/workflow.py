"""Reusable machine-learning methodology utilities."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    StratifiedKFold,
    KFold,
    cross_validate,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


@dataclass(frozen=True)
class DataSplit:
    x_train: pd.DataFrame
    x_validation: pd.DataFrame
    x_test: pd.DataFrame
    y_train: pd.Series
    y_validation: pd.Series
    y_test: pd.Series


def split_classification_data(
    features: pd.DataFrame,
    target: pd.Series,
    random_state: int = 42,
) -> DataSplit:
    x_train_validation, x_test, y_train_validation, y_test = train_test_split(
        features,
        target,
        test_size=0.20,
        stratify=target,
        random_state=random_state,
    )
    x_train, x_validation, y_train, y_validation = train_test_split(
        x_train_validation,
        y_train_validation,
        test_size=0.25,
        stratify=y_train_validation,
        random_state=random_state,
    )
    return DataSplit(
        x_train.reset_index(drop=True),
        x_validation.reset_index(drop=True),
        x_test.reset_index(drop=True),
        y_train.reset_index(drop=True),
        y_validation.reset_index(drop=True),
        y_test.reset_index(drop=True),
    )


def split_regression_data(
    features: pd.DataFrame,
    target: pd.Series,
    random_state: int = 42,
) -> DataSplit:
    x_train_validation, x_test, y_train_validation, y_test = train_test_split(
        features,
        target,
        test_size=0.20,
        random_state=random_state,
    )
    x_train, x_validation, y_train, y_validation = train_test_split(
        x_train_validation,
        y_train_validation,
        test_size=0.25,
        random_state=random_state,
    )
    return DataSplit(
        x_train.reset_index(drop=True),
        x_validation.reset_index(drop=True),
        x_test.reset_index(drop=True),
        y_train.reset_index(drop=True),
        y_validation.reset_index(drop=True),
        y_test.reset_index(drop=True),
    )


def build_preprocessor(features: pd.DataFrame) -> ColumnTransformer:
    numeric_columns = features.select_dtypes(include=[np.number]).columns.tolist()
    categorical_columns = [
        column for column in features.columns
        if column not in numeric_columns
    ]

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])

    return ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_columns),
        ("categorical", categorical_pipeline, categorical_columns),
    ])


def classification_pipeline(
    features: pd.DataFrame,
    regularization_c: float = 1.0,
    class_weight: str | None = "balanced",
) -> Pipeline:
    return Pipeline([
        ("preprocessor", build_preprocessor(features)),
        (
            "model",
            LogisticRegression(
                C=float(regularization_c),
                class_weight=class_weight,
                max_iter=2000,
                random_state=42,
            ),
        ),
    ])


def regression_pipeline(
    features: pd.DataFrame,
    alpha: float = 1.0,
) -> Pipeline:
    return Pipeline([
        ("preprocessor", build_preprocessor(features)),
        ("model", Ridge(alpha=float(alpha))),
    ])


def classification_metrics(
    model: Pipeline,
    features: pd.DataFrame,
    target: pd.Series,
) -> dict:
    prediction = model.predict(features)
    probability = model.predict_proba(features)[:, 1]
    return {
        "accuracy": float(accuracy_score(target, prediction)),
        "balanced_accuracy": float(
            balanced_accuracy_score(target, prediction)
        ),
        "precision": float(
            precision_score(target, prediction, zero_division=0)
        ),
        "recall": float(
            recall_score(target, prediction, zero_division=0)
        ),
        "f1": float(
            f1_score(target, prediction, zero_division=0)
        ),
        "roc_auc": float(roc_auc_score(target, probability)),
    }


def regression_metrics(
    model: Pipeline,
    features: pd.DataFrame,
    target: pd.Series,
) -> dict:
    prediction = model.predict(features)
    rmse = np.sqrt(mean_squared_error(target, prediction))
    return {
        "rmse": float(rmse),
        "mae": float(mean_absolute_error(target, prediction)),
        "r2": float(r2_score(target, prediction)),
    }


def classification_cross_validation(
    features: pd.DataFrame,
    target: pd.Series,
    regularization_c: float = 1.0,
) -> pd.DataFrame:
    model = classification_pipeline(
        features,
        regularization_c=regularization_c,
    )
    splitter = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42,
    )
    scores = cross_validate(
        model,
        features,
        target,
        cv=splitter,
        scoring={
            "balanced_accuracy": "balanced_accuracy",
            "f1": "f1",
            "roc_auc": "roc_auc",
        },
        return_train_score=True,
    )

    return pd.DataFrame({
        "fold": np.arange(1, 6),
        "train_balanced_accuracy": scores["train_balanced_accuracy"],
        "validation_balanced_accuracy": scores["test_balanced_accuracy"],
        "train_f1": scores["train_f1"],
        "validation_f1": scores["test_f1"],
        "train_roc_auc": scores["train_roc_auc"],
        "validation_roc_auc": scores["test_roc_auc"],
    })


def regression_cross_validation(
    features: pd.DataFrame,
    target: pd.Series,
    alpha: float = 1.0,
) -> pd.DataFrame:
    model = regression_pipeline(features, alpha=alpha)
    splitter = KFold(
        n_splits=5,
        shuffle=True,
        random_state=42,
    )
    scores = cross_validate(
        model,
        features,
        target,
        cv=splitter,
        scoring={
            "neg_rmse": "neg_root_mean_squared_error",
            "r2": "r2",
        },
        return_train_score=True,
    )
    return pd.DataFrame({
        "fold": np.arange(1, 6),
        "train_rmse": -scores["train_neg_rmse"],
        "validation_rmse": -scores["test_neg_rmse"],
        "train_r2": scores["train_r2"],
        "validation_r2": scores["test_r2"],
    })
