"""Tests for machine-learning methodology foundations."""

import numpy as np

from src.data.datasets import (
    add_target_leakage_feature,
    classification_dataset,
    regression_dataset,
)
from src.methodology.workflow import (
    classification_metrics,
    classification_pipeline,
    regression_metrics,
    regression_pipeline,
    split_classification_data,
    split_regression_data,
)


def test_classification_split_is_disjoint_in_size() -> None:
    bundle = classification_dataset(sample_count=600)
    split = split_classification_data(
        bundle.features,
        bundle.target,
    )

    total = (
        len(split.x_train)
        + len(split.x_validation)
        + len(split.x_test)
    )
    assert total == len(bundle.features)


def test_stratification_preserves_class_fraction() -> None:
    bundle = classification_dataset(sample_count=800)
    split = split_classification_data(
        bundle.features,
        bundle.target,
    )
    overall = float(bundle.target.mean())

    assert abs(float(split.y_train.mean()) - overall) < 0.03
    assert abs(float(split.y_validation.mean()) - overall) < 0.04
    assert abs(float(split.y_test.mean()) - overall) < 0.04


def test_classification_pipeline_handles_missing_and_categories() -> None:
    bundle = classification_dataset(sample_count=700)
    split = split_classification_data(
        bundle.features,
        bundle.target,
    )
    model = classification_pipeline(split.x_train)
    model.fit(split.x_train, split.y_train)

    metrics = classification_metrics(
        model,
        split.x_test,
        split.y_test,
    )
    assert metrics["balanced_accuracy"] > 0.65
    assert 0.0 <= metrics["roc_auc"] <= 1.0


def test_regression_pipeline_handles_missing_and_categories() -> None:
    bundle = regression_dataset(sample_count=700)
    split = split_regression_data(
        bundle.features,
        bundle.target,
    )
    model = regression_pipeline(split.x_train)
    model.fit(split.x_train, split.y_train)

    metrics = regression_metrics(
        model,
        split.x_test,
        split.y_test,
    )
    assert np.isfinite(metrics["rmse"])
    assert metrics["r2"] > 0.75


def test_target_leakage_feature_is_added() -> None:
    bundle = classification_dataset(sample_count=300)
    leaked = add_target_leakage_feature(
        bundle.features,
        bundle.target,
    )

    assert "future_failure_report" in leaked.columns
    correlation = np.corrcoef(
        leaked["future_failure_report"],
        bundle.target,
    )[0, 1]
    assert correlation > 0.98
