"""Machine Learning Series Phase 1: methodology foundations."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    RocCurveDisplay,
)
from sklearn.model_selection import ParameterGrid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.analysis.learning_curves import classification_learning_curve
from src.data.datasets import (
    add_target_leakage_feature,
    classification_dataset,
    regression_dataset,
)
from src.methodology.workflow import (
    classification_cross_validation,
    classification_metrics,
    classification_pipeline,
    regression_cross_validation,
    regression_metrics,
    regression_pipeline,
    split_classification_data,
    split_regression_data,
)

FIG = ROOT / "results" / "figures"
ANI = ROOT / "results" / "animations"
MET = ROOT / "results" / "metrics"


def save_lifecycle_diagram() -> None:
    fig, ax = plt.subplots(figsize=(14.0, 5.2))
    ax.set_xlim(0.0, 15.0)
    ax.set_ylim(0.0, 5.0)
    ax.axis("off")

    labels = [
        "Problem\nformulation",
        "Data\ncollection",
        "Cleaning and\npreprocessing",
        "Train / validation /\ntest split",
        "Model training\nand tuning",
        "Evaluation",
        "Deployment and\nmonitoring",
    ]
    x_positions = np.linspace(0.4, 12.8, len(labels))

    for x, label in zip(x_positions, labels):
        ax.add_patch(FancyBboxPatch(
            (x, 1.8),
            1.7,
            1.15,
            boxstyle="round,pad=0.05",
            fill=False,
            linewidth=2.0,
        ))
        ax.text(
            x + 0.85,
            2.375,
            label,
            ha="center",
            va="center",
            fontsize=9.5,
        )

    for index in range(len(labels) - 1):
        ax.add_patch(FancyArrowPatch(
            (x_positions[index] + 1.7, 2.375),
            (x_positions[index + 1], 2.375),
            arrowstyle="->",
            mutation_scale=16,
            linewidth=1.5,
        ))

    ax.add_patch(FancyArrowPatch(
        (13.55, 1.75),
        (1.2, 1.2),
        connectionstyle="arc3,rad=-0.18",
        arrowstyle="->",
        mutation_scale=16,
        linewidth=1.4,
    ))
    ax.text(
        7.5,
        0.65,
        "Monitoring creates feedback for the next data and modeling cycle.",
        ha="center",
        fontsize=10.5,
    )
    ax.text(
        7.5,
        4.15,
        "Machine-Learning Methodology Lifecycle",
        ha="center",
        fontsize=18,
    )

    fig.tight_layout()
    fig.savefig(FIG / "01_ml_methodology_lifecycle.png", dpi=190)
    plt.close(fig)


def save_dataset_overview(
    classification_bundle,
    classification_split,
) -> None:
    target = classification_bundle.target
    numeric = classification_bundle.features.select_dtypes(
        include=[np.number]
    )

    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.8))

    class_counts = target.value_counts().sort_index()
    axes[0].bar(
        ["Safe class", "Unsafe class"],
        class_counts.to_numpy(),
    )
    axes[0].set_title("Class Distribution")
    axes[0].set_ylabel("Samples")
    axes[0].grid(True, axis="y", alpha=0.3)

    split_counts = [
        len(classification_split.x_train),
        len(classification_split.x_validation),
        len(classification_split.x_test),
    ]
    axes[1].bar(
        ["Train", "Validation", "Test"],
        split_counts,
    )
    axes[1].set_title("Data Split")
    axes[1].set_ylabel("Samples")
    axes[1].grid(True, axis="y", alpha=0.3)

    missing_fraction = numeric.isna().mean().sort_values(ascending=False)
    axes[2].bar(
        missing_fraction.index,
        missing_fraction.to_numpy(),
    )
    axes[2].set_title("Missing-Value Fraction")
    axes[2].set_ylabel("Fraction")
    axes[2].tick_params(axis="x", rotation=65)
    axes[2].grid(True, axis="y", alpha=0.3)

    fig.suptitle("Dataset Understanding before Modeling")
    fig.tight_layout()
    fig.savefig(FIG / "02_dataset_overview.png", dpi=190)
    plt.close(fig)


def tune_classification_model(
    split,
) -> tuple[object, pd.DataFrame]:
    rows = []
    for params in ParameterGrid({
        "regularization_c": [0.03, 0.1, 0.3, 1.0, 3.0, 10.0],
        "class_weight": [None, "balanced"],
    }):
        model = classification_pipeline(
            split.x_train,
            regularization_c=params["regularization_c"],
            class_weight=params["class_weight"],
        )
        model.fit(split.x_train, split.y_train)
        metrics = classification_metrics(
            model,
            split.x_validation,
            split.y_validation,
        )
        rows.append({
            **params,
            **metrics,
        })

    table = pd.DataFrame(rows).sort_values(
        ["f1", "roc_auc", "balanced_accuracy"],
        ascending=False,
    ).reset_index(drop=True)

    best = table.iloc[0]
    model = classification_pipeline(
        split.x_train,
        regularization_c=float(best["regularization_c"]),
        class_weight=(
            None
            if pd.isna(best["class_weight"])
            else str(best["class_weight"])
        ),
    )
    combined_x = pd.concat(
        [split.x_train, split.x_validation],
        ignore_index=True,
    )
    combined_y = pd.concat(
        [split.y_train, split.y_validation],
        ignore_index=True,
    )
    model.fit(combined_x, combined_y)

    fig, ax = plt.subplots(figsize=(10.5, 5.8))
    for class_weight, group in table.groupby(
        table["class_weight"].fillna("None")
    ):
        group = group.sort_values("regularization_c")
        ax.plot(
            group["regularization_c"],
            group["f1"],
            marker="o",
            linewidth=2.0,
            label=f"class_weight={class_weight}",
        )
    ax.set_xscale("log")
    ax.set_xlabel("Regularization parameter C")
    ax.set_ylabel("Validation F1")
    ax.set_title("Hyperparameter Tuning on the Validation Set")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / "03_hyperparameter_tuning.png", dpi=190)
    plt.close(fig)

    return model, table


def save_classification_evaluation(
    model,
    split,
) -> dict:
    metrics = classification_metrics(
        model,
        split.x_test,
        split.y_test,
    )

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.0))
    ConfusionMatrixDisplay.from_estimator(
        model,
        split.x_test,
        split.y_test,
        ax=axes[0],
        colorbar=False,
    )
    axes[0].set_title("Test Confusion Matrix")

    RocCurveDisplay.from_estimator(
        model,
        split.x_test,
        split.y_test,
        ax=axes[1],
    )
    axes[1].set_title("Test ROC Curve")
    axes[1].grid(True, alpha=0.3)

    PrecisionRecallDisplay.from_estimator(
        model,
        split.x_test,
        split.y_test,
        ax=axes[2],
    )
    axes[2].set_title("Test Precision–Recall Curve")
    axes[2].grid(True, alpha=0.3)

    fig.suptitle("Independent Test-Set Evaluation")
    fig.tight_layout()
    fig.savefig(FIG / "04_classification_evaluation.png", dpi=190)
    plt.close(fig)

    return metrics


def save_cross_validation(
    classification_bundle,
    regression_bundle,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    classification_cv = classification_cross_validation(
        classification_bundle.features,
        classification_bundle.target,
    )
    regression_cv = regression_cross_validation(
        regression_bundle.features,
        regression_bundle.target,
    )

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.0))
    axes[0].plot(
        classification_cv["fold"],
        classification_cv["validation_balanced_accuracy"],
        marker="o",
        linewidth=2.0,
        label="Balanced accuracy",
    )
    axes[0].plot(
        classification_cv["fold"],
        classification_cv["validation_f1"],
        marker="s",
        linewidth=2.0,
        label="F1",
    )
    axes[0].plot(
        classification_cv["fold"],
        classification_cv["validation_roc_auc"],
        marker="^",
        linewidth=2.0,
        label="ROC AUC",
    )
    axes[0].set_title("Classification Cross-Validation")
    axes[0].set_xlabel("Fold")
    axes[0].set_ylabel("Score")
    axes[0].set_ylim(0.0, 1.05)
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(
        regression_cv["fold"],
        regression_cv["validation_r2"],
        marker="o",
        linewidth=2.0,
        label="Validation R²",
    )
    axes[1].set_title("Regression Cross-Validation")
    axes[1].set_xlabel("Fold")
    axes[1].set_ylabel("R²")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    fig.suptitle("Cross-Validation Measures Performance Variability")
    fig.tight_layout()
    fig.savefig(FIG / "05_cross_validation.png", dpi=190)
    plt.close(fig)

    return classification_cv, regression_cv


def save_learning_curve(
    classification_bundle,
) -> pd.DataFrame:
    table = classification_learning_curve(
        classification_bundle.features,
        classification_bundle.target,
    )

    fig, ax = plt.subplots(figsize=(10.5, 5.8))
    ax.plot(
        table["training_samples"],
        table["train_mean"],
        marker="o",
        linewidth=2.0,
        label="Training balanced accuracy",
    )
    ax.fill_between(
        table["training_samples"],
        table["train_mean"] - table["train_std"],
        table["train_mean"] + table["train_std"],
        alpha=0.18,
    )
    ax.plot(
        table["training_samples"],
        table["validation_mean"],
        marker="s",
        linewidth=2.0,
        label="Validation balanced accuracy",
    )
    ax.fill_between(
        table["training_samples"],
        table["validation_mean"] - table["validation_std"],
        table["validation_mean"] + table["validation_std"],
        alpha=0.18,
    )
    ax.set_xlabel("Training samples")
    ax.set_ylabel("Balanced accuracy")
    ax.set_ylim(0.0, 1.05)
    ax.set_title("Learning Curve")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / "06_learning_curve.png", dpi=190)
    plt.close(fig)

    return table


def save_leakage_study(
    classification_bundle,
) -> pd.DataFrame:
    clean_split = split_classification_data(
        classification_bundle.features,
        classification_bundle.target,
        random_state=91,
    )
    clean_model = classification_pipeline(clean_split.x_train)
    clean_model.fit(clean_split.x_train, clean_split.y_train)
    clean_metrics = classification_metrics(
        clean_model,
        clean_split.x_test,
        clean_split.y_test,
    )

    leaked_features = add_target_leakage_feature(
        classification_bundle.features,
        classification_bundle.target,
    )
    leaked_split = split_classification_data(
        leaked_features,
        classification_bundle.target,
        random_state=91,
    )
    leaked_model = classification_pipeline(leaked_split.x_train)
    leaked_model.fit(leaked_split.x_train, leaked_split.y_train)
    leaked_metrics = classification_metrics(
        leaked_model,
        leaked_split.x_test,
        leaked_split.y_test,
    )

    table = pd.DataFrame([
        {"case": "Valid features", **clean_metrics},
        {"case": "Target leakage feature", **leaked_metrics},
    ])

    fig, ax = plt.subplots(figsize=(10.0, 5.6))
    x = np.arange(len(table))
    width = 0.24
    ax.bar(
        x - width,
        table["balanced_accuracy"],
        width,
        label="Balanced accuracy",
    )
    ax.bar(
        x,
        table["f1"],
        width,
        label="F1",
    )
    ax.bar(
        x + width,
        table["roc_auc"],
        width,
        label="ROC AUC",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(table["case"])
    ax.set_ylim(0.0, 1.08)
    ax.set_title("Target Leakage Produces Misleadingly Excellent Results")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / "07_target_leakage_study.png", dpi=190)
    plt.close(fig)

    return table


def save_regression_evaluation(
    regression_bundle,
) -> tuple[dict, pd.DataFrame]:
    split = split_regression_data(
        regression_bundle.features,
        regression_bundle.target,
    )

    rows = []
    for alpha in [0.01, 0.1, 1.0, 10.0, 100.0]:
        model = regression_pipeline(
            split.x_train,
            alpha=alpha,
        )
        model.fit(split.x_train, split.y_train)
        validation = regression_metrics(
            model,
            split.x_validation,
            split.y_validation,
        )
        rows.append({
            "alpha": alpha,
            **validation,
        })

    tuning = pd.DataFrame(rows).sort_values("rmse")
    best_alpha = float(tuning.iloc[0]["alpha"])

    final_model = regression_pipeline(
        split.x_train,
        alpha=best_alpha,
    )
    combined_x = pd.concat(
        [split.x_train, split.x_validation],
        ignore_index=True,
    )
    combined_y = pd.concat(
        [split.y_train, split.y_validation],
        ignore_index=True,
    )
    final_model.fit(combined_x, combined_y)
    metrics = regression_metrics(
        final_model,
        split.x_test,
        split.y_test,
    )
    prediction = final_model.predict(split.x_test)
    residual = split.y_test.to_numpy() - prediction

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2))
    axes[0].scatter(
        split.y_test,
        prediction,
        s=18,
        alpha=0.65,
    )
    minimum = min(float(split.y_test.min()), float(prediction.min()))
    maximum = max(float(split.y_test.max()), float(prediction.max()))
    axes[0].plot(
        [minimum, maximum],
        [minimum, maximum],
        linestyle="--",
        linewidth=1.7,
    )
    axes[0].set_xlabel("True target")
    axes[0].set_ylabel("Predicted target")
    axes[0].set_title("Regression Predictions")
    axes[0].grid(True, alpha=0.3)

    axes[1].scatter(
        prediction,
        residual,
        s=18,
        alpha=0.65,
    )
    axes[1].axhline(0.0, linestyle="--", linewidth=1.7)
    axes[1].set_xlabel("Predicted target")
    axes[1].set_ylabel("Residual")
    axes[1].set_title("Residual Analysis")
    axes[1].grid(True, alpha=0.3)

    fig.suptitle("Regression Test Evaluation")
    fig.tight_layout()
    fig.savefig(FIG / "08_regression_evaluation.png", dpi=190)
    plt.close(fig)

    return metrics, tuning


def save_metric_summary(
    classification_metrics_test,
    regression_metrics_test,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.8))

    classification_labels = [
        "Accuracy",
        "Balanced\naccuracy",
        "Precision",
        "Recall",
        "F1",
        "ROC AUC",
    ]
    classification_values = [
        classification_metrics_test["accuracy"],
        classification_metrics_test["balanced_accuracy"],
        classification_metrics_test["precision"],
        classification_metrics_test["recall"],
        classification_metrics_test["f1"],
        classification_metrics_test["roc_auc"],
    ]
    axes[0].bar(
        np.arange(len(classification_labels)),
        classification_values,
    )
    axes[0].set_xticks(np.arange(len(classification_labels)))
    axes[0].set_xticklabels(classification_labels, rotation=20)
    axes[0].set_ylim(0.0, 1.08)
    axes[0].set_title("Classification Test Metrics")
    axes[0].grid(True, axis="y", alpha=0.3)

    regression_labels = ["R²", "Normalized RMSE", "Normalized MAE"]
    normalization = 200.0
    regression_values = [
        regression_metrics_test["r2"],
        regression_metrics_test["rmse"] / normalization,
        regression_metrics_test["mae"] / normalization,
    ]
    axes[1].bar(
        np.arange(len(regression_labels)),
        regression_values,
    )
    axes[1].set_xticks(np.arange(len(regression_labels)))
    axes[1].set_xticklabels(regression_labels, rotation=20)
    axes[1].set_title("Regression Test Metrics")
    axes[1].grid(True, axis="y", alpha=0.3)

    fig.suptitle("Independent Test-Set Summary")
    fig.tight_layout()
    fig.savefig(FIG / "09_metric_summary.png", dpi=190)
    plt.close(fig)


def save_learning_curve_animation(
    learning_curve_table,
) -> None:
    fig, ax = plt.subplots(figsize=(9.5, 5.6))

    def update(frame: int):
        ax.clear()
        subset = learning_curve_table.iloc[:frame + 1]
        ax.plot(
            subset["training_samples"],
            subset["train_mean"],
            marker="o",
            linewidth=2.2,
            label="Training score",
        )
        ax.plot(
            subset["training_samples"],
            subset["validation_mean"],
            marker="s",
            linewidth=2.2,
            label="Validation score",
        )
        ax.set_xlim(
            0,
            float(learning_curve_table["training_samples"].max()) * 1.08,
        )
        ax.set_ylim(0.45, 1.02)
        ax.set_xlabel("Training samples")
        ax.set_ylabel("Balanced accuracy")
        ax.set_title(
            "How Performance Changes as More Training Data Becomes Available"
        )
        ax.grid(True, alpha=0.3)
        ax.legend()
        return []

    animation = FuncAnimation(
        fig,
        update,
        frames=len(learning_curve_table),
        interval=700,
        blit=False,
    )
    animation.save(
        ANI / "learning_curve_growth.gif",
        writer=PillowWriter(fps=2),
        dpi=85,
    )
    plt.close(fig)


def save_results(
    classification_bundle,
    regression_bundle,
    classification_split,
    tuning_table,
    classification_test_metrics,
    classification_cv,
    regression_cv,
    learning_curve_table,
    leakage_table,
    regression_test_metrics,
    regression_tuning,
) -> None:
    tuning_table.to_csv(
        MET / "classification_hyperparameter_tuning.csv",
        index=False,
    )
    classification_cv.to_csv(
        MET / "classification_cross_validation.csv",
        index=False,
    )
    regression_cv.to_csv(
        MET / "regression_cross_validation.csv",
        index=False,
    )
    learning_curve_table.to_csv(
        MET / "classification_learning_curve.csv",
        index=False,
    )
    leakage_table.to_csv(
        MET / "target_leakage_study.csv",
        index=False,
    )
    regression_tuning.to_csv(
        MET / "regression_hyperparameter_tuning.csv",
        index=False,
    )
    pd.DataFrame([classification_test_metrics]).to_csv(
        MET / "classification_test_metrics.csv",
        index=False,
    )
    pd.DataFrame([regression_test_metrics]).to_csv(
        MET / "regression_test_metrics.csv",
        index=False,
    )

    split_summary = pd.DataFrame([
        {
            "split": "train",
            "sample_count": len(classification_split.x_train),
            "positive_fraction": float(classification_split.y_train.mean()),
        },
        {
            "split": "validation",
            "sample_count": len(classification_split.x_validation),
            "positive_fraction": float(classification_split.y_validation.mean()),
        },
        {
            "split": "test",
            "sample_count": len(classification_split.x_test),
            "positive_fraction": float(classification_split.y_test.mean()),
        },
    ])
    split_summary.to_csv(
        MET / "classification_split_summary.csv",
        index=False,
    )

    summary = {
        "series": "Machine Learning and Artificial Intelligence Methods",
        "phase": 1,
        "topic": "Machine-learning methodology foundations",
        "classification_dataset": {
            "name": classification_bundle.name,
            "samples": int(len(classification_bundle.features)),
            "features_before_encoding": int(
                classification_bundle.features.shape[1]
            ),
            "positive_class_fraction": float(
                classification_bundle.target.mean()
            ),
        },
        "regression_dataset": {
            "name": regression_bundle.name,
            "samples": int(len(regression_bundle.features)),
            "features_before_encoding": int(
                regression_bundle.features.shape[1]
            ),
        },
        "classification_test_metrics": classification_test_metrics,
        "regression_test_metrics": regression_test_metrics,
        "classification_cross_validation_mean": {
            column: float(classification_cv[column].mean())
            for column in classification_cv.columns
            if column != "fold"
        },
        "regression_cross_validation_mean": {
            column: float(regression_cv[column].mean())
            for column in regression_cv.columns
            if column != "fold"
        },
        "best_classification_configuration": (
            tuning_table.iloc[0].to_dict()
        ),
        "best_regression_configuration": (
            regression_tuning.iloc[0].to_dict()
        ),
        "leakage_comparison": leakage_table.to_dict(
            orient="records"
        ),
        "important_notes": [
            "Problem formulation and target definition come before algorithm selection.",
            "Training data fits the model, validation data supports model selection, and test data is reserved for final unbiased evaluation.",
            "Preprocessing is placed inside a pipeline so every cross-validation fold fits its transformations only on training data.",
            "Stratified splitting preserves class proportions for imbalanced classification.",
            "Accuracy alone can be misleading when classes are imbalanced; balanced accuracy, recall, precision, F1, ROC AUC, and the confusion matrix provide complementary views.",
            "Cross-validation estimates variability across different training and validation partitions.",
            "A learning curve helps distinguish high bias, high variance, and insufficient data.",
            "Target leakage can produce unrealistic near-perfect results that fail after deployment.",
            "Deployment requires monitoring for data drift, concept drift, latency, fairness, and safety.",
        ],
    }

    (MET / "experiment_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    if classification_test_metrics["balanced_accuracy"] < 0.72:
        raise RuntimeError(
            "Classification balanced accuracy is unexpectedly low"
        )
    if classification_test_metrics["roc_auc"] < 0.80:
        raise RuntimeError(
            "Classification ROC AUC is unexpectedly low"
        )
    if regression_test_metrics["r2"] < 0.80:
        raise RuntimeError(
            "Regression R2 is unexpectedly low"
        )
    if leakage_table.iloc[1]["roc_auc"] < 0.98:
        raise RuntimeError(
            "Leakage demonstration did not produce the expected warning signal"
        )


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    ANI.mkdir(parents=True, exist_ok=True)
    MET.mkdir(parents=True, exist_ok=True)

    classification_bundle = classification_dataset()
    regression_bundle = regression_dataset()

    classification_split = split_classification_data(
        classification_bundle.features,
        classification_bundle.target,
    )

    save_lifecycle_diagram()
    save_dataset_overview(
        classification_bundle,
        classification_split,
    )

    classification_model, tuning_table = tune_classification_model(
        classification_split
    )
    classification_test_metrics = save_classification_evaluation(
        classification_model,
        classification_split,
    )

    classification_cv, regression_cv = save_cross_validation(
        classification_bundle,
        regression_bundle,
    )
    learning_curve_table = save_learning_curve(
        classification_bundle
    )
    leakage_table = save_leakage_study(
        classification_bundle
    )
    regression_test_metrics, regression_tuning = (
        save_regression_evaluation(
            regression_bundle
        )
    )

    save_metric_summary(
        classification_test_metrics,
        regression_test_metrics,
    )
    save_learning_curve_animation(
        learning_curve_table
    )

    save_results(
        classification_bundle,
        regression_bundle,
        classification_split,
        tuning_table,
        classification_test_metrics,
        classification_cv,
        regression_cv,
        learning_curve_table,
        leakage_table,
        regression_test_metrics,
        regression_tuning,
    )

    print(
        "Machine-learning methodology foundations project completed successfully."
    )


if __name__ == "__main__":
    main()
