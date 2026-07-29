"""Synthetic classification and regression datasets for ML methodology."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification, make_regression


@dataclass(frozen=True)
class DatasetBundle:
    features: pd.DataFrame
    target: pd.Series
    task: str
    name: str


def classification_dataset(
    sample_count: int = 1800,
    random_state: int = 42,
) -> DatasetBundle:
    x, y = make_classification(
        n_samples=sample_count,
        n_features=10,
        n_informative=6,
        n_redundant=2,
        n_repeated=0,
        n_clusters_per_class=2,
        weights=[0.72, 0.28],
        class_sep=1.15,
        flip_y=0.035,
        random_state=random_state,
    )

    columns = [f"sensor_feature_{i+1}" for i in range(x.shape[1])]
    frame = pd.DataFrame(x, columns=columns)
    rng = np.random.default_rng(random_state)

    frame["robot_mode"] = rng.choice(
        ["indoor", "outdoor", "warehouse"],
        size=sample_count,
        p=[0.38, 0.27, 0.35],
    )
    frame["sensor_family"] = rng.choice(
        ["lidar", "camera", "fusion"],
        size=sample_count,
        p=[0.35, 0.30, 0.35],
    )

    # Introduce realistic missing values only in input features.
    for column in columns[:4]:
        missing = rng.random(sample_count) < 0.045
        frame.loc[missing, column] = np.nan

    # Add a few outliers to demonstrate robustness considerations.
    outlier_indices = rng.choice(
        sample_count,
        size=max(8, sample_count // 80),
        replace=False,
    )
    frame.loc[outlier_indices, "sensor_feature_1"] *= 7.0

    target = pd.Series(y, name="unsafe_event")
    return DatasetBundle(
        features=frame,
        target=target,
        task="classification",
        name="Robotic Safety Event Classification",
    )


def regression_dataset(
    sample_count: int = 1400,
    random_state: int = 84,
) -> DatasetBundle:
    x, y = make_regression(
        n_samples=sample_count,
        n_features=8,
        n_informative=6,
        noise=18.0,
        random_state=random_state,
    )

    columns = [f"motion_feature_{i+1}" for i in range(x.shape[1])]
    frame = pd.DataFrame(x, columns=columns)
    rng = np.random.default_rng(random_state)

    frame["platform"] = rng.choice(
        ["mobile_robot", "autonomous_vehicle", "manipulator"],
        size=sample_count,
        p=[0.40, 0.35, 0.25],
    )

    for column in columns[:3]:
        missing = rng.random(sample_count) < 0.035
        frame.loc[missing, column] = np.nan

    target = pd.Series(y, name="energy_consumption")
    return DatasetBundle(
        features=frame,
        target=target,
        task="regression",
        name="Robot Energy Consumption Regression",
    )


def add_target_leakage_feature(
    features: pd.DataFrame,
    target: pd.Series,
    noise_std: float = 0.03,
    random_state: int = 7,
) -> pd.DataFrame:
    """Create an intentionally invalid feature to demonstrate leakage."""
    rng = np.random.default_rng(random_state)
    leaked = features.copy()
    leaked["future_failure_report"] = (
        target.to_numpy(dtype=float)
        + rng.normal(0.0, noise_std, len(target))
    )
    return leaked
