from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch

FEATURE_COLUMNS = [
    "ph",
    "Hardness",
    "Solids",
    "Chloramines",
    "Sulfate",
    "Conductivity",
    "Organic_carbon",
    "Trihalomethanes",
    "Turbidity",
]
TARGET_COLUMN = "Potability"


@dataclass
class Dataset:
    X_train: torch.Tensor
    y_train: torch.Tensor
    X_test: torch.Tensor
    y_test: torch.Tensor
    feature_names: list
    impute_values: pd.Series
    feature_mean: pd.Series
    feature_std: pd.Series


def load_dataframe(csv_path):
    return pd.read_csv(csv_path)


def train_test_split(df, test_frac=0.20, seed=42):
    shuffled = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    n_test = int(round(len(shuffled) * test_frac))
    test_df = shuffled.iloc[:n_test].reset_index(drop=True)
    train_df = shuffled.iloc[n_test:].reset_index(drop=True)
    return train_df, test_df


def prepare(csv_path, test_frac=0.20, seed=42):
    df = load_dataframe(csv_path)
    train_df, test_df = train_test_split(df, test_frac=test_frac, seed=seed)

    impute_values = train_df[FEATURE_COLUMNS].median()
    train_X = train_df[FEATURE_COLUMNS].fillna(impute_values)
    test_X = test_df[FEATURE_COLUMNS].fillna(impute_values)

    feature_mean = train_X.mean()
    feature_std = train_X.std(ddof=0).replace(0.0, 1.0)
    train_X = (train_X - feature_mean) / feature_std
    test_X = (test_X - feature_mean) / feature_std

    train_y = (1 - train_df[TARGET_COLUMN]).astype("float32")
    test_y = (1 - test_df[TARGET_COLUMN]).astype("float32")

    def to_tensor(a):
        return torch.tensor(np.asarray(a), dtype=torch.float32)

    return Dataset(
        X_train=to_tensor(train_X.values),
        y_train=to_tensor(train_y.values).unsqueeze(1),
        X_test=to_tensor(test_X.values),
        y_test=to_tensor(test_y.values).unsqueeze(1),
        feature_names=list(FEATURE_COLUMNS),
        impute_values=impute_values,
        feature_mean=feature_mean,
        feature_std=feature_std,
    )
