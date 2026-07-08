from __future__ import annotations

from dataclasses import dataclass
from collections import defaultdict
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import torch
from torch.utils.data import DataLoader, Dataset


EXPECTED_TIMESTEPS = 125
EXPECTED_FEATURES = 45


@dataclass(frozen=True)
class ActivitySample:
    path: Path
    activity: str
    participant: str
    session: str


@dataclass
class ActivityData:
    x: np.ndarray
    y: np.ndarray
    metadata: pd.DataFrame
    class_names: list[str]


class ActivityDataset(Dataset):
    """PyTorch Dataset for flattened activity signals and integer labels."""

    def __init__(self, features: np.ndarray, labels: np.ndarray):
        """Store feature and label arrays as torch tensors."""
        if len(features) != len(labels):
            raise ValueError(
                f"features and labels must have the same length: "
                f"{len(features)} != {len(labels)}"
            )
        self.features = torch.as_tensor(features, dtype=torch.float32)
        self.labels = torch.as_tensor(labels, dtype=torch.long)

    def __len__(self) -> int:
        """Return the number of samples in the dataset."""
        return len(self.labels)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return one feature tensor and its label by index."""
        return self.features[index], self.labels[index]


def discover_samples(data_root: str | Path) -> list[ActivitySample]:
    """Discover raw activity files under data/aXX/pY/sZZ.txt."""
    root = Path(data_root)
    if not root.exists():
        raise FileNotFoundError(f"Data root does not exist: {root}")

    samples: list[ActivitySample] = []
    for activity_dir in sorted(root.glob("a[0-9][0-9]")):
        if not activity_dir.is_dir():
            continue
        for participant_dir in sorted(activity_dir.glob("p*")):
            if not participant_dir.is_dir():
                continue
            for txt_file in sorted(participant_dir.glob("s*.txt")):
                samples.append(
                    ActivitySample(
                        path=txt_file,
                        activity=activity_dir.name,
                        participant=participant_dir.name,
                        session=txt_file.stem,
                    )
                )
    if not samples:
        raise FileNotFoundError(f"No samples found under {root}")
    return samples


def read_signal(path: str | Path) -> np.ndarray:
    """Read one txt signal file and validate its expected 125 x 45 shape."""
    signal = np.loadtxt(path, delimiter=",", dtype=np.float32)
    if signal.shape != (EXPECTED_TIMESTEPS, EXPECTED_FEATURES):
        raise ValueError(
            f"{path} has shape {signal.shape}; expected "
            f"({EXPECTED_TIMESTEPS}, {EXPECTED_FEATURES})"
        )
    if not np.isfinite(signal).all():
        raise ValueError(f"{path} contains NaN or infinite values")
    return signal


def load_activity_data(data_root: str | Path, limit: int | None = None) -> ActivityData:
    """Load all activity txt files into x, y, metadata, and class names."""
    samples = discover_samples(data_root)
    if limit is not None:
        by_activity: dict[str, list[ActivitySample]] = defaultdict(list)
        for sample in samples:
            by_activity[sample.activity].append(sample)
        balanced: list[ActivitySample] = []
        class_names_for_limit = sorted(by_activity)
        per_class = max(1, limit // len(class_names_for_limit))
        remainder = limit % len(class_names_for_limit)
        for idx, activity in enumerate(class_names_for_limit):
            take = per_class + (1 if idx < remainder else 0)
            balanced.extend(by_activity[activity][:take])
        samples = sorted(balanced, key=lambda sample: sample.path.as_posix())[:limit]

    x = np.stack([read_signal(sample.path) for sample in samples])
    class_names = sorted({sample.activity for sample in samples})
    label_to_idx = {label: idx for idx, label in enumerate(class_names)}
    y = np.array([label_to_idx[sample.activity] for sample in samples], dtype=np.int64)

    metadata = pd.DataFrame(
        {
            "path": [str(sample.path) for sample in samples],
            "activity": [sample.activity for sample in samples],
            "label": y,
            "participant": [sample.participant for sample in samples],
            "session": [sample.session for sample in samples],
        }
    )
    return ActivityData(x=x, y=y, metadata=metadata, class_names=class_names)


def flatten_signals(x: np.ndarray) -> np.ndarray:
    """Flatten each 125 x 45 time-series sample into a 5625-feature vector."""
    if x.ndim != 3:
        raise ValueError(f"Expected a 3D array, got shape {x.shape}")
    return x.reshape(x.shape[0], -1).astype(np.float32)


def stratified_train_val_test_split(
    x: np.ndarray,
    y: np.ndarray,
    metadata: pd.DataFrame,
    test_size: float = 950 / 9120,
    val_size: float = 0.20,
    seed: int = 2026,
) -> dict[str, object]:
    """Split the raw dataset into train/validation/test using stratified labels.

    The original R assignment used a provided 8170/950 train/test split. Because
    this portfolio version starts from raw txt files, the default reproduces the
    same test-set size ratio, then reserves 20% of the remaining data for
    validation.
    """
    indices = np.arange(len(y))
    trainval_idx, test_idx = train_test_split(
        indices, test_size=test_size, stratify=y, random_state=seed
    )
    train_idx, val_idx = train_test_split(
        trainval_idx, test_size=val_size, stratify=y[trainval_idx], random_state=seed
    )
    return {
        "x_train": x[train_idx],
        "x_val": x[val_idx],
        "x_test": x[test_idx],
        "y_train": y[train_idx],
        "y_val": y[val_idx],
        "y_test": y[test_idx],
        "meta_train": metadata.iloc[train_idx].reset_index(drop=True),
        "meta_val": metadata.iloc[val_idx].reset_index(drop=True),
        "meta_test": metadata.iloc[test_idx].reset_index(drop=True),
        "train_idx": train_idx,
        "val_idx": val_idx,
        "test_idx": test_idx,
    }


def standardize_splits(
    x_train: np.ndarray, x_val: np.ndarray, x_test: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, StandardScaler]:
    """Fit StandardScaler on training data and transform all splits."""
    scaler = StandardScaler()
    x_train_std = scaler.fit_transform(x_train)
    x_val_std = scaler.transform(x_val)
    x_test_std = scaler.transform(x_test)
    return (
        x_train_std.astype(np.float32),
        x_val_std.astype(np.float32),
        x_test_std.astype(np.float32),
        scaler,
    )


def make_torch_dataset(x: np.ndarray, y: np.ndarray) -> ActivityDataset:
    """Wrap NumPy features and labels in the custom PyTorch Dataset."""
    return ActivityDataset(x, y)


def make_data_loaders(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    batch_size: int,
    seed: int = 2026,
) -> dict[str, object]:
    """Create train, validation, and test DataLoaders."""
    generator = torch.Generator().manual_seed(seed)
    return {
        "train": DataLoader(
            make_torch_dataset(x_train, y_train),
            batch_size=batch_size,
            shuffle=True,
            generator=generator,
        ),
        "val": DataLoader(make_torch_dataset(x_val, y_val), batch_size=batch_size),
        "test": DataLoader(make_torch_dataset(x_test, y_test), batch_size=batch_size),
    }


def assert_no_invalid_values(arrays: Iterable[np.ndarray]) -> None:
    """Raise an error if any array contains NaN or infinite values."""
    for array in arrays:
        if not np.isfinite(array).all():
            raise ValueError("Array contains NaN or infinite values")
