from __future__ import annotations

import argparse
import os
import random
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd

# Avoid a Windows OpenMP runtime conflict that can occur when PyTorch is used
# alongside scientific Python packages from different binary distributions.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import torch
import torch.nn as nn

from .data import (
    assert_no_invalid_values,
    flatten_signals,
    load_activity_data,
    make_data_loaders,
    standardize_splits,
    stratified_train_val_test_split,
)
from .evaluate import evaluate, save_metrics
from .models import build_model


def set_seed(seed: int) -> None:
    """Set Python, NumPy, and PyTorch random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def train(
    loader: torch.utils.data.DataLoader,
    model: nn.Module,
    loss_fn: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: str,
) -> float:
    """Train the model for one epoch and return average batch loss."""
    model.train()
    total_loss = 0.0

    for x, y in loader:
        x = x.to(device)
        y = y.to(device)

        pred = model(x)
        loss = loss_fn(pred, y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(loader)


def train_model(
    model: nn.Module,
    loaders: dict[str, object],
    lr: float,
    weight_decay: float,
    max_epochs: int,
    patience: int,
    device: str,
    checkpoint_path: str | Path | None = None,
) -> tuple[nn.Module, pd.DataFrame]:
    """Train a model, track validation F1, and restore the best weights."""
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)
    
    model.to(device)


    best_state = deepcopy(model.state_dict()) # deepcopy the model's state_dict to keep track of the best model weights
    best_f1 = -np.inf
    epochs_without_improvement = 0
    history: list[dict[str, float]] = []

    for epoch in range(1, max_epochs + 1):
        train_loss = train(loaders["train"], model, loss_fn, optimizer, device)
        acc, precision, recall, f1 = evaluate(loaders["val"], model, device)
        scheduler.step()

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_accuracy": acc,
            "val_precision": precision,
            "val_recall": recall,
            "val_f1": f1,
        }
        history.append(row)
        print(
            f"Epoch {epoch} "
            f"Loss:{train_loss:.4f} "
            f"Acc:{acc:.4f} "
            f"P:{precision:.4f} "
            f"R:{recall:.4f} "
            f"F1:{f1:.4f}"
        )
        if f1 > best_f1:
            best_f1 = f1
            best_state = deepcopy(model.state_dict())
            if checkpoint_path is not None:
                torch.save(model.state_dict(), checkpoint_path)
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                break

    model.load_state_dict(best_state)
    return model, pd.DataFrame(history)


def save_model_checkpoint(
    model: nn.Module,
    path: str | Path,
) -> None:
    """Save only the model state_dict to a .pth checkpoint file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)
    print(f"Saved model state_dict to {path}")


def prepare_data(args):
    """Load raw data, flatten signals, split data, and standardize features."""
    raw = load_activity_data(args.data_root, limit=args.limit)
    x_flat = flatten_signals(raw.x)
    split = stratified_train_val_test_split(
        x_flat,
        raw.y,
        raw.metadata,
        test_size=args.test_size,
        val_size=args.val_size,
        seed=args.seed,
    )
    x_train, x_val, x_test, scaler = standardize_splits(
        split["x_train"], split["x_val"], split["x_test"]
    )
    assert_no_invalid_values([x_train, x_val, x_test])
    split.update({"x_train": x_train, "x_val": x_val, "x_test": x_test})
    return raw, split, scaler


def run_experiment(args) -> None:
    """Run the full baseline, grid-search, final evaluation, and saving result."""
    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    output_dir = Path(args.output_dir)
    (output_dir / "metrics").mkdir(parents=True, exist_ok=True)
    (output_dir / "checkpoints").mkdir(parents=True, exist_ok=True)

    raw, split, _ = prepare_data(args)
    input_dim = split["x_train"].shape[1]
    num_classes = len(raw.class_names)

    print(f"Loaded {len(raw.y)} samples with shape {raw.x.shape[1:]}")
    print(f"Input dimension: {input_dim}; classes: {num_classes}; device: {device}")

    baseline_loaders = make_data_loaders(
        split["x_train"],
        split["y_train"],
        split["x_val"],
        split["y_val"],
        split["x_test"],
        split["y_test"],
        batch_size=args.baseline_batch_size,
        seed=args.seed,
    )
    baseline = build_model("baseline", input_dim=input_dim, num_classes=num_classes)
    baseline, baseline_history = train_model(
        baseline,
        baseline_loaders,
        lr=args.baseline_lr,
        weight_decay=0.0,
        max_epochs=args.epochs,
        patience=args.patience,
        device=device,
    )
    baseline_history.to_csv(output_dir / "metrics" / "baseline_history.csv", index=False)
    acc, precision, recall, f1 = evaluate(baseline_loaders["val"], baseline, device)
    baseline_val_metrics = {
        "accuracy": acc,
        "macro_precision": precision,
        "macro_recall": recall,
        "macro_f1": f1,
    }
    save_metrics(baseline_val_metrics, output_dir / "metrics" / "baseline_val_metrics.csv")

    grid_rows = []
    grid_histories = {}
    for lr in args.grid_lr:
        for batch_size in args.grid_batch_size:
            for weight_decay in args.grid_weight_decay:
                print(
                    f"Grid run: lr={lr}, batch_size={batch_size}, "
                    f"weight_decay={weight_decay}"
                )
                loaders = make_data_loaders(
                    split["x_train"],
                    split["y_train"],
                    split["x_val"],
                    split["y_val"],
                    split["x_test"],
                    split["y_test"],
                    batch_size=batch_size,
                    seed=args.seed,
                )
                model = build_model(
                    "regularized", input_dim=input_dim, num_classes=num_classes
                )
                model, history = train_model(
                    model,
                    loaders,
                    lr=lr,
                    weight_decay=weight_decay,
                    max_epochs=args.epochs,
                    patience=args.patience,
                    device=device,
                )
                run_name = f"regularized_lr{lr}_bs{batch_size}_wd{weight_decay}"
                grid_histories[run_name] = history
                grid_rows.append(
                    {
                        "model": "regularized",
                        "run_name": run_name,
                        "lr": lr,
                        "batch_size": batch_size,
                        "weight_decay": weight_decay,
                        "best_val_f1": history["val_f1"].max(),
                        "best_val_accuracy": history["val_accuracy"].max(),
                        "epochs_run": len(history),
                    }
                )

    grid_df = pd.DataFrame(grid_rows).sort_values(
        ["best_val_f1", "best_val_accuracy"], ascending=[False, False]
    )
    grid_df.to_csv(output_dir / "metrics" / "grid_search_results.csv", index=False)
    for run_name, history in grid_histories.items():
        history.to_csv(output_dir / "metrics" / f"{run_name}_history.csv", index=False)

    best_grid = grid_df.iloc[0].to_dict()
    best_regularized_loaders = make_data_loaders(
        split["x_train"],
        split["y_train"],
        split["x_val"],
        split["y_val"],
        split["x_test"],
        split["y_test"],
        batch_size=int(best_grid["batch_size"]),
        seed=args.seed,
    )
    regularized = build_model("regularized", input_dim=input_dim, num_classes=num_classes)
    regularized, regularized_history = train_model(
        regularized,
        best_regularized_loaders,
        lr=float(best_grid["lr"]),
        weight_decay=float(best_grid["weight_decay"]),
        max_epochs=args.epochs,
        patience=args.patience,
        device=device,
    )
    regularized_history.to_csv(
        output_dir / "metrics" / "regularized_best_history.csv", index=False
    )
    acc, precision, recall, f1 = evaluate(
        best_regularized_loaders["val"], regularized, device
    )
    regularized_val_metrics = {
        "accuracy": acc,
        "macro_precision": precision,
        "macro_recall": recall,
        "macro_f1": f1,
    }
    save_metrics(
        regularized_val_metrics,
        output_dir / "metrics" / "regularized_val_metrics.csv",
    )

    comparison = pd.DataFrame(
        [
            {"model": "baseline", **baseline_val_metrics},
            {"model": "regularized", **regularized_val_metrics},
        ]
    ).sort_values(["macro_f1", "accuracy"], ascending=[False, False])
    comparison.to_csv(output_dir / "metrics" / "validation_comparison.csv", index=False)

    selected_model_name = comparison.iloc[0]["model"]
    if selected_model_name == "baseline":
        final_model = baseline
        final_loaders = baseline_loaders
    else:
        final_model = regularized
        final_loaders = best_regularized_loaders

    acc, precision, recall, f1 = evaluate(final_loaders["test"], final_model, device)
    test_metrics = {
        "selected_model": selected_model_name,
        "accuracy": acc,
        "macro_precision": precision,
        "macro_recall": recall,
        "macro_f1": f1,
    }
    save_metrics(test_metrics, output_dir / "metrics" / "final_test_metrics.csv")
    save_model_checkpoint(
        final_model,
        output_dir / "checkpoints" / "best_model.pth",
    )
    pd.DataFrame(
        [
            {
                "samples": int(len(raw.y)),
                "input_dim": int(input_dim),
                "num_classes": int(num_classes),
                "selected_model": selected_model_name,
                "epochs": int(args.epochs),
                "patience": int(args.patience),
                "limit": args.limit,
                "smoke": bool(args.smoke),
                **{f"best_regularized_{k}": v for k, v in best_grid.items()},
            }
        ]
    ).to_csv(output_dir / "metrics" / "experiment_summary.csv", index=False)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for data, training, and smoke-test options."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="daily+and+sports+activities/data")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--baseline-lr", type=float, default=0.001)
    parser.add_argument("--baseline-batch-size", type=int, default=128)
    parser.add_argument("--grid-lr", type=float, nargs="+", default=[0.001, 0.0005])
    parser.add_argument("--grid-batch-size", type=int, nargs="+", default=[64, 128])
    parser.add_argument("--grid-weight-decay", type=float, nargs="+", default=[1e-4, 1e-3])
    parser.add_argument("--test-size", type=float, default=950 / 9120)
    parser.add_argument("--val-size", type=float, default=0.20)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.smoke: # for smoke testing, override some args to make the run faster
        args.epochs = min(args.epochs, 2)
        args.patience = 2
        args.limit = args.limit or 760
        args.grid_lr = [0.001]
        args.grid_batch_size = [64]
        args.grid_weight_decay = [1e-4]
    return args


if __name__ == "__main__":
    run_experiment(parse_args())
