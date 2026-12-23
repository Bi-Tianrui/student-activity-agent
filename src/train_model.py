#!/usr/bin/env python3
"""Train the daytime-state MLP and write metrics."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import (  # noqa: E402
    CLASS_NAMES,
    FEATURE_COLUMNS,
    FEATURE_LABELS_ZH,
    LABEL_COLUMN,
    MODEL_DIR,
    PROCESSED_DIR,
    RESULT_DIR,
    SEED,
)
from src.model import DaytimeMLP  # noqa: E402


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_split(name: str) -> tuple[np.ndarray, np.ndarray]:
    df = pd.read_csv(PROCESSED_DIR / f"{name}.csv")
    x = df[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    y = df[LABEL_COLUMN].to_numpy(dtype=np.int64)
    return x, y


def make_loader(x: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool) -> DataLoader:
    dataset = TensorDataset(torch.from_numpy(np.array(x, copy=True)), torch.from_numpy(np.array(y, copy=True)))
    generator = torch.Generator().manual_seed(SEED)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, generator=generator)


def evaluate(model: nn.Module, x: np.ndarray, y: np.ndarray) -> dict:
    model.eval()
    with torch.no_grad():
        logits = model(torch.from_numpy(x))
        pred = logits.argmax(dim=1).cpu().numpy()
    return summarize(y, pred)


def summarize(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    report = classification_report(
        y_true,
        y_pred,
        labels=[0, 1, 2, 3],
        target_names=[CLASS_NAMES[i] for i in range(4)],
        output_dict=True,
        zero_division=0,
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1, 2, 3]).tolist(),
        "within_one_accuracy": float(np.mean(np.abs(y_pred - y_true) <= 1)),
        "classification_report": report,
        "predictions": y_pred.tolist(),
    }


def plot_confusion(cm: list[list[int]], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.6, 4.8))
    matrix = np.array(cm)
    image = ax.imshow(matrix, cmap="Blues")
    ax.set_xticks(range(4), [str(i) for i in range(4)])
    ax.set_yticks(range(4), [str(i) for i in range(4)])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Daytime dysfunction confusion matrix")
    for i in range(4):
        for j in range(4):
            ax.text(j, i, str(matrix[i, j]), ha="center", va="center")
    fig.colorbar(image, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_curves(history: dict, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    ax.plot(history["train_loss"], label="train loss")
    ax.plot(history["val_loss"], label="val loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Training curves")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def save_predictions(model: nn.Module, x: np.ndarray, x_scaled: np.ndarray, y: np.ndarray, path: Path) -> None:
    model.eval()
    with torch.no_grad():
        probs = torch.softmax(model(torch.from_numpy(x_scaled)), dim=1).numpy()
    pred = probs.argmax(axis=1)
    table = pd.DataFrame({"编号": np.arange(1, len(y) + 1), "实际档位": y, "预测档位": pred, "偏差(预测-实际)": pred - y})
    for i in range(4):
        table[f"第{i}档概率"] = probs[:, i].round(3)
    for j, col in enumerate(FEATURE_COLUMNS):
        table[FEATURE_LABELS_ZH[col]] = x[:, j].astype(float).round(2)
    table.to_csv(path, index=False, encoding="utf-8-sig")


def main() -> None:
    set_seed(SEED)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    x_train, y_train = load_split("train")
    x_val, y_val = load_split("val")
    x_test, y_test = load_split("test")

    scaler = StandardScaler()
    x_train_s = scaler.fit_transform(x_train).astype(np.float32)
    x_val_s = scaler.transform(x_val).astype(np.float32)
    x_test_s = scaler.transform(x_test).astype(np.float32)

    model = DaytimeMLP(n_features=len(FEATURE_COLUMNS), n_classes=4)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)

    train_loader = make_loader(x_train_s, y_train, batch_size=64, shuffle=True)
    history = {"train_loss": [], "val_loss": []}
    best_state = None
    best_val_f1 = -1.0
    best_val_loss = float("inf")
    patience = 30
    stale = 0
    max_epochs = 250

    for epoch in range(1, max_epochs + 1):
        model.train()
        running = 0.0
        n_seen = 0
        for xb, yb in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            running += float(loss.item()) * len(xb)
            n_seen += len(xb)
        train_loss = running / max(n_seen, 1)

        model.eval()
        with torch.no_grad():
            val_logits = model(torch.from_numpy(np.array(x_val_s, copy=True)))
            val_loss = float(criterion(val_logits, torch.from_numpy(np.array(y_val, copy=True))).item())
            val_pred = val_logits.argmax(dim=1).cpu().numpy()
        val_f1 = float(f1_score(y_val, val_pred, average="macro"))
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history.setdefault("val_macro_f1", []).append(val_f1)

        if val_f1 > best_val_f1 + 1e-4:
            best_val_f1 = val_f1
            best_val_loss = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
        if epoch == 1 or epoch % 20 == 0:
            print(f"epoch {epoch:03d} train_loss={train_loss:.4f} val_loss={val_loss:.4f}")
        if stale >= patience:
            print(f"early stop at epoch {epoch}")
            break

    if best_state is None:
        raise RuntimeError("training produced no checkpoint")
    model.load_state_dict(best_state)

    majority = int(pd.Series(y_train).mode().iloc[0])
    majority_pred = np.full_like(y_test, majority)
    logreg = LogisticRegression(max_iter=1000, random_state=SEED)
    logreg.fit(x_train_s, y_train)

    mlp_metrics = evaluate(model, x_test_s, y_test)
    metrics = {
        "seed": SEED,
        "n_train": int(len(y_train)),
        "n_val": int(len(y_val)),
        "n_test": int(len(y_test)),
        "best_val_macro_f1": best_val_f1,
        "best_val_loss": best_val_loss,
        "epochs_ran": len(history["train_loss"]),
        "mlp_test": {k: v for k, v in mlp_metrics.items() if k != "predictions"},
        "majority_baseline": summarize(y_test, majority_pred),
        "logistic_baseline": summarize(y_test, logreg.predict(x_test_s)),
    }
    metrics["majority_baseline"].pop("predictions", None)
    metrics["logistic_baseline"].pop("predictions", None)

    torch.save(
        {
            "state_dict": model.state_dict(),
            "n_features": len(FEATURE_COLUMNS),
            "n_classes": 4,
            "feature_columns": FEATURE_COLUMNS,
        },
        MODEL_DIR / "daytime_mlp.pt",
    )
    scaler_payload = {
        "mean": scaler.mean_.tolist(),
        "scale": scaler.scale_.tolist(),
        "feature_columns": FEATURE_COLUMNS,
    }
    (MODEL_DIR / "scaler.json").write_text(
        json.dumps(scaler_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (RESULT_DIR / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (RESULT_DIR / "history.json").write_text(
        json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    save_predictions(model, x_test, x_test_s, y_test, RESULT_DIR / "test_predictions.csv")
    plot_confusion(mlp_metrics["confusion_matrix"], RESULT_DIR / "confusion_matrix.png")
    plot_curves(history, RESULT_DIR / "training_curve.png")

    print("MLP test accuracy:", round(metrics["mlp_test"]["accuracy"], 4))
    print("MLP test macro F1:", round(metrics["mlp_test"]["macro_f1"], 4))
    print("MLP within-one accuracy:", round(metrics["mlp_test"]["within_one_accuracy"], 4))
    print("Majority accuracy:", round(metrics["majority_baseline"]["accuracy"], 4))
    print("Logistic accuracy:", round(metrics["logistic_baseline"]["accuracy"], 4))
    print(f"saved model to {MODEL_DIR / 'daytime_mlp.pt'}")


if __name__ == "__main__":
    main()
