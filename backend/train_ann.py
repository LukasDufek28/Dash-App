import os
import uuid
import time
from datetime import datetime
from typing import Tuple, List, Dict, Any, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.utils.tensorboard import SummaryWriter
from urllib.parse import urlparse

# -----------------------------
# Utilities
# -----------------------------

def set_seed(seed: int = 42) -> None:
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# -----------------------------
# Data loading and splitting
# -----------------------------

def _to_raw_github(url: str) -> str:
    """Convert GitHub blob URL to raw URL if needed."""
    if "github.com" in url and "/blob/" in url:
        try:
            prefix, blob_part = url.split("github.com/", 1)
            # blob_part: user/repo/blob/branch/path/to/file
            parts = blob_part.split("/")
            user, repo, _blob, branch = parts[:4]
            path = "/".join(parts[4:])
            return f"https://raw.githubusercontent.com/{user}/{repo}/{branch}/{path}"
        except Exception:
            return url
    return url


def load_csv_from_url(url: str, target_col: str) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """
    Load CSV from a URL.
    - If URL is a GitHub file page (with /blob/), convert to raw URL.
    - Use only numeric feature columns; non-numeric features are ignored.
    - Target column: if non-numeric, factorize to integer codes.
    Returns (X, y, feature_names[numeric-only]).
    """
    adj_url = _to_raw_github(url)
    try:
        df = pd.read_csv(adj_url)
    except Exception as e:
        raise RuntimeError(f"Failed to read CSV from URL '{url}'. Try a direct/raw CSV link. Original error: {e}")

    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found. Available columns: {list(df.columns)}")

    # Separate features/target
    features_df = df.drop(columns=[target_col])
    # Keep only numeric features
    num_features_df = features_df.select_dtypes(include=[np.number]).astype(np.float32)
    feature_cols = list(num_features_df.columns)
    if len(feature_cols) == 0:
        raise ValueError("No numeric feature columns found. Provide a dataset with numeric features or extend preprocessing.")

    # Target handling
    y_series = df[target_col]
    if pd.api.types.is_numeric_dtype(y_series):
        y = y_series.astype(np.int64).values
    else:
        codes, uniques = pd.factorize(y_series, sort=True)
        y = codes.astype(np.int64)

    X = num_features_df.values
    return X, y, feature_cols


def _sanitize_name(name: str) -> str:
    s = name.strip().lower().replace(" ", "-")
    allowed = [c for c in s if (c.isalnum() or c in ("-", "_"))]
    return "".join(allowed) or "data"


def dataset_name_from_url(url: str) -> str:
    """Derive a dataset name from the URL's filename (without extension)."""
    parsed = urlparse(url)
    path = parsed.path or ""
    base = os.path.basename(path.rstrip("/"))
    if not base:
        return "data"
    stem, _ext = os.path.splitext(base)
    return _sanitize_name(stem or base)


def split_fixed_test_then_train_val(
    n: int,
    test_frac: float = 0.15,
    val_frac_total: float = 0.15,
    seed_test: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng_test = np.random.default_rng(seed_test)
    perm = rng_test.permutation(n)
    n_test = int(round(test_frac * n))
    test_idx = perm[:n_test]
    rest_idx = perm[n_test:]

    rng_tv = np.random.default_rng()
    rest_perm = rng_tv.permutation(len(rest_idx))
    rest_shuffled = rest_idx[rest_perm]

    n_val = int(round(val_frac_total * n))
    val_idx = rest_shuffled[:n_val]
    train_idx = rest_shuffled[n_val:]
    return train_idx, val_idx, test_idx


class NumpyDataset(Dataset):
    def __init__(self, X_np: np.ndarray, y_np: np.ndarray):
        self.X = torch.from_numpy(X_np)
        self.y = torch.from_numpy(y_np)

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, i: int):
        return self.X[i], self.y[i]


def make_loaders_from_indices(
    X: np.ndarray,
    y: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    batch_train: int = 32,
    batch_eval: int = 128,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    X_train, y_train = X[train_idx], y[train_idx]
    X_val,   y_val   = X[val_idx],   y[val_idx]
    X_test,  y_test  = X[test_idx],  y[test_idx]

    if batch_train <= 0 or batch_eval <= 0:
        raise ValueError("Batch sizes must be > 0")

    train_loader = DataLoader(NumpyDataset(X_train, y_train), batch_size=batch_train, shuffle=True)
    val_loader   = DataLoader(NumpyDataset(X_val,   y_val),   batch_size=batch_eval,  shuffle=False)
    test_loader  = DataLoader(NumpyDataset(X_test,  y_test),  batch_size=batch_eval,  shuffle=False)
    return train_loader, val_loader, test_loader


# -----------------------------
# Model
# -----------------------------

class SimpleMLP(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 64, out_dim: int = 2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# -----------------------------
# Training / Evaluation
# -----------------------------

@torch.no_grad()
def accuracy_from_logits(logits: torch.Tensor, y_true: torch.Tensor) -> float:
    preds = logits.argmax(dim=1)
    return (preds == y_true).float().mean().item()


def train_one_epoch(model: nn.Module, loader: DataLoader, optimizer: optim.Optimizer, criterion, device: torch.device) -> float:
    model.train()
    total_loss, total_items = 0.0, 0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        optimizer.zero_grad()
        logits = model(xb)
        loss = criterion(logits, yb)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * yb.size(0)
        total_items += yb.size(0)
    return total_loss / max(1, total_items)


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, criterion, device: torch.device, *, writer: Optional[SummaryWriter] = None, tag_prefix: Optional[str] = None, step: Optional[int] = None) -> Tuple[float, float]:
    model.eval()
    total_loss, total_acc_sum, total_items = 0.0, 0.0, 0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        logits = model(xb)
        loss = criterion(logits, yb)
        acc  = accuracy_from_logits(logits, yb)
        total_loss    += loss.item() * yb.size(0)
        total_acc_sum += acc * yb.size(0)
        total_items   += yb.size(0)

    avg_loss = total_loss / max(1, total_items)
    avg_acc  = total_acc_sum / max(1, total_items)

    if writer is not None and tag_prefix is not None and step is not None:
        writer.add_scalar(f"{tag_prefix}/loss",     avg_loss, step)
        writer.add_scalar(f"{tag_prefix}/accuracy", avg_acc,  step)

    return avg_loss, avg_acc


def validate_one_epoch(model, loader, criterion, device, writer, epoch):
    return evaluate(model, loader, criterion, device, writer=writer, tag_prefix="val", step=epoch)


def test_once(model, loader, criterion, device, writer, step):
    return evaluate(model, loader, criterion, device, writer=writer, tag_prefix="test", step=(step + 10))


def add_tb_custom_layout(writer: SummaryWriter) -> None:
    layout = {
        "Compare": {
            "loss": ["Multiline", ["train/loss", "val/loss", "test/loss"]],
            "accuracy": ["Multiline", ["val/accuracy", "test/accuracy"]],
        },
    }
    writer.add_custom_scalars(layout)


def detect_device_str(device: torch.device) -> str:
    if device.type == "cuda":
        try:
            name = torch.cuda.get_device_name(device.index or 0)
        except Exception:
            name = "CUDA"
        return f"cuda:{device.index or 0} ({name})"
    return "cpu"


def log_hparams(writer: SummaryWriter, *, device: torch.device, epochs: int, lr: float, batch_train: int, batch_eval: int, seed_test: int, model: nn.Module, num_features: int, num_classes: int, test_acc: float, test_loss: float, runtime_sec: float) -> None:
    hparams = {
        "device":        detect_device_str(device),
        "epochs":        int(epochs),
        "lr":            float(lr),
        "batch_train":   int(batch_train),
        "batch_eval":    int(batch_eval),
        "seed_test":     int(seed_test),
        "model":         model.__class__.__name__,
        "num_features":  int(num_features),
        "num_classes":   int(num_classes),
        "torch_version": torch.__version__,
    }
    metrics = {
        "accuracy":    float(test_acc),
        "loss":        float(test_loss),
        "runtime_sec": float(runtime_sec),
    }
    writer.add_hparams(hparams, metrics, run_name=".")


def train_loop(model: nn.Module, train_loader: DataLoader, val_loader: DataLoader, test_loader: DataLoader, *, epochs: int, lr: float, log_dir: str, device: torch.device) -> Dict[str, Any]:
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    writer = SummaryWriter(log_dir=log_dir)
    t0 = time.perf_counter()

    for epoch in range(1, epochs + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
        writer.add_scalar("train/loss", train_loss, epoch)
        val_loss, val_acc = validate_one_epoch(model, val_loader, criterion, device, writer, epoch)

    test_loss, test_acc = test_once(model, test_loader, criterion, device, writer, step=max(1, epochs))
    add_tb_custom_layout(writer)

    dur_sec = time.perf_counter() - t0
    writer.add_scalar("runtime/seconds", dur_sec, max(1, epochs))
    writer.add_scalar("runtime/minutes", dur_sec / 60.0, max(1, epochs))
    writer.add_scalar("runtime/hours",   dur_sec / 3600.0, max(1, epochs))

    writer.flush()
    writer.close()

    return {
        "val_loss": float(val_loss) if epochs > 0 else None,
        "val_acc": float(val_acc) if epochs > 0 else None,
        "test_loss": float(test_loss),
        "test_acc": float(test_acc),
        "runtime_sec": float(dur_sec),
    }


def train_and_log(
    *,
    data_url: str = "https://raw.githubusercontent.com/JayantGoel001/Heart-Disease-Classification/master/heart.csv",
    target_col: str = "target",
    seed_test: int = 2025,
    epochs: int = 20,
    lr: float = 1e-3,
    batch_train: int = 32,
    batch_eval: int = 128,
    log_dir_base: Optional[str] = None,
    set_global_seed: Optional[int] = 42,
) -> Dict[str, Any]:
    if set_global_seed is not None:
        set_seed(set_global_seed)

    device = get_device()
    X, y, feature_names = load_csv_from_url(data_url, target_col)
    n = len(X)

    train_idx, val_idx, test_idx = split_fixed_test_then_train_val(
        n=n, test_frac=0.15, val_frac_total=0.15, seed_test=seed_test
    )

    train_loader, val_loader, test_loader = make_loaders_from_indices(
        X, y, train_idx, val_idx, test_idx, batch_train=batch_train, batch_eval=batch_eval
    )

    num_features = X.shape[1]
    num_classes = int(np.unique(y).size)
    model = SimpleMLP(in_dim=num_features, hidden=64, out_dim=num_classes).to(device)

    run_id = datetime.now().strftime("%Y%m%d-%H%M%S") + "_" + uuid.uuid4().hex[:4]
    base_dir = log_dir_base or os.path.join("runs", dataset_name_from_url(data_url))
    os.makedirs(base_dir, exist_ok=True)
    log_dir = os.path.join(base_dir, run_id)
    os.makedirs(log_dir, exist_ok=True)

    metrics = train_loop(
        model,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        epochs=epochs,
        lr=lr,
        log_dir=log_dir,
        device=device,
    )

    # Write HParams after the run into the same log dir (new writer)
    writer = SummaryWriter(log_dir=log_dir)
    log_hparams(
        writer,
        device=device,
        epochs=epochs,
        lr=lr,
        batch_train=batch_train,
        batch_eval=batch_eval,
        seed_test=seed_test,
        model=model,
        num_features=num_features,
        num_classes=num_classes,
        test_acc=metrics["test_acc"],
        test_loss=metrics["test_loss"],
        runtime_sec=metrics["runtime_sec"],
    )
    writer.flush()
    writer.close()

    return {
        "log_dir": log_dir,
        "base_dir": base_dir,
        "num_features": int(num_features),
        "num_classes": int(num_classes),
        "device": detect_device_str(device),
        **metrics,
    }


# Convenience helpers for UI

def list_runs(base_dir: str = "runs/heart") -> List[str]:
    if not os.path.isdir(base_dir):
        return []
    # Return sorted newest first
    runs = [os.path.join(base_dir, d) for d in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, d))]
    return sorted(runs, reverse=True)
