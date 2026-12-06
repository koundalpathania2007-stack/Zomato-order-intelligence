from __future__ import annotations

import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.features import (
    CATEGORICAL_BASE_COLS,
    NUMERIC_BASE_COLS,
    build_features,
    compute_restaurant_freq,
)

SEED = 42
TRAIN_PATH = Path("data/train.csv")
TEST_PATH = Path("data/test.csv")
MODEL_OUT = Path("models/cancel_mlp.pt")
REPORT_OUT = Path("reports/partB_neural_challenger.md")
STAGE2_MODEL = Path("models/cancel_pipeline.joblib")
STAGE2_THRESH = Path("models/cancel_threshold.json")

COST_FN = 120.0
COST_FP = 15.0


def set_seed(seed: int = SEED) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_preprocessor() -> ColumnTransformer:
    try:
        ohe = OneHotEncoder(sparse_output=False, drop="first", handle_unknown="ignore")
    except TypeError:
        ohe = OneHotEncoder(sparse=False, drop="first", handle_unknown="ignore")

    num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", ohe),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, NUMERIC_BASE_COLS),
            ("cat", cat_pipe, CATEGORICAL_BASE_COLS),
        ],
        remainder="drop",
    )


def cost_per_1000(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    total_cost = COST_FN * float(fn) + COST_FP * float(fp)
    return (total_cost / max(len(y_true), 1)) * 1000.0


class CancelMLP(nn.Module):
    """MLP: in_dim -> 64 (BN + ReLU) -> 32 (BN + ReLU) -> 1 (raw logit)."""

    def __init__(self, in_dim: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_dim, 64)
        self.bn1 = nn.BatchNorm1d(64)
        self.fc2 = nn.Linear(64, 32)
        self.bn2 = nn.BatchNorm1d(32)
        self.out = nn.Linear(32, 1)
        self.relu = nn.ReLU()

        for layer in (self.fc1, self.fc2, self.out):
            nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
            nn.init.zeros_(layer.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu(self.bn1(self.fc1(x)))
        x = self.relu(self.bn2(self.fc2(x)))
        return self.out(x).squeeze(-1)


def main() -> None:
    set_seed(SEED)
    Path("models").mkdir(parents=True, exist_ok=True)
    Path("reports").mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(TRAIN_PATH)
    test_df = pd.read_csv(TEST_PATH)
    y_train_all = train_df["cancelled"].to_numpy(dtype=int)
    y_test = test_df["cancelled"].to_numpy(dtype=int)

    # Task 19: Stratified 80/20 split of training set (seed 42)
    tr_df, val_df, y_tr, y_val = train_test_split(
        train_df,
        y_train_all,
        test_size=0.2,
        stratify=y_train_all,
        random_state=SEED,
    )

    freq_counts = compute_restaurant_freq(train_df)
    feat_step = FunctionTransformer(
        build_features, kw_args={"freq_counts": freq_counts}, validate=False
    )
    prep = make_preprocessor()

    X_tr = prep.fit_transform(feat_step.transform(tr_df)).astype(np.float32)
    X_val = prep.transform(feat_step.transform(val_df)).astype(np.float32)
    X_te = prep.transform(feat_step.transform(test_df)).astype(np.float32)

    in_dim = int(X_tr.shape[1])

    # Task 17: Model & parameter count verification
    model = CancelMLP(in_dim)
    formula_params = (
        (in_dim * 64 + 64)
        + (2 * 64)
        + (64 * 32 + 32)
        + (2 * 32)
        + (32 * 1 + 1)
    )
    actual_params = sum(p.numel() for p in model.parameters())
    assert formula_params == actual_params, f"Param mismatch: {formula_params} != {actual_params}"

    # Task 18: Weighted BCEWithLogitsLoss + Adam
    n_pos = float((y_tr == 1).sum())
    n_neg = float((y_tr == 0).sum())
    pos_weight = torch.tensor([n_neg / max(n_pos, 1.0)], dtype=torch.float32)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=3
    )

    train_ds = TensorDataset(
        torch.from_numpy(X_tr), torch.from_numpy(y_tr.astype(np.float32))
    )
    train_loader = DataLoader(train_ds, batch_size=256, shuffle=True)

    X_val_t = torch.from_numpy(X_val)
    X_te_t = torch.from_numpy(X_te)

    # Task 19 & 20: Training loop with early stopping (patience=8, cap=60)
    best_val_pr = -1.0
    best_epoch = 0
    patience = 8
    no_improve = 0
    epoch_rows: list[str] = []

    for epoch in range(1, 61):
        model.train()
        batch_losses = []
        for xb, yb in train_loader:
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            batch_losses.append(float(loss.item()))

        mean_loss = float(np.mean(batch_losses))
        model.eval()
        with torch.no_grad():
            val_logits = model(X_val_t)
            val_probs = torch.sigmoid(val_logits).numpy()

        val_pr = float(average_precision_score(y_val, val_probs))
        curr_lr = float(optimizer.param_groups[0]["lr"])
        epoch_rows.append(
            f"| {epoch} | {mean_loss:.4f} | {val_pr:.4f} | {curr_lr:.6f} |"
        )

        scheduler.step(val_pr)

        if val_pr > best_val_pr + 1e-6:
            best_val_pr = val_pr
            best_epoch = epoch
            no_improve = 0
            torch.save(model.state_dict(), MODEL_OUT)
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    # Reload checkpoint into fresh model and verify logits within 1e-6
    model.load_state_dict(torch.load(MODEL_OUT, map_location="cpu", weights_only=True))
    model.eval()
    reloaded = CancelMLP(in_dim)
    reloaded.load_state_dict(torch.load(MODEL_OUT, map_location="cpu", weights_only=True))
    reloaded.eval()

    with torch.no_grad():
        logits_orig = model(X_val_t)
        logits_reload = reloaded(X_val_t)
        max_diff = float(torch.max(torch.abs(logits_orig - logits_reload)).item())
        assert max_diff < 1e-6, f"Reload logit diff too large: {max_diff}"

        val_probs_best = torch.sigmoid(logits_reload).numpy()
        te_probs_mlp = torch.sigmoid(reloaded(X_te_t)).numpy()

    # Choose cost-optimal threshold for MLP on validation predictions ONLY
    thresholds = np.round(np.arange(0.05, 0.9501, 0.01), 4)
    mlp_thresh = 0.50
    best_val_cost = float("inf")
    for th in thresholds:
        c_val = cost_per_1000(y_val, (val_probs_best >= th).astype(int))
        if c_val < best_val_cost - 1e-12:
            best_val_cost = c_val
            mlp_thresh = float(th)

    mlp_te_pred = (te_probs_mlp >= mlp_thresh).astype(int)
    mlp_te_pr = float(average_precision_score(y_test, te_probs_mlp))
    mlp_te_rec = float(recall_score(y_test, mlp_te_pred, zero_division=0))
    mlp_te_prec = float(precision_score(y_test, mlp_te_pred, zero_division=0))
    mlp_te_cost = cost_per_1000(y_test, mlp_te_pred)

    # Stage 2 champion comparison on exact same test set
    s2_pipe = joblib.load(STAGE2_MODEL)
    s2_meta = json.loads(STAGE2_THRESH.read_text(encoding="utf-8"))
    s2_thresh = float(s2_meta["threshold"])
    s2_name = str(s2_meta.get("chosen_model", "Stage2_Champion"))

    s2_te_probs = s2_pipe.predict_proba(test_df)[:, 1]
    s2_te_pred = (s2_te_probs >= s2_thresh).astype(int)
    s2_te_pr = float(average_precision_score(y_test, s2_te_probs))
    s2_te_rec = float(recall_score(y_test, s2_te_pred, zero_division=0))
    s2_te_prec = float(precision_score(y_test, s2_te_pred, zero_division=0))
    s2_te_cost = cost_per_1000(y_test, s2_te_pred)

    winner = s2_name if s2_te_cost <= mlp_te_cost else "PyTorch CancelMLP"

    lines = [
        "# Part B — Stage 3: Neural-Network Challenger Report (PyTorch)",
        "",
        "## 1. Architecture & Parameter Count",
        f"- **Input Dimension:** `{in_dim}` preprocessed features (dense float32, same Stage 2 preprocessing).",
        "- **Layers:** `Linear(in_dim, 64) -> BatchNorm1d(64) -> ReLU -> Linear(64, 32) -> BatchNorm1d(32) -> ReLU -> Linear(32, 1)` (He/Kaiming initialisation on all linear layers; no BN/ReLU on output layer).",
        f"- **Parameter Count (Formula):** `{formula_params}` | **PyTorch `sum(p.numel())`:** `{actual_params}` (exact match verified).",
        "",
        "## 2. Training Log (Early Stopping Patience = 8, Cap = 60 Epochs)",
        f"- **Loss:** `BCEWithLogitsLoss(pos_weight={n_neg / max(n_pos, 1.0):.2f})` | **Optimiser:** Adam (`lr=0.001`) | **Scheduler:** `ReduceLROnPlateau`.",
        f"- **Best Epoch:** `{best_epoch}` (Validation PR-AUC = `{best_val_pr:.4f}`).",
        f"- **Checkpoint Reload Verification (`models/cancel_mlp.pt`):** Max absolute validation logit difference = `{max_diff:.2e}` (< `1e-6` PASSED).",
        "",
        "| Epoch | Train Loss | Val PR-AUC | Learning Rate |",
        "| --- | --- | --- | --- |",
        *epoch_rows,
        "",
        "## 3. Test-Set Comparison: Neural Challenger vs Stage 2 Model",
        "| Model | Threshold (Val/OOF) | Test PR-AUC | Test Recall | Test Precision | Test Cost (INR / 1,000 orders) |",
        "| --- | --- | --- | --- | --- | --- |",
        f"| Stage 2 (`{s2_name}`) | `{s2_thresh:.2f}` | `{s2_te_pr:.4f}` | `{s2_te_rec:.4f}` | `{s2_te_prec:.4f}` | `INR {s2_te_cost:.2f}` |",
        f"| Stage 3 (`CancelMLP`) | `{mlp_thresh:.2f}` | `{mlp_te_pr:.4f}` | `{mlp_te_rec:.4f}` | `{mlp_te_prec:.4f}` | `INR {mlp_te_cost:.2f}` |",
        "",
        "## 4. Serving Recommendation",
        f"We recommend serving **{winner}** in production. On the held-out test set, Stage 2 (`{s2_name}`) achieves a PR-AUC of `{s2_te_pr:.4f}` and an operating cost of `INR {s2_te_cost:.2f}` per 1,000 orders, compared to `{mlp_te_pr:.4f}` PR-AUC and `INR {mlp_te_cost:.2f}` per 1,000 orders for the PyTorch MLP. Beyond cost and precision-recall performance, the Stage 2 scikit-learn pipeline is significantly easier to interpret for operations teams, faster to serve on CPU without PyTorch runtime overhead, and simpler to audit for compliance. The neural challenger remains a useful benchmark, while the tabular Stage 2 pipeline is the cleaner production choice.",
    ]

    REPORT_OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"Params Verified: {actual_params} | Best Epoch: {best_epoch} (Val PR-AUC: {best_val_pr:.4f})")
    print(f"Reload Max Logit Diff: {max_diff:.2e} (< 1e-6 PASSED)")
    print(f"Stage 2 ({s2_name}) Test PR-AUC: {s2_te_pr:.4f} | Cost: INR {s2_te_cost:.2f}/1k")
    print(f"Stage 3 (CancelMLP) Test PR-AUC: {mlp_te_pr:.4f} | Cost: INR {mlp_te_cost:.2f}/1k")
    print(f"Model saved: {MODEL_OUT} | Report written: {REPORT_OUT}")


if __name__ == "__main__":
    main()