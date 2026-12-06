# Part B — Stage 3: Neural-Network Challenger Report (PyTorch)

## 1. Architecture & Parameter Count
- **Input Dimension:** `32` preprocessed features (dense float32, same Stage 2 preprocessing).
- **Layers:** `Linear(in_dim, 64) -> BatchNorm1d(64) -> ReLU -> Linear(64, 32) -> BatchNorm1d(32) -> ReLU -> Linear(32, 1)` (He/Kaiming initialisation on all linear layers; no BN/ReLU on output layer).
- **Parameter Count (Formula):** `4417` | **PyTorch `sum(p.numel())`:** `4417` (exact match verified).

## 2. Training Log (Early Stopping Patience = 8, Cap = 60 Epochs)
- **Loss:** `BCEWithLogitsLoss(pos_weight=14.28)` | **Optimiser:** Adam (`lr=0.001`) | **Scheduler:** `ReduceLROnPlateau`.
- **Best Epoch:** `4` (Validation PR-AUC = `0.2962`).
- **Checkpoint Reload Verification (`models/cancel_mlp.pt`):** Max absolute validation logit difference = `0.00e+00` (< `1e-6` PASSED).

| Epoch | Train Loss | Val PR-AUC | Learning Rate |
| --- | --- | --- | --- |
| 1 | 1.4138 | 0.2023 | 0.001000 |
| 2 | 1.1545 | 0.2701 | 0.001000 |
| 3 | 1.0921 | 0.2823 | 0.001000 |
| 4 | 1.0571 | 0.2962 | 0.001000 |
| 5 | 1.0281 | 0.2913 | 0.001000 |
| 6 | 1.0119 | 0.2908 | 0.001000 |
| 7 | 0.9923 | 0.2947 | 0.001000 |
| 8 | 0.9751 | 0.2891 | 0.001000 |
| 9 | 0.9549 | 0.2907 | 0.000500 |
| 10 | 0.9481 | 0.2890 | 0.000500 |
| 11 | 0.9413 | 0.2853 | 0.000500 |
| 12 | 0.9367 | 0.2882 | 0.000500 |

## 3. Test-Set Comparison: Neural Challenger vs Stage 2 Model
| Model | Threshold (Val/OOF) | Test PR-AUC | Test Recall | Test Precision | Test Cost (INR / 1,000 orders) |
| --- | --- | --- | --- | --- | --- |
| Stage 2 (`LR_Default`) | `0.13` | `0.3390` | `0.5096` | `0.2572` | `INR 5311.45` |
| Stage 3 (`CancelMLP`) | `0.63` | `0.2604` | `0.4968` | `0.2328` | `INR 5574.83` |

## 4. Serving Recommendation
We recommend serving **LR_Default** in production. On the held-out test set, Stage 2 (`LR_Default`) achieves a PR-AUC of `0.3390` and an operating cost of `INR 5311.45` per 1,000 orders, compared to `0.2604` PR-AUC and `INR 5574.83` per 1,000 orders for the PyTorch MLP. Beyond cost and precision-recall performance, the Stage 2 scikit-learn pipeline is significantly easier to interpret for operations teams, faster to serve on CPU without PyTorch runtime overhead, and simpler to audit for compliance. The neural challenger remains a useful benchmark, while the tabular Stage 2 pipeline is the cleaner production choice.
