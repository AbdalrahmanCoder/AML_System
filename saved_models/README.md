# Saved Model Files (`saved_models/`)

This folder holds our **4 active AML model checkpoints** (3 standalone models + our #1 winning hybrid model):

1. **`xgboost.joblib`** — Standalone tabular **XGBoost** classifier (`n_estimators=260`, `max_depth=7`, `eval_metric="aucpr"`) with built-in exact C++ `TreeSHAP` support and PR-curve calibration aligned to the 50% auto-freeze cutoff.
2. **`graphsage.pt`** — Baseline 2-layer directed **GraphSAGE** neural network (`hidden_dim=64`, separate incoming & outgoing mean neighbor aggregation, trained with Focal Loss strictly on `train_idx`).
3. **`gatv2.pt`** — Bidirectional 2-layer 4-head **GATv2** Graph Attention Network (`hidden_dim=64`, `heads=4`, dynamic edge attention over incoming & outgoing transfers, trained with Focal Loss strictly on `train_idx`).
4. **`gat_to_xgb.joblib`** — **Flagship Winning Hybrid: `GATv2 -> XGBoost`** (Graph-to-Table Stacked Fusion). Stage 1 (`GATv2`) translates each account's directed 2-hop transaction graph into 8 human-readable attention-weighted numeric columns, and Stage 2 (`XGBoost`, trained via 3-fold Out-of-Fold stacking with zero test leakage) classifies the combined 38 features. Highest across **PR-AUC (`0.9006`)**, **ROC-AUC (`0.9952`)**, and **F1-Score (`0.7892`)**.
