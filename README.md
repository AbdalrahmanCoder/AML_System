# AI-Based Anti-Money Laundering (AML) Detection & Investigation System

**Faculty of Computers and Information Systems — Egyptian Chinese University**

An end-to-end **Anti-Money Laundering (AML) Detection, Graph Neural Network Analytics, Explainable AI (XAI), and Core Banking Interception System** built on the IBM Synthetic AML dataset (`HI-Small` accounts, transactions, and laundering typologies).

---

## 🏗️ System Architecture & Core Components

| Layer / Component | Technology | Purpose | Status |
|---|---|---|---|
| **Interactive AML & Banking Dashboard** | Streamlit (`dashboard/app.py`) | Executive Overview, EDA, Core Banking & Transfers, Account Inspector, Live ML Inference, Model Benchmarks (PR & ROC Curves), and Dual-XAI Lab. | ✅ Implemented & Verified |
| **Flagship Hybrid ML & GNN Engine** | `GATv2 -> XGBoost` + `XGBoost` + `GATv2` + `GraphSAGE` | Stage-1 bidirectional 4-head `GATv2` translates the directed 2-hop transaction graph into 8 readable attention-weighted features; Stage-2 `XGBoost` (trained via leak-free 3-fold Out-of-Fold stacking) classifies all 38 features. | ✅ Implemented & Calibrated |
| **Dual Explainable AI (Phase 9)** | Exact C++ `TreeSHAP` + PyTorch `GNNExplainer` | Explains *what* triggered an alert numerically (`TreeSHAP` on account + GATv2 features) and *who/which arrows* formed the suspicious 2-hop ring (`GNNExplainer`). | ✅ Implemented & Live-Testable |
| **Core Banking & Dual-Audience Gatekeeper** | `BankingService` + SQLite | Screens live interbank transfers on 2-hop subgraphs, auto-freezes accounts at `>= 50%` risk, and emits separate **Bank Compliance Officer Alerts** and polite **Account Holder Hold Notices**. | ✅ Implemented & Verified |
| **Relational & Graph Feature Pipeline** | Pandas / NetworkX / SciPy | Extracts 30 behavioral, payment-rail, sub-$10K BSA structuring ("smurfing"), and 1-hop/2-hop neighborhood graph features. | ✅ Implemented (`feature_engineering.py`) |
| **Persistent Storage Layer** | SQLite (`aml_system.db`) | Stores 206,239 account profiles, 55,177 transactions, model metrics, unseen test predictions, TreeSHAP feature importances, and banking audit logs. | ✅ Implemented (`db_manager.py`) |

---

## 🎯 Evaluation Methodology Under Extreme Class Imbalance

In real-world financial surveillance, money laundering represents a tiny fraction of overall activity (**~3.08%** of active accounts / **~0.1%** of raw transactions):
- **Why Raw Accuracy Is Excluded:** A naive classifier predicting *Legitimate* for every account scores ~97%–99.9% accuracy while catching **zero** money launderers.
- **PR-AUC (Primary Metric):** Measures precision (avoiding false alarms) against recall (catching launderers) across all thresholds while completely ignoring True Negatives ($TN$).
- **ROC-AUC (Global Separation Metric):** Measures the probability that a randomly chosen laundering account receives a higher risk score than a legitimate account across all thresholds.
- **F1-Score (Operational Cutoff Metric):** Measures the Precision–Recall harmonic mean directly at the **50% (`0.50`) automatic account-freeze threshold**.
- **Anti-Leakage Split:** All feature scaling, Focal Loss imbalance handling, Out-of-Fold `GATv2 -> XGBoost` stacking, and PR-curve calibration happen strictly inside the **80% training split**; the **20% test split (41,248 accounts)** stays 100% untouched until final scoring.

---

## 📊 Verified Model Benchmarks (Unseen 20% Test Split)

| Rank | Model Name | Architecture | ROC-AUC | PR-AUC (Primary) | F1-Score (50% Cutoff) |
|:---:|---|---|---:|---:|---:|
| **#1** | 🏆 **`GATv2 -> XGBoost`** | **Flagship Graph-to-Table Stacked Hybrid (30 Tabular + 8 GATv2 Attention Features)** | **0.9952** | **0.9006** | **0.7892** |
| #2 | ⚡ **`XGBoost`** | Standalone Tabular Behavior & Sub-$10K Structuring Model | 0.9942 | 0.8824 | 0.7686 |
| #3 | 🎯 **`GATv2`** | Standalone Bidirectional 4-Head Graph Attention GNN | 0.9891 | 0.8137 | 0.7119 |
| #4 | 🕸️ **`GraphSAGE`** | Standalone Baseline Directed GNN (Equal Neighbor Mean Aggregation) | 0.9887 | 0.8039 | 0.7036 |

---

## 🧠 Explainable AI (XAI) & Dual-Audience Compliance Alerts

1. **Exact `TreeSHAP` (Account & GATv2 Features):**
   - Runs in ~2 milliseconds via XGBoost's built-in TreeSHAP (`pred_contribs=True`).
   - Because `GATv2` translates the graph into 8 clear human-named columns (e.g., *GATv2 2-Hop Network Risk Score*, *GATv2 Highest Connected Neighbor Risk*, *GATv2 Attention-Weighted Neighbor ACH Activity*), `TreeSHAP` explains both tabular and graph evidence in plain English.
2. **Real `GNNExplainer` (Suspicious 2-Hop Network Paths):**
   - Optimizes learnable edge and feature masks over an account's 2-hop local transaction subgraph on `GATv2` or `GraphSAGE` to highlight the exact suspicious counterparties and directed transfer arrows.
3. **Core Banking Auto-Freeze & Dual Alerts (`>= 50%` Cutoff):**
   - **Bank / Compliance Officer Alert:** Full risk breakdown across all 4 models, factual forensic red flags, instant `TreeSHAP` drivers, live `GNNExplainer` subgraph trigger, and a governance reminder that AI explanations are decision-support tools (not legal proof).
   - **Account Holder Notice:** Polite, non-accusatory temporary security verification hold notice (preventing "tipping off").
   - **Persistent State & One-Click Reset:** Account freezes (`is_blocked = 1`), balances, and audit logs persist in SQLite until manually cleared in the **Account & Compliance Desk** or reset via **🔄 Reset Demo**.

---

## 📁 Project Structure

```text
AML_System/
├── run.bat                                    # One-click Windows setup (.venv + requirements) & dashboard launcher
├── config.py                                  # Portable paths, 30 base features + 8 GATv2 feature XAI metadata
├── aml_system.db                              # Pre-populated SQLite database (206,239 accounts, transactions & metrics)
├── requirements.txt                           # Python package dependencies
├── saved_models/                              # Trained model checkpoints (4 final models)
│   ├── README.md                              # Plain-English guide to every saved model checkpoint
│   ├── gat_to_xgb.joblib                      # Flagship GATv2 -> XGBoost stacked hybrid (#1)
│   ├── xgboost.joblib                         # Standalone PR-AUC calibrated XGBoost classifier
│   ├── gatv2.pt                               # Bidirectional 4-head GATv2 PyTorch checkpoint
│   └── graphsage.pt                           # Baseline directed GraphSAGE PyTorch checkpoint
├── dashboard/
│   └── app.py                                 # Streamlit 8-page AML surveillance, Core Banking & Dual-XAI dashboard
├── notebooks/
│   └── 01_exploratory_data_analysis.ipynb     # Interactive Jupyter Notebook for Exploratory Data Analysis
├── scripts/
│   └── run_pipeline.py                        # End-to-end data ingestion, feature engineering & 4-model training pipeline
└── src/
    ├── banking/
    │   └── banking_service.py                 # Core Banking ledger, real-time AML gatekeeper & Dual-Audience Alerts
    ├── data/
    │   └── loader.py                          # Dataset loader & IBM laundering typology parser
    ├── database/
    │   └── db_manager.py                      # SQLite database manager, auto-migration & Reset Demo handler
    ├── features/
    │   └── feature_engineering.py             # Account flow, BSA structuring & multi-hop graph feature extraction
    └── models/
        ├── graph_utils.py                     # Directed edge_index builder, 2-hop ego-subgraph extractor & segment_softmax
        ├── xgboost_model.py                   # PR-AUC calibrated XGBoost with built-in exact TreeSHAP
        ├── graphsage_model.py                 # 2-layer directed GraphSAGE with Focal Loss & GNNExplainer mask support
        ├── gat_model.py                       # 2-layer bidirectional 4-head GATv2 with dynamic attention & mask support
        ├── stacked_model.py                   # Out-of-Fold Graph-to-Table GATv2 -> XGBoost flagship hybrid
        ├── explainer.py                       # Phase 9 Dual XAI engine (TreeSHAP charts + GNNExplainer subgraphs)
        └── trainer.py                         # Leak-free 80/20 training, evaluation & SQLite persistence orchestrator
```

---

## 🚀 Quick Start (Setting Up on Any Computer)

### Option A: One-Click Windows Launcher (`run.bat`)
Double-click **`run.bat`** (or run `.\run.bat` in PowerShell / Command Prompt). It will automatically:
1. Create a local virtual environment (`.venv`) if one does not exist.
2. Install all packages from `requirements.txt`.
3. Launch the Streamlit dashboard at **http://localhost:8501**.

### Option B: Manual Virtual Environment Setup (`.venv`)
```powershell
# 1. Create a local virtual environment
python -m venv .venv

# 2. Activate the virtual environment
# On Windows:
.venv\Scripts\activate
# On macOS / Linux:
# source .venv/bin/activate

# 3. Install required dependencies
pip install -r requirements.txt

# 4. Launch the Streamlit Dashboard
python -m streamlit run dashboard/app.py
```

### (Optional) Re-run the Full Data & Training Pipeline
If the raw IBM HI-Small CSV files (`HI-Small_accounts.csv`, `HI-Small_Trans.csv`, `New Text Document.txt`) are placed in `Data_Backup/` or `data/`:
```powershell
python scripts/run_pipeline.py --sample-size 250000
```

---

## 👥 Contributors

- **[@AbdalrahmanCoder](https://github.com/AbdalrahmanCoder)** — Project Lead & Developer
- **[@yousefgm1](https://github.com/yousefgm1)** — Contributor (Model Optimization, Evaluation & Testing)
