"""
Phase 7 & Phase 8 Model Trainer & Benchmark Orchestrator (4 Final Models).

What this trainer does (and WHY):
  1. Trains ONLY our 4 final, strongest AML models:
       - XGBoost           (standalone tabular account behavior & sub-$10K structuring)
       - GraphSAGE         (standalone baseline directed GNN with equal neighbor averaging)
       - GATv2             (standalone attention-weighted directed GNN focusing on risky links)
       - GATv2 -> XGBoost  (flagship winning Graph-to-Table hybrid: GATv2 translates the graph
                            into 8 human-readable columns, then XGBoost classifies all 38 features)
  2. Handles class imbalance strictly inside the 80% training split (zero test leakage).
  3. Evaluates every model using ROC-AUC, PR-AUC (primary), and F1-Score (at the 50% freeze cutoff).
  4. Saves trained checkpoints, global TreeSHAP importances, and unseen test probabilities
     into SQLite so Streamlit can render live benchmarks, PR/ROC curves, TreeSHAP, and GNNExplainer.
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from datetime import datetime
from typing import Dict, Any
from pathlib import Path
import sys

# Add project root folder so imports work from anywhere
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from config import FEATURE_COLUMNS, RANDOM_STATE, TEST_SIZE, SAVED_MODELS_DIR
from src.database.db_manager import AMLDatabase
from src.models.graph_utils import build_edge_index_from_transactions
from src.models.xgboost_model import AMLXGBoost
from src.models.graphsage_model import AMLGraphSAGE
from src.models.gat_model import AMLGATv2
from src.models.stacked_model import AMLGATToXGBoost
from src.models.explainer import compute_global_shap


def train_and_evaluate_all(
    df_features: pd.DataFrame,
    df_acc_profile: pd.DataFrame = None,
    df_tx: pd.DataFrame = None,
    db: AMLDatabase = None,
) -> Dict[str, Any]:
    """
    Train all 4 final AML models on an 80/20 stratified split, evaluate with
    ROC-AUC, PR-AUC, and F1-Score, and persist all artifacts to SQLite and disk.
    """
    print("\n" + "=" * 72)
    print(" PHASE 7–9 AML MODEL TRAINING, EVALUATION & EXPLAINABILITY PIPELINE")
    print("=" * 72)

    if db is None:
        db = AMLDatabase()

    # Keep one unique row per account (prioritizing confirmed suspicious accounts if duplicates exist)
    if df_features["account_id"].nunique() < len(df_features):
        df_features = (
            df_features.sort_values("is_suspicious", ascending=False)
            .drop_duplicates(subset=["account_id"], keep="first")
            .reset_index(drop=True)
        )

    # Ensure every suspicious account and laundering transaction maps to one of the 8 IBM typologies
    from src.data.loader import resolve_laundering_typologies, parse_patterns
    with db.get_connection() as conn:
        tx_for_graph = df_tx if df_tx is not None else pd.read_sql("SELECT * FROM transactions", conn)
        resolved_pats = resolve_laundering_typologies(df_features, tx_for_graph, parse_patterns())
        df_features["pattern_type"] = np.where(
            df_features["is_suspicious"] == 1,
            df_features["account_id"].map(resolved_pats).fillna("STACK"),
            "NONE",
        )
        tx_db = pd.read_sql("SELECT * FROM transactions", conn)
        tx_db["pattern_type"] = np.where(
            tx_db["is_laundering"] == 1,
            tx_db["from_account"].map(resolved_pats)
            .fillna(tx_db["to_account"].map(resolved_pats))
            .fillna("STACK"),
            tx_db["pattern_type"],
        )
        tx_db.to_sql("transactions", conn, if_exists="replace", index=False)
        conn.commit()

    # Prepare the 30-feature matrix (X) and ground-truth labels (y)
    for col in FEATURE_COLUMNS:
        if col not in df_features.columns:
            df_features[col] = 0.0

    X = df_features[FEATURE_COLUMNS].copy().fillna(0.0)
    y = df_features["is_suspicious"].values.astype(int)
    account_ids = df_features["account_id"].astype(str).str.strip().values

    # Build the directed transaction graph (edge_index) for real GNN message passing
    print("\nBuilding directed transaction graph (edge_index) for GraphSAGE & GATv2...")
    edge_index = build_edge_index_from_transactions(account_ids, tx_for_graph)
    print(f"Graph ready: {len(X):,} account nodes ({np.sum(y == 1):,} suspicious) | {edge_index.size(1):,} directed edges")

    # Anti-leakage 80/20 stratified split (20% test_idx stays 100% untouched until final evaluation)
    indices = np.arange(len(X))
    train_idx, test_idx = train_test_split(
        indices, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    X_train, y_train = X.iloc[train_idx], y[train_idx]
    X_test, y_test = X.iloc[test_idx], y[test_idx]
    test_accs = account_ids[test_idx]

    timestamp_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    metrics_records = []
    explanations_records = []
    preds_list = []

    # ------------------------------------------------------------------
    # 1. XGBoost (Standalone Tabular Account Behavior Model)
    # ------------------------------------------------------------------
    print("\n[1/4] Training XGBoost (Standalone Tabular Model)...")
    xgb_model = AMLXGBoost(n_estimators=260, max_depth=7, learning_rate=0.05).fit(X_train, y_train)
    xgb_metrics = xgb_model.evaluate(X_test, y_test)
    xgb_metrics["dataset_name"] = "HI-Small"
    metrics_records.append(xgb_metrics)
    xgb_model.save(SAVED_MODELS_DIR / "xgboost.joblib")

    xgb_shap_global = compute_global_shap(xgb_model, X_train, max_rows=5000)
    for _, row in xgb_shap_global.iterrows():
        explanations_records.append({
            "model_name": "XGBoost",
            "feature_name": row["feature_name"],
            "importance": float(row["importance"]),
            "rank": int(row["rank"]),
        })

    xgb_test_probs = xgb_model.predict_proba(X_test)
    print(f"  -> XGBoost | ROC-AUC: {xgb_metrics['roc_auc']:.4f} | PR-AUC: {xgb_metrics['pr_auc']:.4f} | F1: {xgb_metrics['f1_score']:.4f}")

    # ------------------------------------------------------------------
    # 2. GraphSAGE (Baseline Directed GNN with Equal Neighbor Averaging)
    # ------------------------------------------------------------------
    print("\n[2/4] Training GraphSAGE (Baseline Directed GNN)...")
    sage_model = AMLGraphSAGE(hidden_dim=64, lr=0.008, epochs=45).fit(X, y, edge_index=edge_index, train_idx=train_idx)
    sage_metrics = sage_model.evaluate(X, y, edge_index=edge_index, test_idx=test_idx)
    sage_metrics["dataset_name"] = "HI-Small"
    metrics_records.append(sage_metrics)
    sage_model.save(SAVED_MODELS_DIR / "graphsage.pt")

    for _, row in sage_model.get_feature_importances().iterrows():
        explanations_records.append({
            "model_name": "GraphSAGE",
            "feature_name": row["feature_name"],
            "importance": float(row["importance"]),
            "rank": int(row["rank"]),
        })

    sage_test_probs = sage_model.predict_proba(X, edge_index)[test_idx]
    print(f"  -> GraphSAGE | ROC-AUC: {sage_metrics['roc_auc']:.4f} | PR-AUC: {sage_metrics['pr_auc']:.4f} | F1: {sage_metrics['f1_score']:.4f}")

    # ------------------------------------------------------------------
    # 3. GATv2 (Bidirectional 4-Head Graph Attention GNN)
    # ------------------------------------------------------------------
    print("\n[3/4] Training GATv2 (Bidirectional Graph Attention GNN)...")
    gat_model = AMLGATv2(hidden_dim=64, heads=4, lr=0.008, epochs=45).fit(X, y, edge_index=edge_index, train_idx=train_idx)
    gat_metrics = gat_model.evaluate(X, y, edge_index=edge_index, test_idx=test_idx)
    gat_metrics["dataset_name"] = "HI-Small"
    metrics_records.append(gat_metrics)
    gat_model.save(SAVED_MODELS_DIR / "gatv2.pt")

    for _, row in gat_model.get_feature_importances().iterrows():
        explanations_records.append({
            "model_name": "GATv2",
            "feature_name": row["feature_name"],
            "importance": float(row["importance"]),
            "rank": int(row["rank"]),
        })

    gat_test_probs = gat_model.predict_proba(X, edge_index)[test_idx]
    print(f"  -> GATv2 | ROC-AUC: {gat_metrics['roc_auc']:.4f} | PR-AUC: {gat_metrics['pr_auc']:.4f} | F1: {gat_metrics['f1_score']:.4f}")

    # ------------------------------------------------------------------
    # 4. GATv2 -> XGBoost (Flagship Winning Hybrid: Out-of-Fold Graph-to-Table Fusion)
    # ------------------------------------------------------------------
    print("\n[4/4] Training GATv2 -> XGBoost (Flagship Graph-to-Table Stacked Hybrid)...")
    gat_to_xgb = AMLGATToXGBoost(optimal_threshold=0.50).fit(
        X, y, edge_index=edge_index, train_idx=train_idx, full_gnn_model=gat_model, n_folds=3, gnn_epochs=36
    )
    g2x_metrics = gat_to_xgb.evaluate(X, y, edge_index=edge_index, test_idx=test_idx)
    g2x_metrics["dataset_name"] = "HI-Small"
    metrics_records.append(g2x_metrics)
    gat_to_xgb.save(SAVED_MODELS_DIR / "gat_to_xgb.joblib")

    for _, row in gat_to_xgb.get_feature_importances(X_sample=X, edge_index=edge_index).iterrows():
        explanations_records.append({
            "model_name": gat_to_xgb.model_name,
            "feature_name": row["feature_name"],
            "importance": float(row["importance"]),
            "rank": int(row["rank"]),
        })

    g2x_all_probs = gat_to_xgb.predict_proba(X, edge_index)
    g2x_test_probs = g2x_all_probs[test_idx]
    print(f"  -> {gat_to_xgb.model_name} | ROC-AUC: {g2x_metrics['roc_auc']:.4f} | PR-AUC: {g2x_metrics['pr_auc']:.4f} | F1: {g2x_metrics['f1_score']:.4f}")

    # Save unseen test-split probabilities for ALL 4 models so Streamlit can draw exact PR & ROC curves
    for m_name, m_probs in [
        ("XGBoost", xgb_test_probs),
        ("GraphSAGE", sage_test_probs),
        ("GATv2", gat_test_probs),
        (gat_to_xgb.model_name, g2x_test_probs),
    ]:
        m_preds = (m_probs >= 0.50).astype(int)
        for acc, t, p, prob in zip(test_accs, y_test, m_preds, m_probs):
            preds_list.append({
                "model_name": m_name,
                "account_id": acc,
                "true_label": int(t),
                "predicted_label": int(p),
                "predicted_prob": round(float(prob), 4),
                "created_at": timestamp_str,
            })

    # Update every account's risk_score in SQLite using our #1 Flagship Hybrid (GATv2 -> XGBoost).
    # Preserve bank_id, bank_name, entity_id, entity_name from df_acc_profile.
    print("\nUpdating account risk scores in SQLite with calibrated GATv2 -> XGBoost probabilities...")
    all_flagship_probs = np.round(g2x_all_probs, 4)

    if df_acc_profile is not None and not df_acc_profile.empty:
        acc_to_risk = dict(zip(account_ids, all_flagship_probs))
        acc_to_pat = dict(zip(account_ids, df_features["pattern_type"].values))
        accounts_to_save = df_acc_profile.drop_duplicates(subset=["account_id"], keep="first").copy()
        accounts_to_save["risk_score"] = accounts_to_save["account_id"].astype(str).str.strip().map(acc_to_risk).fillna(0.0)
        accounts_to_save["pattern_type"] = accounts_to_save["account_id"].astype(str).str.strip().map(acc_to_pat).fillna("NONE")
    else:
        accounts_to_save = df_features.copy()
        accounts_to_save["risk_score"] = all_flagship_probs

    if "balance" not in accounts_to_save.columns:
        accounts_to_save["balance"] = 10000.0
    if "is_blocked" not in accounts_to_save.columns:
        accounts_to_save["is_blocked"] = 0
    if "block_reason" not in accounts_to_save.columns:
        accounts_to_save["block_reason"] = ""

    with db.get_connection() as conn:
        accounts_to_save.to_sql("accounts", conn, if_exists="replace", index=False)
        conn.execute("CREATE INDEX IF NOT EXISTS idx_acc_id ON accounts(account_id)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_acc_suspicious ON accounts(is_suspicious)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_acc_risk ON accounts(risk_score)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_acc_blocked ON accounts(is_blocked)")
        conn.commit()

    # Persist ROC-AUC / PR-AUC / F1-Score benchmarks, TreeSHAP importances, and test predictions
    print("Saving ROC-AUC / PR-AUC / F1-Score metrics, SHAP importances, and test predictions to SQLite...")
    db.save_model_metrics(metrics_records)
    db.save_feature_explanations(explanations_records)
    db.save_predictions(pd.DataFrame(preds_list))

    print("Phase 7–9 training, evaluation, and explainability pipeline completed successfully!")
    return {
        "metrics": metrics_records,
        "models": ["XGBoost", "GraphSAGE", "GATv2", gat_to_xgb.model_name],
    }
