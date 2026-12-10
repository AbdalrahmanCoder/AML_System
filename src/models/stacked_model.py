"""
Flagship Winning Hybrid Model: GATv2 -> XGBoost (Graph-to-Table Stacked Fusion).

How it works in plain English (and WHY it won #1 across PR-AUC, ROC-AUC, and F1-Score):
  - Stage 1 (GATv2 Graph Translator):
      GATv2 reads each account's directed 2-hop transaction graph using 4 attention heads
      and translates the network into 8 clear, human-readable numeric columns
      (2-hop network risk, peak partner attention, attention-weighted neighbor smurfing/ACH/outflow,
      highest connected neighbor risk, incoming sender risk, and outgoing receiver risk).
  - Stage 2 (XGBoost Decision Trees):
      XGBoost trains on [30 account features + 8 GATv2 graph columns]. Unlike simple score averaging,
      XGBoost's trees learn WHEN to trust GATv2's graph signals (connected rings) and WHEN to rely
      on single-account numeric rules (isolated transfers).
  - Anti-Leakage Out-of-Fold Training:
      Inside the 80% training split, 3-fold StratifiedKFold ensures GATv2 always generates graph
      features on training accounts it did NOT memorize. The 20% test split stays 100% untouched.
  - Full Human-Readable Explainability:
      Because the 8 translated columns have clear names (not opaque hidden neuron IDs),
      TreeSHAP explains both account behavior and GATv2's graph evidence in plain English!
"""
from pathlib import Path
from typing import Dict, Any, Optional, List
import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score
import sys

# Add project root folder so imports work from anywhere
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from config import SAVED_MODELS_DIR, RANDOM_STATE
from src.models.xgboost_model import AMLXGBoost
from src.models.gat_model import AMLGATv2, BidirectionalGATv2Net


# 8 clear, human-readable graph columns translated by GATv2 for XGBoost
GAT_TRANSLATED_COLS = [
    "gat_network_risk",
    "gat_peak_attention",
    "gat_attn_smurf_avg",
    "gat_attn_ach_avg",
    "gat_attn_outflow_avg",
    "gat_neighbor_risk_max",
    "gat_in_neighbor_risk",
    "gat_out_neighbor_risk",
]


def _scatter_weighted_mean(
    values: np.ndarray,
    weights: np.ndarray,
    dst_idx: np.ndarray,
    num_nodes: int,
) -> np.ndarray:
    """Fast pure-NumPy weighted average grouped by destination node index."""
    num = np.zeros(num_nodes, dtype=np.float64)
    den = np.zeros(num_nodes, dtype=np.float64)
    np.add.at(num, dst_idx, values * weights)
    np.add.at(den, dst_idx, weights)
    return np.where(den > 1e-9, num / np.maximum(den, 1e-9), 0.0)


def _scatter_max(values: np.ndarray, dst_idx: np.ndarray, num_nodes: int) -> np.ndarray:
    """Fast pure-NumPy per-node maximum over connected neighbor values."""
    out = np.zeros(num_nodes, dtype=np.float64)
    if len(dst_idx) > 0:
        np.maximum.at(out, dst_idx, values)
    return out


def translate_graph_with_gat(
    gat_model: AMLGATv2,
    X_df: pd.DataFrame,
    edge_index: Optional[torch.Tensor] = None,
    node_probs_override: Optional[np.ndarray] = None,
    edge_attn_override: Optional[np.ndarray] = None,
) -> pd.DataFrame:
    """
    Use GATv2 to translate a directed transaction graph into 8 clear, attention-weighted
    numeric columns appended directly to X_df for XGBoost.

    Works identically on:
      - The full 206,239-account graph during training/testing, AND
      - A compact 45-node local 2-hop ego-subgraph during live Streamlit inference!
    """
    n_nodes = len(X_df)
    X_aug = X_df.copy().reset_index(drop=True)

    # 1. Get each node's 2-hop GATv2 network risk probability
    if node_probs_override is not None:
        node_probs = np.asarray(node_probs_override, dtype=np.float64)
    else:
        node_probs = np.asarray(gat_model.predict_proba(X_aug, edge_index), dtype=np.float64)

    has_edges = edge_index is not None and edge_index.numel() > 0
    if has_edges:
        src = edge_index[0].detach().cpu().numpy().astype(np.int64)
        dst = edge_index[1].detach().cpu().numpy().astype(np.int64)
        both_src = np.concatenate([src, dst])
        both_dst = np.concatenate([dst, src])

        # Extract GATv2's learned attention weight for every directed transfer arrow
        if edge_attn_override is not None:
            attn = np.asarray(edge_attn_override, dtype=np.float64)
        else:
            gat_model.model.eval()
            with torch.no_grad():
                x_t = gat_model._to_norm_tensor(X_aug)
                attn = gat_model.model.get_edge_attention(x_t, edge_index).detach().cpu().numpy().astype(np.float64)
        attn = np.clip(attn, 1e-4, 1.0)
        both_attn = np.concatenate([attn, attn])
    else:
        src = dst = both_src = both_dst = np.empty(0, dtype=np.int64)
        attn = both_attn = np.empty(0, dtype=np.float64)

    smurf_arr = X_aug["smurfing_tx_count"].values.astype(np.float64) if "smurfing_tx_count" in X_aug else np.zeros(n_nodes)
    ach_arr = X_aug["ach_tx_count"].values.astype(np.float64) if "ach_tx_count" in X_aug else np.zeros(n_nodes)
    tx_out_arr = X_aug["total_tx_out"].values.astype(np.float64) if "total_tx_out" in X_aug else np.zeros(n_nodes)

    X_aug["gat_network_risk"] = node_probs
    X_aug["gat_peak_attention"] = _scatter_max(both_attn, both_dst, n_nodes) if has_edges else 0.0
    X_aug["gat_attn_smurf_avg"] = _scatter_weighted_mean(smurf_arr[both_src], both_attn, both_dst, n_nodes) if has_edges else 0.0
    X_aug["gat_attn_ach_avg"] = _scatter_weighted_mean(ach_arr[both_src], both_attn, both_dst, n_nodes) if has_edges else 0.0
    X_aug["gat_attn_outflow_avg"] = _scatter_weighted_mean(tx_out_arr[both_src], both_attn, both_dst, n_nodes) if has_edges else 0.0
    X_aug["gat_neighbor_risk_max"] = _scatter_max(node_probs[both_src], both_dst, n_nodes) if has_edges else 0.0
    X_aug["gat_in_neighbor_risk"] = _scatter_weighted_mean(node_probs[src], attn, dst, n_nodes) if has_edges else 0.0
    X_aug["gat_out_neighbor_risk"] = _scatter_weighted_mean(node_probs[dst], attn, src, n_nodes) if has_edges else 0.0
    return X_aug


class AMLGATToXGBoost:
    """
    Flagship Hybrid AML Model: GATv2 -> XGBoost (Graph-to-Table Stacked Fusion).

    Decision rule matching our banking system:
      - Risk score < 50%  -> Legitimate (transfer settles normally)
      - Risk score >= 50% -> Suspicious (account frozen automatically + dual alerts + TreeSHAP/GNNExplainer)
    """

    MODEL_NAME = "GATv2 -> XGBoost"

    def __init__(self, optimal_threshold: float = 0.50):
        self.model_name = self.MODEL_NAME
        self.gnn_kind = "gat"
        self.optimal_threshold = optimal_threshold
        self.gnn_model: Optional[AMLGATv2] = None
        self.xgb_model: Optional[AMLXGBoost] = None
        self.base_feature_names: List[str] = []
        self.full_feature_names: List[str] = []

    def fit(
        self,
        X_all: pd.DataFrame,
        y_all: np.ndarray,
        edge_index: Optional[torch.Tensor],
        train_idx: np.ndarray,
        full_gnn_model: AMLGATv2,
        n_folds: int = 3,
        gnn_epochs: int = 36,
    ):
        """
        Train GATv2 -> XGBoost strictly inside `train_idx` using 3-fold Out-of-Fold
        stacking (zero test leakage) so XGBoost sees unbiased GATv2 features.
        """
        self.base_feature_names = list(X_all.columns)
        self.gnn_model = full_gnn_model

        # Step 1: Compute strictly Out-of-Fold GATv2 probabilities on `train_idx`
        y_tr = y_all[train_idx]
        oof_probs_all = np.zeros(len(X_all), dtype=np.float64)
        non_train_mask = np.ones(len(X_all), dtype=bool)
        non_train_mask[train_idx] = False
        non_train_fold_preds = []
        fold_attns = []

        skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=RANDOM_STATE)
        for f_tr_rel, f_va_rel in skf.split(train_idx, y_tr):
            f_tr_idx = train_idx[f_tr_rel]
            f_va_idx = train_idx[f_va_rel]
            fold_gat = AMLGATv2(hidden_dim=64, heads=4, lr=0.008, epochs=gnn_epochs)
            fold_gat.fit(X_all, y_all, edge_index=edge_index, train_idx=f_tr_idx)
            fold_all_p = fold_gat.predict_proba(X_all, edge_index)
            oof_probs_all[f_va_idx] = fold_all_p[f_va_idx]
            non_train_fold_preds.append(fold_all_p[non_train_mask])

            if edge_index is not None and edge_index.numel() > 0:
                fold_gat.model.eval()
                with torch.no_grad():
                    x_t = fold_gat._to_norm_tensor(X_all)
                    fold_attns.append(fold_gat.model.get_edge_attention(x_t, edge_index).detach().cpu().numpy())

        if non_train_fold_preds:
            oof_probs_all[non_train_mask] = np.mean(non_train_fold_preds, axis=0)
        oof_attn = np.mean(fold_attns, axis=0) if fold_attns else None

        # Step 2: Translate graph into 8 readable columns using unbiased OOF GATv2 outputs
        X_aug_oof = translate_graph_with_gat(
            gat_model=self.gnn_model,
            X_df=X_all,
            edge_index=edge_index,
            node_probs_override=oof_probs_all,
            edge_attn_override=oof_attn,
        )

        # Step 3: Train downstream XGBoost strictly on `train_idx`
        self.full_feature_names = list(X_aug_oof.columns)
        self.xgb_model = AMLXGBoost(n_estimators=300, max_depth=7, learning_rate=0.05)
        self.xgb_model.fit(X_aug_oof.iloc[train_idx], y_tr)
        return self

    def build_augmented_frame(
        self,
        X: pd.DataFrame,
        edge_index: Optional[torch.Tensor] = None,
    ) -> pd.DataFrame:
        """Run Stage-1 GATv2 graph translation to produce the 38-column table for Stage-2 XGBoost."""
        return translate_graph_with_gat(gat_model=self.gnn_model, X_df=X, edge_index=edge_index)

    def predict_proba(
        self,
        X: pd.DataFrame,
        edge_index: Optional[torch.Tensor] = None,
    ) -> np.ndarray:
        """Translate directed graph via GATv2, then return calibrated XGBoost risk probabilities."""
        X_aug = self.build_augmented_frame(X, edge_index)
        return self.xgb_model.predict_proba(X_aug)

    def predict(
        self,
        X: pd.DataFrame,
        edge_index: Optional[torch.Tensor] = None,
        threshold: Optional[float] = None,
    ) -> np.ndarray:
        """Flag accounts with risk >= threshold (default 50% auto-freeze cutoff)."""
        th = threshold if threshold is not None else self.optimal_threshold
        return (self.predict_proba(X, edge_index) >= th).astype(int)

    def evaluate(
        self,
        X_all: pd.DataFrame,
        y_all: np.ndarray,
        edge_index: Optional[torch.Tensor] = None,
        test_idx: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """Phase 8 Evaluation: Report ROC-AUC, PR-AUC, and F1-Score (at 50% cutoff) on unseen test split."""
        probs_all = self.predict_proba(X_all, edge_index)
        if test_idx is not None:
            probs = probs_all[test_idx]
            y_eval = y_all[test_idx]
        else:
            probs = probs_all
            y_eval = y_all
        preds = (probs >= self.optimal_threshold).astype(int)
        return {
            "model_name": self.model_name,
            "roc_auc": round(float(roc_auc_score(y_eval, probs)), 4),
            "pr_auc": round(float(average_precision_score(y_eval, probs)), 4),
            "f1_score": round(float(f1_score(y_eval, preds, zero_division=0)), 4),
        }

    def explain_target_shap(
        self,
        X_sub: pd.DataFrame,
        edge_index: Optional[torch.Tensor] = None,
        target_idx: int = 0,
        top_k: int = 8,
    ) -> Dict[str, Any]:
        """
        Compute exact TreeSHAP explanations across both base account features and
        GATv2-translated graph features for one account.
        """
        from src.models.explainer import explain_account_shap
        X_aug = self.build_augmented_frame(X_sub, edge_index)
        target_row = X_aug.iloc[[target_idx]]
        return explain_account_shap(self.xgb_model, target_row, top_k=top_k)

    def get_feature_importances(
        self,
        X_sample: Optional[pd.DataFrame] = None,
        edge_index: Optional[torch.Tensor] = None,
    ) -> pd.DataFrame:
        """Return global TreeSHAP feature importance across all 38 features (30 base + 8 GATv2)."""
        if X_sample is not None:
            from src.models.explainer import compute_global_shap
            X_aug = self.build_augmented_frame(X_sample, edge_index)
            df = compute_global_shap(self.xgb_model, X_aug, max_rows=5000)
            df["model_name"] = self.model_name
            return df[["feature_name", "importance", "rank", "model_name"]]
        df = self.xgb_model.get_feature_importances()
        df["model_name"] = self.model_name
        return df

    def save(self, path: Path = SAVED_MODELS_DIR / "gat_to_xgb.joblib"):
        """Save both Stage-1 GATv2 translator and Stage-2 XGBoost classifier into one portable file."""
        bundle = {
            "model_name": self.model_name,
            "gnn_kind": "gat",
            "optimal_threshold": self.optimal_threshold,
            "base_feature_names": self.base_feature_names,
            "full_feature_names": self.full_feature_names,
            "gnn_state": {
                "kind": "gat",
                "state_dict": self.gnn_model.model.state_dict(),
                "in_dim": self.gnn_model.model.gat1.lin_self.in_features,
                "hidden_dim": self.gnn_model.hidden_dim,
                "heads": self.gnn_model.heads,
                "features": self.gnn_model.feature_names,
                "mean": self.gnn_model.mean,
                "std": self.gnn_model.std,
                "logit_shift": self.gnn_model.logit_shift,
                "logit_temp": self.gnn_model.logit_temp,
            },
            "xgb_state": {
                "model": self.xgb_model.model,
                "features": self.xgb_model.feature_names,
                "logit_shift": self.xgb_model.logit_shift,
                "logit_temp": self.xgb_model.logit_temp,
            },
        }
        joblib.dump(bundle, path)
        print(f"Saved {self.model_name} to {path}")

    @classmethod
    def load(cls, path: Path = SAVED_MODELS_DIR / "gat_to_xgb.joblib"):
        """Load the saved GATv2 -> XGBoost hybrid checkpoint from disk."""
        bundle = joblib.load(path)
        inst = cls(optimal_threshold=bundle.get("optimal_threshold", 0.50))
        inst.model_name = bundle.get("model_name", cls.MODEL_NAME)
        inst.base_feature_names = bundle.get("base_feature_names", [])
        inst.full_feature_names = bundle.get("full_feature_names", [])

        gs = bundle["gnn_state"]
        gat = AMLGATv2(hidden_dim=gs["hidden_dim"], heads=gs.get("heads", 4))
        gat.feature_names = gs["features"]
        gat.mean, gat.std = gs["mean"], gs["std"]
        gat.logit_shift = float(gs.get("logit_shift", 0.0))
        gat.logit_temp = float(gs.get("logit_temp", 1.65))
        gat.model = BidirectionalGATv2Net(
            in_dim=gs["in_dim"], hidden_dim=gs["hidden_dim"], heads=gs.get("heads", 4), out_dim=1
        )
        gat.model.load_state_dict(gs["state_dict"])
        gat.model.eval()
        inst.gnn_model = gat

        xs = bundle["xgb_state"]
        xgb = AMLXGBoost()
        xgb.model = xs["model"]
        xgb.feature_names = xs["features"]
        xgb.logit_shift = float(xs.get("logit_shift", 0.0))
        xgb.logit_temp = float(xs.get("logit_temp", 1.55))
        inst.xgb_model = xgb
        return inst


# Backward-compatible alias
AMLGraphToXGBoost = AMLGATToXGBoost
