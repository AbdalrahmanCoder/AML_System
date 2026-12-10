"""
GraphSAGE Neural Network for Graph-Based AML Detection (Phase 7 + Phase 8 + Phase 9).

What GraphSAGE does and why it is our baseline GNN:
  - Passes messages across real directed transaction edges (from_account -> to_account)
    using mean neighbor aggregation (separating incoming senders from outgoing receivers).
  - Inductive design: scores a new live transfer using only its local 2-hop neighborhood
    in milliseconds without retraining on the whole database.
  - Limitation addressed by GATv2: standard mean aggregation treats every neighbor equally,
    whereas GATv2 adds learned attention weights to focus on suspicious connections.
  - Evaluated strictly using ROC-AUC and PR-AUC only (no accuracy, precision, recall, or F1).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_recall_curve,
    f1_score,
)
from pathlib import Path
import numpy as np
import pandas as pd
from typing import Dict, Any, List, Optional
import sys

# Add project root folder so imports work from anywhere
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from config import SAVED_MODELS_DIR, RANDOM_STATE


def _prob_to_logit(p: np.ndarray) -> np.ndarray:
    """Convert a 0-to-1 probability into a log-odds score (logit)."""
    p_clip = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    return np.log(p_clip / (1.0 - p_clip))


def _calibrate_probs(raw_p: np.ndarray, shift: float, temp: float) -> np.ndarray:
    """Shift and smooth raw GNN probabilities so 50% is the operational freeze cutoff."""
    z = _prob_to_logit(raw_p)
    return (1.0 / (1.0 + np.exp(-(z - shift) / temp))).astype(np.float64)


class DirectedSAGEConv(nn.Module):
    """
    One directed GraphSAGE message-passing layer written in pure PyTorch.

    Why we separate incoming and outgoing neighbors:
      - Incoming neighbors (src -> dst) reveal Fan-In mule consolidation.
      - Outgoing neighbors (dst -> src) reveal Fan-Out structuring dispersal.
      - Accepts optional `edge_weight` (values 0..1) so GNNExplainer can test
        which exact transaction arrows matter most for a flagged account.
    """

    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.lin_self = nn.Linear(in_dim, out_dim)
        self.lin_in = nn.Linear(in_dim, out_dim, bias=False)
        self.lin_out = nn.Linear(in_dim, out_dim, bias=False)
        self.norm = nn.LayerNorm(out_dim)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: Optional[torch.Tensor] = None,
        edge_weight: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        h_self = self.lin_self(x)
        if edge_index is None or edge_index.numel() == 0:
            return F.silu(self.norm(h_self))

        src, dst = edge_index[0], edge_index[1]
        num_nodes = x.size(0)

        if edge_weight is None:
            w = torch.ones(src.size(0), 1, dtype=x.dtype, device=x.device)
        else:
            w = edge_weight.view(-1, 1).to(dtype=x.dtype, device=x.device)

        # 1. Average features of INCOMING senders (money flowing INTO each node)
        in_sum = torch.zeros_like(x)
        in_sum.index_add_(0, dst, x[src] * w)
        in_deg = torch.zeros((num_nodes, 1), dtype=x.dtype, device=x.device)
        in_deg.index_add_(0, dst, w)
        h_in = in_sum / in_deg.clamp(min=1.0)

        # 2. Average features of OUTGOING receivers (money flowing OUT OF each node)
        out_sum = torch.zeros_like(x)
        out_sum.index_add_(0, src, x[dst] * w)
        out_deg = torch.zeros((num_nodes, 1), dtype=x.dtype, device=x.device)
        out_deg.index_add_(0, src, w)
        h_out = out_sum / out_deg.clamp(min=1.0)

        # Combine self + incoming neighbor mean + outgoing neighbor mean
        out = h_self + self.lin_in(h_in) + self.lin_out(h_out)
        return F.silu(self.norm(out))


class InductiveGraphSAGE(nn.Module):
    """
    2-Layer Directed GraphSAGE Neural Network.
    Layer 1 gathers 1-hop neighbor context; Layer 2 gathers 2-hop ring context
    (catching Gather-Scatter, Stack, and Cycle laundering rings).
    """

    def __init__(self, in_dim: int, hidden_dim: int = 64, out_dim: int = 1, dropout: float = 0.20):
        super().__init__()
        self.conv1 = DirectedSAGEConv(in_dim, hidden_dim)
        self.conv2 = DirectedSAGEConv(hidden_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        # Classification head reads concatenated [1-hop, 2-hop] node embeddings
        self.head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
        )

    def encode(
        self,
        x: torch.Tensor,
        edge_index: Optional[torch.Tensor] = None,
        edge_weight: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Return the learned node embedding vector (used to fuse GraphSAGE with XGBoost)."""
        h1 = self.conv1(x, edge_index, edge_weight)
        h2 = self.conv2(self.dropout(h1), edge_index, edge_weight) + h1  # Residual keeps gradients smooth
        return torch.cat([h1, h2], dim=-1)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: Optional[torch.Tensor] = None,
        edge_weight: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute raw laundering risk logits for every node in the graph."""
        emb = self.encode(x, edge_index, edge_weight)
        return self.head(emb).squeeze(-1)


# Backward-compatible alias
GraphSAGENet = InductiveGraphSAGE


class AMLGraphSAGE:
    """
    Full GraphSAGE trainer, evaluator, embedding extractor, and predictor.

    Why Focal Loss + train-mask-only updates are used (Phase 8 imbalance handling):
      - Laundering accounts are rare (~3% of active accounts). Focal Loss reduces loss
        from easy legitimate accounts so the network focuses on hard borderline rings.
      - During training, loss is calculated ONLY on training nodes (`train_idx`) so
        unseen test labels never leak into training.
    """

    def __init__(self, hidden_dim: int = 64, lr: float = 0.008, epochs: int = 45):
        self.hidden_dim = hidden_dim
        self.lr = lr
        self.epochs = epochs
        self.model: Optional[InductiveGraphSAGE] = None
        self.feature_names: List[str] = []
        self.device = torch.device("cpu")
        self.mean: Optional[np.ndarray] = None
        self.std: Optional[np.ndarray] = None
        self.logit_shift: float = 0.0
        self.logit_temp: float = 1.65

    def _align_features(self, X: pd.DataFrame) -> pd.DataFrame:
        """Ensure columns match exact training order and fill missing entries with 0."""
        if not self.feature_names:
            return X.copy().fillna(0.0)
        df = pd.DataFrame(index=X.index)
        for col in self.feature_names:
            df[col] = X[col].fillna(0.0) if col in X.columns else 0.0
        return df

    def _build_node_features(self, df_in: pd.DataFrame) -> np.ndarray:
        """
        Prepare stable neural inputs:
          1. Apply signed log1p compression so billion-dollar transfers don't destabilize neural weights.
          2. Add channel & degree share ratios so small mule accounts and large hubs compare cleanly.
        """
        df_clean = self._align_features(df_in)
        vals = df_clean.values.astype(np.float32)
        log_vals = np.sign(vals) * np.log1p(np.abs(vals))

        tot_tx = np.maximum(
            df_clean["total_tx_count"].values.astype(np.float32) if "total_tx_count" in df_clean else 1.0,
            1.0,
        )
        ach_r = ((df_clean["ach_tx_count"].values if "ach_tx_count" in df_clean else 0.0) / tot_tx)[:, None]
        wire_r = ((df_clean["wire_tx_count"].values if "wire_tx_count" in df_clean else 0.0) / tot_tx)[:, None]
        cheq_r = ((df_clean["cheque_tx_count"].values if "cheque_tx_count" in df_clean else 0.0) / tot_tx)[:, None]
        reinv_r = ((df_clean["reinvestment_tx_count"].values if "reinvestment_tx_count" in df_clean else 0.0) / tot_tx)[:, None]
        smurf_r = ((df_clean["smurfing_tx_count"].values if "smurfing_tx_count" in df_clean else 0.0) / tot_tx)[:, None]
        in_d = df_clean["in_degree"].values if "in_degree" in df_clean else 0.0
        out_d = df_clean["out_degree"].values if "out_degree" in df_clean else 0.0
        deg_r = ((in_d + out_d).astype(np.float32) / tot_tx)[:, None]

        return np.hstack([log_vals, ach_r, wire_r, cheq_r, reinv_r, smurf_r, deg_r]).astype(np.float32)

    def _to_norm_tensor(self, X: pd.DataFrame) -> torch.Tensor:
        """Transform DataFrame into a normalized PyTorch feature tensor using training stats."""
        X_gnn = self._build_node_features(X)
        X_norm = np.nan_to_num((X_gnn - self.mean) / self.std, nan=0.0, posinf=0.0, neginf=0.0)
        return torch.tensor(X_norm, dtype=torch.float32, device=self.device)

    def fit(
        self,
        X_all: pd.DataFrame,
        y_all: np.ndarray,
        edge_index: Optional[torch.Tensor] = None,
        train_idx: Optional[np.ndarray] = None,
    ):
        """
        Train GraphSAGE on the full transaction graph while computing loss and
        normalization statistics STRICTLY on `train_idx` (zero test data leakage).
        """
        self.feature_names = list(X_all.columns)
        if train_idx is None:
            train_idx = np.arange(len(X_all))

        X_gnn_all = self._build_node_features(X_all)

        # Fit mean and standard deviation ONLY on training accounts (prevents leakage)
        self.mean = np.nanmean(X_gnn_all[train_idx], axis=0)
        self.std = np.nanstd(X_gnn_all[train_idx], axis=0)
        self.std[self.std == 0] = 1.0
        X_norm_all = np.nan_to_num((X_gnn_all - self.mean) / self.std, nan=0.0, posinf=0.0, neginf=0.0)

        torch.manual_seed(RANDOM_STATE)
        in_dim = X_norm_all.shape[1]
        self.model = InductiveGraphSAGE(in_dim=in_dim, hidden_dim=self.hidden_dim, out_dim=1).to(self.device)

        x_tensor = torch.tensor(X_norm_all, dtype=torch.float32, device=self.device)
        y_tensor = torch.tensor(y_all, dtype=torch.float32, device=self.device)
        ei = edge_index.to(self.device) if edge_index is not None else torch.empty((2, 0), dtype=torch.long)
        tr_idx_t = torch.tensor(train_idx, dtype=torch.long, device=self.device)

        optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=2e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.epochs)

        # Focal Loss settings handle class imbalance strictly inside training
        focal_gamma = 1.5
        pos_weight = 3.0

        self.model.train()
        for _ in range(self.epochs):
            optimizer.zero_grad()
            logits_all = self.model(x_tensor, ei)
            # Compute loss ONLY on training accounts
            logits_tr = logits_all[tr_idx_t]
            targets_tr = y_tensor[tr_idx_t]
            probs_tr = torch.sigmoid(logits_tr)
            pt = torch.where(targets_tr == 1.0, probs_tr, 1.0 - probs_tr)
            focal_w = (1.0 - pt).pow(focal_gamma) * torch.where(targets_tr == 1.0, pos_weight, 1.0)
            bce = F.binary_cross_entropy_with_logits(logits_tr, targets_tr, reduction="none")
            loss = (focal_w * bce).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=3.0)
            optimizer.step()
            scheduler.step()

        # Calibrate output probabilities strictly on training split so 50% = optimal freeze cutoff
        self.model.eval()
        with torch.no_grad():
            raw_train_p = torch.sigmoid(self.model(x_tensor, ei)[tr_idx_t]).cpu().numpy()
        prec, rec, th = precision_recall_curve(y_all[train_idx], raw_train_p)
        if len(th) > 0:
            pr_balance = 2.0 * prec[:-1] * rec[:-1] / np.maximum(prec[:-1] + rec[:-1], 1e-8)
            opt_th = float(th[int(np.argmax(pr_balance))])
            self.logit_shift = float(_prob_to_logit(opt_th)) - 0.15
        else:
            self.logit_shift = 0.0
        self.logit_temp = 1.65
        return self

    def get_embeddings(self, X: pd.DataFrame, edge_index: Optional[torch.Tensor] = None) -> np.ndarray:
        """Extract learned GraphSAGE node embeddings (used as network features for Hybrid XGBoost)."""
        self.model.eval()
        x_tensor = self._to_norm_tensor(X)
        ei = edge_index.to(self.device) if edge_index is not None else torch.empty((2, 0), dtype=torch.long)
        with torch.no_grad():
            emb = self.model.encode(x_tensor, ei)
        return emb.cpu().numpy()

    def predict_proba(self, X: pd.DataFrame, edge_index: Optional[torch.Tensor] = None) -> np.ndarray:
        """Return calibrated GraphSAGE laundering probabilities (0.0 to 1.0)."""
        self.model.eval()
        x_tensor = self._to_norm_tensor(X)
        ei = edge_index.to(self.device) if edge_index is not None else torch.empty((2, 0), dtype=torch.long)
        with torch.no_grad():
            logits = self.model(x_tensor, ei)
            if logits.ndim == 0:
                logits = logits.unsqueeze(0)
            raw_p = torch.sigmoid(logits).cpu().numpy()
        return _calibrate_probs(raw_p, self.logit_shift, self.logit_temp)

    def predict(self, X: pd.DataFrame, edge_index: Optional[torch.Tensor] = None, threshold: float = 0.50) -> np.ndarray:
        """Flag accounts with calibrated GraphSAGE risk >= threshold (default 50%)."""
        return (self.predict_proba(X, edge_index) >= threshold).astype(int)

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
        preds = (probs >= 0.50).astype(int)
        return {
            "model_name": "GraphSAGE",
            "roc_auc": round(float(roc_auc_score(y_eval, probs)), 4),
            "pr_auc": round(float(average_precision_score(y_eval, probs)), 4),
            "f1_score": round(float(f1_score(y_eval, preds, zero_division=0)), 4),
        }

    def get_feature_importances(self) -> pd.DataFrame:
        """Measure input weight sensitivity across self, incoming, and outgoing SAGE weights."""
        n_feats = len(self.feature_names)
        w = (
            self.model.conv1.lin_self.weight.data[:, :n_feats].abs().mean(dim=0)
            + self.model.conv1.lin_in.weight.data[:, :n_feats].abs().mean(dim=0)
            + self.model.conv1.lin_out.weight.data[:, :n_feats].abs().mean(dim=0)
        ).cpu().numpy()
        w = w / max(float(np.sum(w)), 1e-8)
        df = pd.DataFrame({
            "feature_name": self.feature_names,
            "importance": w,
        }).sort_values(by="importance", ascending=False).reset_index(drop=True)
        df["rank"] = df.index + 1
        df["model_name"] = "GraphSAGE"
        return df

    def save(self, path: Path = SAVED_MODELS_DIR / "graphsage.pt"):
        """Save GraphSAGE weights, training normalization stats, and calibration settings."""
        torch.save({
            "state_dict": self.model.state_dict(),
            "in_dim": self.model.conv1.lin_self.in_features,
            "hidden_dim": self.hidden_dim,
            "features": self.feature_names,
            "mean": self.mean,
            "std": self.std,
            "logit_shift": self.logit_shift,
            "logit_temp": self.logit_temp,
        }, path)
        print(f"Saved GraphSAGE model to {path}")

    @classmethod
    def load(cls, path: Path = SAVED_MODELS_DIR / "graphsage.pt"):
        """Load a saved GraphSAGE checkpoint from disk."""
        state = torch.load(path, map_location="cpu", weights_only=False)
        inst = cls(hidden_dim=state["hidden_dim"])
        inst.feature_names = state["features"]
        inst.mean = state["mean"]
        inst.std = state["std"]
        inst.logit_shift = float(state.get("logit_shift", 0.0))
        inst.logit_temp = float(state.get("logit_temp", 1.65))
        inst.model = InductiveGraphSAGE(in_dim=state["in_dim"], hidden_dim=state["hidden_dim"], out_dim=1)
        inst.model.load_state_dict(state["state_dict"])
        inst.model.eval()
        return inst
