"""
GATv2 (Graph Attention Network v2) Model for AML Detection (Phase 7 + Phase 8 + Phase 9).

Why GATv2 is included alongside GraphSAGE:
  - Standard GraphSAGE averages all connected neighbors equally, which can let 50 normal
    everyday transactions dilute 2 suspicious laundering transfers.
  - GATv2 learns dynamic multi-head attention weights over every directed transaction arrow
    (incoming and outgoing separately), giving higher weight to suspicious mule neighbors
    and high-risk connections (matching Shahbazi et al., 2026 on IBM HI-Small).
  - Supports GNNExplainer edge masking (`edge_weight`) and exposes learned attention weights.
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
from typing import Dict, Any, List, Optional, Tuple
import sys

# Add project root folder so imports work from anywhere
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from config import SAVED_MODELS_DIR, RANDOM_STATE
from src.models.graph_utils import segment_softmax


def _prob_to_logit(p: np.ndarray) -> np.ndarray:
    """Convert a 0-to-1 probability into a log-odds score (logit)."""
    p_clip = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    return np.log(p_clip / (1.0 - p_clip))


def _calibrate_probs(raw_p: np.ndarray, shift: float, temp: float) -> np.ndarray:
    """Shift and smooth raw GATv2 probabilities so 50% maps cleanly to the auto-freeze cutoff."""
    z = _prob_to_logit(raw_p)
    return (1.0 / (1.0 + np.exp(-(z - shift) / temp))).astype(np.float64)


class DirectedGATv2Conv(nn.Module):
    """
    Bidirectional Graph Attention v2 (GATv2) Layer in pure PyTorch.

    How GATv2 attention works for each directed transfer (sender u -> receiver v):
      score(u -> v) = a^T * LeakyReLU(W_src * h_u + W_dst * h_v)
      alpha(u -> v) = softmax over all neighbors of v
    Why bidirectional (separate incoming + outgoing attention):
      - Incoming attention spots which senders are feeding a Fan-In / Gather-Scatter mule hub.
      - Outgoing attention spots which receivers are receiving Fan-Out / Stack payouts.
    """

    def __init__(self, in_dim: int, out_dim: int, heads: int = 4, dropout: float = 0.15):
        super().__init__()
        assert out_dim % heads == 0, "out_dim must be divisible by heads"
        self.heads = heads
        self.head_dim = out_dim // heads

        # Self projection
        self.lin_self = nn.Linear(in_dim, out_dim)

        # Incoming direction (src -> dst) GATv2 attention parameters
        self.in_src = nn.Linear(in_dim, out_dim, bias=False)
        self.in_dst = nn.Linear(in_dim, out_dim, bias=False)
        self.att_in = nn.Parameter(torch.empty(1, heads, self.head_dim))

        # Outgoing direction (dst -> src) GATv2 attention parameters
        self.out_src = nn.Linear(in_dim, out_dim, bias=False)
        self.out_dst = nn.Linear(in_dim, out_dim, bias=False)
        self.att_out = nn.Parameter(torch.empty(1, heads, self.head_dim))

        nn.init.xavier_uniform_(self.att_in)
        nn.init.xavier_uniform_(self.att_out)

        self.norm = nn.LayerNorm(out_dim)
        self.attn_drop = nn.Dropout(dropout)

    def _attend_direction(
        self,
        h_s: torch.Tensor,
        h_d: torch.Tensor,
        att_vec: torch.Tensor,
        src: torch.Tensor,
        dst: torch.Tensor,
        num_nodes: int,
        edge_weight: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute multi-head GATv2 attention aggregation from `src` nodes into `dst` nodes."""
        # Reshape to [N, heads, head_dim]
        hs = h_s.view(num_nodes, self.heads, self.head_dim)
        hd = h_d.view(num_nodes, self.heads, self.head_dim)

        # Dynamic GATv2 attention: apply LeakyReLU BEFORE dot product with attention vector
        edge_feat = F.leaky_relu(hs[src] + hd[dst], negative_slope=0.2)
        raw_scores = (edge_feat * att_vec).sum(dim=-1)  # [E, heads]
        alpha = segment_softmax(raw_scores, dst, num_nodes)  # [E, heads], sums to 1 per dst node

        # Apply optional GNNExplainer edge mask (values in [0, 1]) so gradients flow into edge_mask
        if edge_weight is not None:
            w = edge_weight.view(-1, 1).to(dtype=alpha.dtype, device=alpha.device)
            alpha_eff = alpha * w
        else:
            alpha_eff = alpha

        alpha_drop = self.attn_drop(alpha_eff)
        msgs = hs[src] * alpha_drop.unsqueeze(-1)  # [E, heads, head_dim]
        agg = torch.zeros((num_nodes, self.heads, self.head_dim), dtype=hs.dtype, device=hs.device)
        agg.index_add_(0, dst, msgs)
        return agg.reshape(num_nodes, -1), alpha.mean(dim=-1)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: Optional[torch.Tensor] = None,
        edge_weight: Optional[torch.Tensor] = None,
        return_attention: bool = False,
    ):
        h_self = self.lin_self(x)
        if edge_index is None or edge_index.numel() == 0:
            out = F.silu(self.norm(h_self))
            if return_attention:
                return out, torch.empty(0, dtype=x.dtype, device=x.device)
            return out

        src, dst = edge_index[0], edge_index[1]
        num_nodes = x.size(0)

        # Forward attention (incoming senders -> target node)
        h_in, att_in_w = self._attend_direction(
            self.in_src(x), self.in_dst(x), self.att_in, src, dst, num_nodes, edge_weight
        )
        # Reverse attention (outgoing receivers -> target node)
        h_out, att_out_w = self._attend_direction(
            self.out_src(x), self.out_dst(x), self.att_out, dst, src, num_nodes, edge_weight
        )

        out = F.silu(self.norm(h_self + h_in + h_out))
        if return_attention:
            return out, 0.5 * (att_in_w + att_out_w)
        return out


class BidirectionalGATv2Net(nn.Module):
    """
    2-Layer Bidirectional GATv2 Network for AML Ring Detection.
    Combines 1-hop and 2-hop attention-weighted representations with residual skips.
    """

    def __init__(self, in_dim: int, hidden_dim: int = 64, heads: int = 4, out_dim: int = 1, dropout: float = 0.20):
        super().__init__()
        self.gat1 = DirectedGATv2Conv(in_dim, hidden_dim, heads=heads, dropout=dropout)
        self.gat2 = DirectedGATv2Conv(hidden_dim, hidden_dim, heads=heads, dropout=dropout)
        self.dropout = nn.Dropout(dropout)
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
        """Return learned attention-weighted node embeddings for Hybrid XGBoost fusion."""
        h1 = self.gat1(x, edge_index, edge_weight)
        h2 = self.gat2(self.dropout(h1), edge_index, edge_weight) + h1
        return torch.cat([h1, h2], dim=-1)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: Optional[torch.Tensor] = None,
        edge_weight: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute raw laundering risk logits using 2 layers of bidirectional attention."""
        emb = self.encode(x, edge_index, edge_weight)
        return self.head(emb).squeeze(-1)

    def get_edge_attention(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
    ) -> torch.Tensor:
        """Return learned layer-1 + layer-2 average attention weight per directed edge."""
        h1, a1 = self.gat1(x, edge_index, return_attention=True)
        _, a2 = self.gat2(h1, edge_index, return_attention=True)
        return 0.5 * (a1 + a2)


class AMLGATv2:
    """
    GATv2 trainer, evaluator, attention extractor, and predictor.
    Uses Focal Loss strictly inside the training split (zero test leakage)
    and evaluates strictly using ROC-AUC and PR-AUC.
    """

    def __init__(self, hidden_dim: int = 64, heads: int = 4, lr: float = 0.008, epochs: int = 45):
        self.hidden_dim = hidden_dim
        self.heads = heads
        self.lr = lr
        self.epochs = epochs
        self.model: Optional[BidirectionalGATv2Net] = None
        self.feature_names: List[str] = []
        self.device = torch.device("cpu")
        self.mean: Optional[np.ndarray] = None
        self.std: Optional[np.ndarray] = None
        self.logit_shift: float = 0.0
        self.logit_temp: float = 1.65

    def _align_features(self, X: pd.DataFrame) -> pd.DataFrame:
        if not self.feature_names:
            return X.copy().fillna(0.0)
        df = pd.DataFrame(index=X.index)
        for col in self.feature_names:
            df[col] = X[col].fillna(0.0) if col in X.columns else 0.0
        return df

    def _build_node_features(self, df_in: pd.DataFrame) -> np.ndarray:
        """Apply signed log1p compression + channel share ratios for stable neural attention."""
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
        """Train GATv2 strictly on `train_idx` nodes using Focal Loss and calibrate on training PR curve."""
        self.feature_names = list(X_all.columns)
        if train_idx is None:
            train_idx = np.arange(len(X_all))

        X_gnn_all = self._build_node_features(X_all)

        # Compute normalization statistics ONLY on training nodes (no test leakage)
        self.mean = np.nanmean(X_gnn_all[train_idx], axis=0)
        self.std = np.nanstd(X_gnn_all[train_idx], axis=0)
        self.std[self.std == 0] = 1.0
        X_norm_all = np.nan_to_num((X_gnn_all - self.mean) / self.std, nan=0.0, posinf=0.0, neginf=0.0)

        torch.manual_seed(RANDOM_STATE + 7)
        in_dim = X_norm_all.shape[1]
        self.model = BidirectionalGATv2Net(
            in_dim=in_dim,
            hidden_dim=self.hidden_dim,
            heads=self.heads,
            out_dim=1,
        ).to(self.device)

        x_tensor = torch.tensor(X_norm_all, dtype=torch.float32, device=self.device)
        y_tensor = torch.tensor(y_all, dtype=torch.float32, device=self.device)
        ei = edge_index.to(self.device) if edge_index is not None else torch.empty((2, 0), dtype=torch.long)
        tr_idx_t = torch.tensor(train_idx, dtype=torch.long, device=self.device)

        optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=2e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.epochs)

        focal_gamma = 1.5
        pos_weight = 3.0

        self.model.train()
        for _ in range(self.epochs):
            optimizer.zero_grad()
            logits_all = self.model(x_tensor, ei)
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

        # Calibrate output probabilities strictly on training split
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
        """Extract learned attention-weighted node embeddings for Hybrid XGBoost fusion."""
        self.model.eval()
        x_tensor = self._to_norm_tensor(X)
        ei = edge_index.to(self.device) if edge_index is not None else torch.empty((2, 0), dtype=torch.long)
        with torch.no_grad():
            emb = self.model.encode(x_tensor, ei)
        return emb.cpu().numpy()

    def predict_proba(self, X: pd.DataFrame, edge_index: Optional[torch.Tensor] = None) -> np.ndarray:
        """Return calibrated GATv2 laundering probabilities (0.0 to 1.0)."""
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
        """Flag accounts with calibrated GATv2 risk >= threshold (default 50%)."""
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
            "model_name": "GATv2",
            "roc_auc": round(float(roc_auc_score(y_eval, probs)), 4),
            "pr_auc": round(float(average_precision_score(y_eval, probs)), 4),
            "f1_score": round(float(f1_score(y_eval, preds, zero_division=0)), 4),
        }

    def get_feature_importances(self) -> pd.DataFrame:
        """Measure layer-1 input sensitivity across self and attention projections."""
        n_feats = len(self.feature_names)
        w = (
            self.model.gat1.lin_self.weight.data[:, :n_feats].abs().mean(dim=0)
            + self.model.gat1.in_src.weight.data[:, :n_feats].abs().mean(dim=0)
            + self.model.gat1.out_src.weight.data[:, :n_feats].abs().mean(dim=0)
        ).cpu().numpy()
        w = w / max(float(np.sum(w)), 1e-8)
        df = pd.DataFrame({
            "feature_name": self.feature_names,
            "importance": w,
        }).sort_values(by="importance", ascending=False).reset_index(drop=True)
        df["rank"] = df.index + 1
        df["model_name"] = "GATv2"
        return df

    def save(self, path: Path = SAVED_MODELS_DIR / "gatv2.pt"):
        """Save GATv2 weights, training normalization stats, and calibration settings."""
        torch.save({
            "state_dict": self.model.state_dict(),
            "in_dim": self.model.gat1.lin_self.in_features,
            "hidden_dim": self.hidden_dim,
            "heads": self.heads,
            "features": self.feature_names,
            "mean": self.mean,
            "std": self.std,
            "logit_shift": self.logit_shift,
            "logit_temp": self.logit_temp,
        }, path)
        print(f"Saved GATv2 model to {path}")

    @classmethod
    def load(cls, path: Path = SAVED_MODELS_DIR / "gatv2.pt"):
        """Load a saved GATv2 checkpoint from disk."""
        state = torch.load(path, map_location="cpu", weights_only=False)
        inst = cls(hidden_dim=state["hidden_dim"], heads=state.get("heads", 4))
        inst.feature_names = state["features"]
        inst.mean = state["mean"]
        inst.std = state["std"]
        inst.logit_shift = float(state.get("logit_shift", 0.0))
        inst.logit_temp = float(state.get("logit_temp", 1.65))
        inst.model = BidirectionalGATv2Net(
            in_dim=state["in_dim"],
            hidden_dim=state["hidden_dim"],
            heads=state.get("heads", 4),
            out_dim=1,
        )
        inst.model.load_state_dict(state["state_dict"])
        inst.model.eval()
        return inst
