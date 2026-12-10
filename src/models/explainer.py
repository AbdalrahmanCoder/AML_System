"""
Phase 9 Dual Explainable AI (XAI) Engine: TreeSHAP + GNNExplainer.

Why we combine two explainers (matching our Overview & Design Document):
  1. TreeSHAP (on XGBoost):
     - Runs in ~2 milliseconds per account.
     - Explains WHAT the account itself did numerically (e.g., repeated transfers under $10,000,
       high ACH velocity, or near 1:1 incoming-to-outgoing draining).
  2. GNNExplainer (on GATv2 or GraphSAGE):
     - Built specifically for Graph Neural Networks (Ying et al., NeurIPS 2019).
     - Optimizes a learnable edge mask over the account's 2-hop local transaction network
       to highlight WHO the account collaborated with and WHICH exact transaction arrows
       triggered the laundering alert.

Important Governance Principle:
  All explanations are strictly decision-support tools to help human Compliance Officers
  investigate alerts faster—they do NOT constitute legal proof of a crime.
"""
from typing import Dict, Any, List, Optional
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import networkx as nx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from config import FEATURE_COLUMNS, FEATURE_METADATA, format_feature_name
from src.models.graph_utils import extract_local_ego_subgraph


# ---------------------------------------------------------------------------
# 1. SHAP EXPLAINER (Exact TreeSHAP on XGBoost — Account Behavior)
# ---------------------------------------------------------------------------
def _format_feature_value(feat_name: str, val: float) -> str:
    """Format raw account and GATv2-translated feature values cleanly for human readers."""
    if "amount" in feat_name or "flow" in feat_name:
        return f"${val:,.2f}"
    if "risk" in feat_name:
        return f"{val * 100:.1f}%"
    if "attention" in feat_name or "ratio" in feat_name or "centrality" in feat_name or "avg" in feat_name:
        return f"{val:.2f}"
    return f"{int(round(val)):,}"


def explain_account_shap(
    xgb_model,
    account_df: pd.DataFrame,
    top_k: int = 8,
) -> Dict[str, Any]:
    """
    Compute exact per-account TreeSHAP values and translate top drivers into
    plain-English compliance reasons.

    How to read SHAP values:
      - Positive SHAP (> 0): This feature pushed the account's risk score HIGHER.
      - Negative SHAP (< 0): This feature pushed the account's risk score LOWER (looks normal).
    """
    shap_matrix, base_vals = xgb_model.compute_shap_values(account_df)
    shap_row = shap_matrix[0]
    base_val = float(base_vals[0])
    feat_names = xgb_model.feature_names

    records = []
    for fname, sval in zip(feat_names, shap_row):
        raw_val = float(account_df[fname].iloc[0]) if fname in account_df.columns else 0.0
        meta = FEATURE_METADATA.get(fname, {})
        records.append({
            "feature_name": fname,
            "readable_name": meta.get("label", format_feature_name(fname)),
            "category": meta.get("category", "Account Behavior"),
            "account_value": raw_val,
            "formatted_value": _format_feature_value(fname, raw_val),
            "shap_value": float(sval),
            "abs_shap": abs(float(sval)),
            "direction": "Increases Risk" if sval >= 0 else "Reduces Risk",
        })

    df_shap = pd.DataFrame(records).sort_values("abs_shap", ascending=False).reset_index(drop=True)
    df_top = df_shap.head(top_k).copy()

    # Build plain-English bullet reasons for features pushing risk UP
    up_rows = df_shap[df_shap["shap_value"] > 0.05].head(5)
    plain_reasons: List[str] = []
    for _, r in up_rows.iterrows():
        plain_reasons.append(
            f"{r['readable_name']} = {r['formatted_value']} (SHAP impact: +{r['shap_value']:.2f} toward suspicious risk)"
        )
    if not plain_reasons:
        plain_reasons.append("No strong individual numeric red flags detected by TreeSHAP.")

    return {
        "base_value": base_val,
        "shap_df": df_shap,
        "top_df": df_top,
        "plain_reasons": plain_reasons,
    }


def compute_global_shap(
    xgb_model,
    X_sample: pd.DataFrame,
    max_rows: int = 5000,
) -> pd.DataFrame:
    """
    Compute global TreeSHAP feature importance (mean absolute SHAP impact) across accounts.
    Why: Shows which features matter most across the entire banking dataset, not just 1 account.
    """
    if len(X_sample) > max_rows:
        X_use = X_sample.sample(n=max_rows, random_state=42)
    else:
        X_use = X_sample

    shap_matrix, _ = xgb_model.compute_shap_values(X_use)
    mean_abs = np.mean(np.abs(shap_matrix), axis=0)
    tot = float(np.sum(mean_abs))
    norm_imp = mean_abs / tot if tot > 0 else mean_abs

    df = pd.DataFrame({
        "feature_name": xgb_model.feature_names,
        "mean_abs_shap": mean_abs,
        "importance": norm_imp,
    }).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    df["rank"] = df.index + 1
    df["readable_name"] = df["feature_name"].map(
        lambda f: FEATURE_METADATA.get(f, {}).get("label", format_feature_name(f))
    )
    return df


def plot_shap_waterfall_bar(shap_result: Dict[str, Any], account_id: str, risk_prob: float):
    """
    Create a clean horizontal bar chart showing top TreeSHAP drivers for one account:
      - Red bars push laundering risk UP.
      - Green bars push laundering risk DOWN (signals of normal banking).
    """
    top_df = shap_result["top_df"].iloc[::-1]  # Reverse so largest impact sits at the top
    labels = [f"{r['readable_name']}\n({r['formatted_value']})" for _, r in top_df.iterrows()]
    vals = top_df["shap_value"].values
    colors = ["#ef4444" if v >= 0 else "#10b981" for v in vals]

    fig, ax = plt.subplots(figsize=(8.8, 4.8), dpi=150)
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#0f172a")

    bars = ax.barh(labels, vals, color=colors, edgecolor="#e2e8f0", linewidth=0.5, height=0.65)
    ax.axvline(0.0, color="#94a3b8", linestyle="--", linewidth=1.2)

    max_abs = max(float(np.max(np.abs(vals))) if len(vals) > 0 else 0.5, 0.25)
    ax.set_xlim(-max_abs * 1.32, max_abs * 1.32)

    for b, v in zip(bars, vals):
        offset = max_abs * 0.04 if v >= 0 else -max_abs * 0.04
        ha = "left" if v >= 0 else "right"
        ax.text(
            v + offset,
            b.get_y() + b.get_height() / 2,
            f"{v:+.2f}",
            va="center",
            ha=ha,
            color="#f8fafc",
            fontsize=8.8,
            fontweight="bold",
        )

    ax.set_xlabel("TreeSHAP Impact on Laundering Log-Odds (Red = Higher Risk, Green = Lower Risk)", color="#cbd5e1", fontsize=9.5, fontweight="bold")
    ax.set_title(f"TreeSHAP Account Behavior Explanation — {account_id} (Risk: {risk_prob*100:.1f}%)", color="#f8fafc", fontsize=11.5, fontweight="bold", pad=10)
    ax.tick_params(colors="#e2e8f0", labelsize=8.5)
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    for spine in ["bottom", "left"]:
        ax.spines[spine].set_color("#475569")
    ax.grid(axis="x", color="#334155", alpha=0.4)
    plt.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 2. GNNEXPLAINER (On GATv2 / GraphSAGE — Suspicious Network Paths)
# ---------------------------------------------------------------------------
def explain_account_gnn(
    gnn_wrapper,
    db,
    target_account_id: str,
    feature_columns: List[str] = FEATURE_COLUMNS,
    epochs: int = 80,
    lr: float = 0.08,
    max_nodes: int = 45,
) -> Dict[str, Any]:
    """
    Run GNNExplainer (Ying et al., NeurIPS 2019) on ONE account's 2-hop transaction subgraph.

    How GNNExplainer works step-by-step:
      1. Extract the 2-hop local transaction network around the flagged account from SQLite.
      2. Freeze the trained GNN weights (GATv2 or GraphSAGE) so the model itself never changes.
      3. Create a learnable mask `edge_mask` (one score per transaction arrow) and `feat_mask`
         (one score per input feature), passed through sigmoid so values stay in [0, 1].
      4. Train ONLY the masks for 80 fast steps on CPU (~0.3 sec) to keep the model's prediction
         as close as possible to the full graph while shrinking irrelevant edges toward 0.
      5. The surviving high-mask edges reveal the exact suspicious laundering ring!
    """
    sub = extract_local_ego_subgraph(
        db=db,
        target_account_id=target_account_id,
        feature_columns=feature_columns,
        num_hops=2,
        max_nodes=max_nodes,
    )

    X_sub = sub["X_sub"]
    edge_index = sub["edge_index"]
    edge_records = sub["edge_records"]
    target_idx = sub["target_idx"]

    gnn_wrapper.model.eval()
    x_norm = gnn_wrapper._to_norm_tensor(X_sub).detach()

    # Baseline full-subgraph prediction before masking
    with torch.no_grad():
        full_logit = gnn_wrapper.model(x_norm, edge_index)[target_idx]
        full_raw_prob = float(torch.sigmoid(full_logit).item())
        full_cal_prob = float(gnn_wrapper.predict_proba(X_sub, edge_index)[target_idx])

        # Also capture GATv2's native attention weights if available
        gat_attn = None
        if hasattr(gnn_wrapper.model, "get_edge_attention") and edge_index.numel() > 0:
            gat_attn = gnn_wrapper.model.get_edge_attention(x_norm, edge_index).cpu().numpy()

    num_edges = edge_index.size(1)
    num_feats = x_norm.size(1)

    if num_edges == 0:
        return {
            "target_account_id": target_account_id,
            "full_prob": full_cal_prob,
            "subgraph": sub,
            "edges_df": pd.DataFrame(),
            "top_features_df": pd.DataFrame(),
            "summary": "This account has no indexed edges in the local transaction table; risk comes from its own account features.",
        }

    # Freeze trained GNN weights while optimizing ONLY the explanation masks
    for p in gnn_wrapper.model.parameters():
        p.requires_grad_(False)

    torch.manual_seed(42)
    edge_mask_logits = nn.Parameter(torch.randn(num_edges) * 0.1)
    feat_mask_logits = nn.Parameter(torch.randn(num_feats) * 0.1)
    opt = torch.optim.Adam([edge_mask_logits, feat_mask_logits], lr=lr)

    target_prob_t = torch.tensor(full_raw_prob, dtype=torch.float32)

    for _ in range(epochs):
        opt.zero_grad()
        e_mask = torch.sigmoid(edge_mask_logits)
        f_mask = torch.sigmoid(feat_mask_logits)

        masked_x = x_norm * f_mask.unsqueeze(0)
        masked_logit = gnn_wrapper.model(masked_x, edge_index, edge_weight=e_mask)[target_idx]
        masked_prob = torch.sigmoid(masked_logit)

        # 1. Fidelity loss: keep masked prediction faithful to the unmasked GNN prediction
        loss_fidelity = F.binary_cross_entropy(masked_prob.clamp(1e-6, 1.0 - 1e-6), target_prob_t.clamp(1e-6, 1.0 - 1e-6))

        # 2. Size penalty: encourage a compact explanation (keep only important edges)
        loss_edge_size = 0.015 * e_mask.mean()
        loss_feat_size = 0.010 * f_mask.mean()

        # 3. Entropy penalty: push mask values cleanly toward 0 (irrelevant) or 1 (important)
        ent_e = -(e_mask * torch.log(e_mask.clamp(min=1e-6)) + (1.0 - e_mask) * torch.log((1.0 - e_mask).clamp(min=1e-6)))
        loss_edge_ent = 0.02 * ent_e.mean()

        loss = loss_fidelity + loss_edge_size + loss_feat_size + loss_edge_ent
        loss.backward()
        opt.step()

    # Re-enable parameter gradients for safety
    for p in gnn_wrapper.model.parameters():
        p.requires_grad_(True)

    edge_imp = torch.sigmoid(edge_mask_logits).detach().cpu().numpy()
    feat_imp = torch.sigmoid(feat_mask_logits).detach().cpu().numpy()

    # Normalize edge importance nicely to [0, 1] relative scale for crystal-clear visual ranking
    e_min, e_max = float(edge_imp.min()), float(edge_imp.max())
    if e_max - e_min > 1e-5:
        edge_imp_norm = (edge_imp - e_min) / (e_max - e_min)
    else:
        edge_imp_norm = edge_imp

    # Assemble ranked edge explanation table
    edge_rows_out = []
    for i, er in enumerate(edge_records):
        row_out = {
            "from_account": er["from_account"],
            "to_account": er["to_account"],
            "amount_paid": float(er["amount_paid"]),
            "tx_count": int(er["tx_count"]),
            "payment_format": er["payment_format"],
            "gnn_importance": round(float(edge_imp_norm[i]), 4),
            "raw_mask": round(float(edge_imp[i]), 4),
            "is_laundering": int(er["is_laundering"]),
            "pattern_type": er["pattern_type"],
        }
        if gat_attn is not None:
            row_out["gat_attention"] = round(float(gat_attn[i]), 4)
        edge_rows_out.append(row_out)

    edges_df = pd.DataFrame(edge_rows_out).sort_values("gnn_importance", ascending=False).reset_index(drop=True)

    # Top GNN node features
    n_base = len(gnn_wrapper.feature_names)
    feat_rows = []
    for i in range(n_base):
        fname = gnn_wrapper.feature_names[i]
        feat_rows.append({
            "feature_name": fname,
            "readable_name": FEATURE_METADATA.get(fname, {}).get("label", format_feature_name(fname)),
            "mask_importance": round(float(feat_imp[i]), 4),
        })
    top_features_df = pd.DataFrame(feat_rows).sort_values("mask_importance", ascending=False).head(8).reset_index(drop=True)

    # Plain-English summary of what GNNExplainer uncovered
    high_edges = edges_df[edges_df["gnn_importance"] >= 0.50]
    laund_in_high = int(high_edges["is_laundering"].sum()) if not high_edges.empty else 0
    summary = (
        f"GNNExplainer scanned {len(sub['node_ids'])} connected accounts and {num_edges} transaction links "
        f"within 2 hops of {target_account_id}. It isolated {len(high_edges)} high-importance suspicious link(s) "
        f"({laund_in_high} matching confirmed laundering transfers in the dataset)."
    )

    return {
        "target_account_id": target_account_id,
        "full_prob": full_cal_prob,
        "subgraph": sub,
        "edges_df": edges_df,
        "top_features_df": top_features_df,
        "summary": summary,
    }


def plot_gnn_explanation(gnn_exp: Dict[str, Any], max_edges_to_draw: int = 35):
    """
    Draw the local 2-hop transaction network highlighted by GNNExplainer:
      - Gold node: Target account being investigated.
      - Red nodes: Connected suspicious accounts.
      - Thick crimson arrows: Top transaction paths flagged as important by GNNExplainer.
      - Thin gray arrows: Low-importance normal background transfers.
    """
    edges_df = gnn_exp["edges_df"]
    target_id = gnn_exp["target_account_id"]
    node_meta = gnn_exp["subgraph"]["node_meta"]

    fig, ax = plt.subplots(figsize=(9.5, 5.8), dpi=150)
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#0f172a")

    if edges_df.empty:
        ax.text(0.5, 0.5, "No connected edges found in local subgraph.", color="#e2e8f0", ha="center", va="center", fontsize=12)
        ax.axis("off")
        return fig

    # Keep the top important edges so the plot stays crisp and readable
    draw_df = edges_df.head(max_edges_to_draw)
    G = nx.DiGraph()
    for _, r in draw_df.iterrows():
        G.add_edge(
            r["from_account"],
            r["to_account"],
            imp=float(r["gnn_importance"]),
            amt=float(r["amount_paid"]),
            fmt=r["payment_format"],
            is_l=int(r["is_laundering"]),
        )
    if target_id not in G:
        G.add_node(target_id)

    pos = nx.spring_layout(G, seed=42, k=1.15 / max(np.sqrt(len(G.nodes())), 1.0))

    # Color nodes by role
    node_colors = []
    node_sizes = []
    for n in G.nodes():
        if n == target_id:
            node_colors.append("#facc15")  # Gold = Target account
            node_sizes.append(850)
        elif node_meta.get(n, {}).get("is_suspicious", 0) == 1:
            node_colors.append("#ef4444")  # Red = Connected suspicious account
            node_sizes.append(480)
        else:
            node_colors.append("#38bdf8")  # Sky blue = Normal connected account
            node_sizes.append(360)

    # Split edges into low-importance background vs. high-importance GNNExplainer path
    high_e = [(u, v) for u, v, d in G.edges(data=True) if d["imp"] >= 0.50]
    low_e = [(u, v) for u, v, d in G.edges(data=True) if d["imp"] < 0.50]

    if low_e:
        nx.draw_networkx_edges(
            G, pos, edgelist=low_e, ax=ax,
            edge_color="#64748b", width=1.1, alpha=0.45,
            arrows=True, arrowsize=12, connectionstyle="arc3,rad=0.08"
        )
    if high_e:
        high_w = [2.2 + 3.0 * G[u][v]["imp"] for u, v in high_e]
        nx.draw_networkx_edges(
            G, pos, edgelist=high_e, ax=ax,
            edge_color="#f43f5e", width=high_w, alpha=0.95,
            arrows=True, arrowsize=18, connectionstyle="arc3,rad=0.10"
        )

    nx.draw_networkx_nodes(G, pos, ax=ax, node_color=node_colors, node_size=node_sizes, edgecolors="#f8fafc", linewidths=1.4)

    # Show clean short labels on nodes
    labels = {n: (f"★ {n}" if n == target_id else n) for n in G.nodes()}
    nx.draw_networkx_labels(G, pos, labels=labels, ax=ax, font_size=7.5, font_color="#ffffff", font_weight="bold")

    # Legend
    from matplotlib.lines import Line2D
    legend_handles = [
        Line2D([0], [0], marker="o", color="w", label="Target Account", markerfacecolor="#facc15", markersize=10, linestyle="None"),
        Line2D([0], [0], marker="o", color="w", label="Suspicious Neighbor", markerfacecolor="#ef4444", markersize=9, linestyle="None"),
        Line2D([0], [0], marker="o", color="w", label="Legitimate Neighbor", markerfacecolor="#38bdf8", markersize=9, linestyle="None"),
        Line2D([0], [0], color="#f43f5e", lw=3.2, label="GNNExplainer Key Path (>= 50% Imp.)"),
        Line2D([0], [0], color="#64748b", lw=1.4, label="Background Transfer"),
    ]
    ax.legend(handles=legend_handles, loc="upper left", facecolor="#1e293b", edgecolor="#475569", labelcolor="#f8fafc", fontsize=8.2)
    ax.set_title(
        f"GNNExplainer Suspicious Subgraph — {target_id} (GNN Risk: {gnn_exp['full_prob']*100:.1f}%)",
        color="#f8fafc", fontsize=11.5, fontweight="bold", pad=10
    )
    ax.axis("off")
    plt.tight_layout()
    return fig
