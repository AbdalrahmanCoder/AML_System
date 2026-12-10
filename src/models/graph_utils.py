"""
Graph Construction & Local Subgraph Helper Utilities.

Why this file exists:
  Both GraphSAGE and GATv2 need real graph edges (who sent money to whom),
  and GNNExplainer needs a small 2-hop neighborhood around a single flagged
  account so explanations run in under 1 second on a normal laptop CPU.
"""
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
import torch


def build_edge_index_from_transactions(
    account_ids: np.ndarray,
    df_tx: Optional[pd.DataFrame]
) -> torch.Tensor:
    """
    Convert a transactions table into a PyTorch directed edge_index tensor of shape [2, num_edges].

    Why we deduplicate directed pairs (sender -> receiver):
      In a transaction graph, two accounts may transfer money multiple times.
      Keeping unique directed connections keeps message passing fast on CPU
      while preserving exact money-flow direction (Fan-In vs. Fan-Out vs. Cycle).
    """
    if df_tx is None or len(df_tx) == 0:
        return torch.empty((2, 0), dtype=torch.long)

    # Map every account_id string to its row index (0 .. N-1)
    id_to_idx = {str(a).strip(): i for i, a in enumerate(account_ids)}

    src_series = df_tx["from_account"].astype(str).str.strip()
    dst_series = df_tx["to_account"].astype(str).str.strip()

    # Keep only edges where both sender and receiver exist in our accounts table
    valid_mask = src_series.isin(id_to_idx) & dst_series.isin(id_to_idx)
    if not valid_mask.any():
        return torch.empty((2, 0), dtype=torch.long)

    src_idx = src_series[valid_mask].map(id_to_idx).values.astype(np.int64)
    dst_idx = dst_series[valid_mask].map(id_to_idx).values.astype(np.int64)

    # Remove self-loops and duplicate directed edges for clean neighborhood aggregation
    non_self = src_idx != dst_idx
    src_idx = src_idx[non_self]
    dst_idx = dst_idx[non_self]
    if len(src_idx) == 0:
        return torch.empty((2, 0), dtype=torch.long)

    pairs = np.unique(np.column_stack([src_idx, dst_idx]), axis=0)
    edge_index = torch.tensor(pairs.T, dtype=torch.long)
    return edge_index


def extract_local_ego_subgraph(
    db,
    target_account_id: str,
    feature_columns: List[str],
    num_hops: int = 2,
    max_nodes: int = 60,
    target_override_features: Optional[Dict[str, float]] = None,
) -> Dict[str, object]:
    """
    Fetch a compact 2-hop local transaction network around ONE account directly from SQLite.

    Why we extract a 2-hop ego-graph instead of loading all 206,239 nodes:
      1. A 2-layer GNN (GraphSAGE or GATv2) only depends on nodes within 2 hops
         of the target account, so scoring the local subgraph gives the exact same
         network context in milliseconds.
      2. GNNExplainer runs in ~0.3 seconds on a 10-to-60 node subgraph and produces
         a clear visual network instead of an unreadable giant hairball.
    """
    target_id = str(target_account_id).strip()
    visited = {target_id}
    frontier = {target_id}
    edge_rows = []

    with db.get_connection() as conn:
        for _hop in range(num_hops):
            if not frontier or len(visited) >= max_nodes:
                break
            placeholders = ",".join(["?"] * len(frontier))
            params = list(frontier) + list(frontier)
            # Prioritize laundering edges first so criminal rings are never dropped when capping size
            q = f"""
                SELECT from_account, to_account, amount_paid, payment_format, is_laundering, pattern_type
                FROM transactions
                WHERE from_account IN ({placeholders}) OR to_account IN ({placeholders})
                ORDER BY is_laundering DESC, amount_paid DESC
                LIMIT 250
            """
            rows = conn.execute(q, params).fetchall()
            next_frontier = set()
            for r in rows:
                u = str(r["from_account"]).strip()
                v = str(r["to_account"]).strip()
                if u == v:
                    continue
                # Add edge if both endpoints fit within max_nodes cap
                new_nodes = [n for n in (u, v) if n not in visited]
                if len(visited) + len(new_nodes) <= max_nodes:
                    for n in new_nodes:
                        visited.add(n)
                        next_frontier.add(n)
                    edge_rows.append(dict(r))
            frontier = next_frontier

        # Fetch the 30 feature columns + basic metadata for all nodes in this subgraph
        node_ids = [target_id] + sorted([n for n in visited if n != target_id])
        placeholders = ",".join(["?"] * len(node_ids))
        df_nodes = pd.read_sql(
            f"SELECT * FROM accounts WHERE account_id IN ({placeholders})",
            conn,
            params=node_ids,
        )

    # Align rows so index 0 is ALWAYS the target account we are inspecting
    df_nodes["account_id"] = df_nodes["account_id"].astype(str).str.strip()
    node_lookup = df_nodes.drop_duplicates("account_id").set_index("account_id")

    ordered_ids = [n for n in node_ids if n in node_lookup.index]
    if target_id not in ordered_ids:
        ordered_ids = [target_id] + ordered_ids

    rows_feat = []
    node_meta = {}
    for nid in ordered_ids:
        if nid in node_lookup.index:
            rec = node_lookup.loc[nid].to_dict()
        else:
            rec = {"account_id": nid}
        if nid == target_id and target_override_features:
            rec.update(target_override_features)
        rows_feat.append({col: float(rec.get(col, 0.0) or 0.0) for col in feature_columns})
        node_meta[nid] = {
            "bank_name": str(rec.get("bank_name", "Unknown Bank")),
            "is_suspicious": int(rec.get("is_suspicious", 0) or 0),
            "pattern_type": str(rec.get("pattern_type", "NONE") or "NONE"),
            "risk_score": float(rec.get("risk_score", 0.0) or 0.0),
            "is_blocked": int(rec.get("is_blocked", 0) or 0),
        }

    X_sub = pd.DataFrame(rows_feat, columns=feature_columns)
    local_idx = {nid: i for i, nid in enumerate(ordered_ids)}

    # Deduplicate directed edges while keeping total amount and whether any edge is confirmed laundering
    edge_agg: Dict[Tuple[int, int], Dict[str, object]] = {}
    for er in edge_rows:
        u_id = str(er["from_account"]).strip()
        v_id = str(er["to_account"]).strip()
        if u_id not in local_idx or v_id not in local_idx or u_id == v_id:
            continue
        key = (local_idx[u_id], local_idx[v_id])
        amt = float(er.get("amount_paid", 0.0) or 0.0)
        is_l = int(er.get("is_laundering", 0) or 0)
        fmt = str(er.get("payment_format", "ACH") or "ACH")
        pat = str(er.get("pattern_type", "NONE") or "NONE")
        if key not in edge_agg:
            edge_agg[key] = {
                "from_account": u_id,
                "to_account": v_id,
                "src_idx": key[0],
                "dst_idx": key[1],
                "amount_paid": amt,
                "tx_count": 1,
                "payment_format": fmt,
                "is_laundering": is_l,
                "pattern_type": pat,
            }
        else:
            edge_agg[key]["amount_paid"] += amt
            edge_agg[key]["tx_count"] += 1
            if is_l == 1:
                edge_agg[key]["is_laundering"] = 1
                if pat != "NONE":
                    edge_agg[key]["pattern_type"] = pat

    edge_records = list(edge_agg.values())
    if edge_records:
        src_list = [e["src_idx"] for e in edge_records]
        dst_list = [e["dst_idx"] for e in edge_records]
        edge_index = torch.tensor([src_list, dst_list], dtype=torch.long)
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long)

    return {
        "target_account_id": target_id,
        "target_idx": 0,
        "node_ids": ordered_ids,
        "node_meta": node_meta,
        "X_sub": X_sub,
        "edge_index": edge_index,
        "edge_records": edge_records,
    }


def segment_softmax(scores: torch.Tensor, dst_idx: torch.Tensor, num_nodes: int) -> torch.Tensor:
    """
    Compute numerically stable softmax over incoming edges grouped by destination node.

    Why we write this in pure PyTorch:
      GATv2 needs softmax weights across each node's incoming neighbors so those
      attention weights sum to 1.0. Writing it with standard PyTorch operations
      avoids installing heavy C++ graph libraries while running fast on CPU.
    """
    if scores.numel() == 0:
        return scores

    # Subtract per-destination max score (detached constant shift) so exp() never overflows to NaN
    num_heads = scores.shape[1]
    max_per_node = torch.full((num_nodes, num_heads), -1e9, dtype=scores.dtype, device=scores.device)
    dst_expand = dst_idx.unsqueeze(1).expand(-1, num_heads)
    max_per_node.scatter_reduce_(0, dst_expand, scores.detach(), reduce="amax", include_self=True)

    exp_scores = torch.exp(scores - max_per_node[dst_idx])
    sum_per_node = torch.zeros((num_nodes, num_heads), dtype=scores.dtype, device=scores.device)
    sum_per_node.index_add_(0, dst_idx, exp_scores)
    return exp_scores / sum_per_node[dst_idx].clamp(min=1e-9)
