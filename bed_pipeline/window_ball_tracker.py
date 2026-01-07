"""
Windowed ball tracker with appearance-based clustering and smooth path selection.

Given per-frame detections (at most one per frame) with boxes, confidences,
and 512-D embeddings, this tracker:
1) Builds a feasible graph of detections under motion / appearance constraints.
2) Runs a second-order DP (Viterbi-style) to pick the highest-scoring path.
3) Outputs per-frame boxes and statuses, optionally interpolating short gaps.

Returned statuses per frame:
  - "accepted"      : detection is on the chosen track
  - "interpolated"  : filled between accepted detections (within gap_fill_max)
  - "removed"       : detection existed but was not chosen
  - "none"          : no detection and not filled
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple
import numpy as np
import logging


@dataclass
class TrackDet:
    frame_idx: int
    box: Optional[Tuple[int, int, int, int, float]]  # x1,y1,x2,y2,conf
    embedding: Optional[np.ndarray]                  # expected L2-normalized


def _box_to_state(box: Tuple[int, int, int, int, float]) -> np.ndarray:
    x1, y1, x2, y2, _ = box
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    w = x2 - x1
    h = y2 - y1
    return np.array([cx, cy, w, h], dtype=np.float32)


def _state_to_box(state: np.ndarray, conf: float) -> Tuple[int, int, int, int, float]:
    cx, cy, w, h = state
    x1 = int(cx - w / 2)
    y1 = int(cy - h / 2)
    x2 = int(cx + w / 2)
    y2 = int(cy + h / 2)
    return x1, y1, x2, y2, conf


def track_window(
    detections: List[TrackDet],
    fps: float,
    v_max: float,
    gap_max: int,
    gap_fill_max: int,
    sim_min: float,
) -> Tuple[List[Optional[Tuple[int, int, int, int, float]]], List[str], dict]:
    """
    Run windowed tracking on a sequence of detections for a single clip.

    Args:
        detections: list length T with TrackDet (frame_idx must be contiguous starting at 0)
        fps: frames per second
        v_max: max speed (pixels per frame)
        gap_max: max frame gap to connect detections
        gap_fill_max: max frame gap to interpolate (<= gap_max)
        sim_min: minimum cosine similarity for an edge
    Returns:
        boxes: list length T of boxes or None
        statuses: list length T of {"accepted","interpolated","removed","none"}
    """

    T = len(detections)
    if T == 0:
        return [], []

    # Statistics tracking
    stats = {
        'total_detections': 0,
        'rejected_gap': 0,
        'rejected_velocity': 0,
        'rejected_similarity': 0,
        'edges_created': 0,
        'accepted': 0,
        'removed': 0,
        'interpolated': 0,
        # For rejected detections: why they couldn't connect to accepted path
        'removed_no_edge_to_accepted': 0,
        'removed_failed_velocity_to_accepted': 0,
        'removed_failed_similarity_to_accepted': 0,
    }

    # Gather nodes (only frames with detections)
    nodes = []
    for i, det in enumerate(detections):
        if det.box is None or det.embedding is None:
            continue
        state = _box_to_state(det.box)
        nodes.append((i, state, det.box[4], det.embedding))
        stats['total_detections'] += 1

    if len(nodes) < 1:
        return [None] * T, ["none"] * T, stats

    # Precompute feasibility (constraints only)
    idx_list = [n[0] for n in nodes]
    state_list = [n[1] for n in nodes]
    conf_list = [n[2] for n in nodes]
    emb_list = [n[3] for n in nodes]

    N = len(nodes)
    feasible = [[False] * N for _ in range(N)]
    # Track per-detection: which constraints prevent it from having edges
    # has_valid_edge_gap[a] = True if detection a has at least one edge that passes gap check
    # has_valid_edge_velocity[a] = True if detection a has at least one edge that passes gap+velocity
    # has_valid_edge_similarity[a] = True if detection a has at least one edge that passes all constraints
    has_valid_edge_gap = [False] * N
    has_valid_edge_velocity = [False] * N
    has_valid_edge_similarity = [False] * N
    
    # Check all pairs
    for a in range(N):
        for b in range(a + 1, N):
            i = idx_list[a]
            j = idx_list[b]
            gap = j - i
            if gap <= 0 or gap > gap_max:
                continue  # Gap check failed, but don't count as rejection yet
            has_valid_edge_gap[a] = True
            has_valid_edge_gap[b] = True
            
            c_i = state_list[a][:2]
            c_j = state_list[b][:2]
            dist = np.linalg.norm(c_j - c_i)
            if dist > v_max * gap:
                continue  # Velocity check failed
            has_valid_edge_velocity[a] = True
            has_valid_edge_velocity[b] = True
            
            sim = float(np.dot(emb_list[a], emb_list[b]) / (np.linalg.norm(emb_list[a]) * np.linalg.norm(emb_list[b]) + 1e-6))
            if sim < sim_min:
                continue  # Similarity check failed
            has_valid_edge_similarity[a] = True
            has_valid_edge_similarity[b] = True
            
            feasible[a][b] = True
            stats['edges_created'] += 1
    
    # Count detections rejected by each constraint
    # A detection is rejected by gap if it has no edges that pass gap check
    # A detection is rejected by velocity if it has edges that pass gap but none that pass velocity
    # A detection is rejected by similarity if it has edges that pass velocity but none that pass similarity
    for a in range(N):
        if not has_valid_edge_gap[a]:
            stats['rejected_gap'] += 1
        elif not has_valid_edge_velocity[a]:
            stats['rejected_velocity'] += 1
        elif not has_valid_edge_similarity[a]:
            stats['rejected_similarity'] += 1
    
    # Check for disconnected components (detections that can't be reached from others due to gap_max)
    # This helps explain why some detections are excluded even with relaxed constraints
    if stats['edges_created'] == 0:
        logging.warning(f"  No edges created! All detections are isolated (gap_max={gap_max} may be too small)")
    elif stats['edges_created'] < N - 1:
        # If we have N nodes and they're all connected, we need at least N-1 edges
        # Having fewer suggests disconnected components
        max_possible_edges = N * (N - 1) // 2
        edge_ratio = stats['edges_created'] / max_possible_edges if max_possible_edges > 0 else 0
        if edge_ratio < 0.1:  # Less than 10% of possible edges
            logging.warning(
                f"  Sparse graph: {stats['edges_created']:,} edges out of {max_possible_edges:,} possible "
                f"({100*edge_ratio:.1f}%). This suggests disconnected components due to gap_max={gap_max}."
            )

    # Node scores
    # DP with second-order smoothness
    dp = [[-np.inf] * N for _ in range(N)]
    prev = [[-1] * N for _ in range(N)]

    # init for pairs (len 2)
    for a in range(N):
        for b in range(a + 1, N):
            if feasible[a][b]:
                dp[a][b] = 2
                prev[a][b] = -1

    # transitions
    for b in range(N):
        for c in range(b + 1, N):
            if not feasible[b][c]:
                continue
            best = -np.inf
            best_k = -1
            for a in range(b):
                if dp[a][b] == -np.inf:
                    continue
                length = dp[a][b] + 1
                if length > best:
                    best = length
                    best_k = a
            if best > dp[b][c]:
                dp[b][c] = best
                prev[b][c] = best_k

    # find best end
    end_a, end_b = -1, -1
    best_final = -np.inf
    for a in range(N):
        for b in range(a + 1, N):
            if dp[a][b] > best_final:
                best_final = dp[a][b]
                end_a, end_b = a, b

    if end_a == -1:
        if len(nodes) == 0:
            return [None] * T, ["none"] * T, stats
        first_idx = idx_list[0]
        boxes = [None] * T
        statuses = ["none"] * T
        boxes[first_idx] = _state_to_box(state_list[0], conf_list[0])
        statuses[first_idx] = "accepted"
        stats['accepted'] += 1
        # Mark all other detections as removed and analyze why
        detection_frames = {i for i, d in enumerate(detections) if d.box is not None}
        accepted_frames = {first_idx}
        accepted_node_indices = {0}  # Only first node is accepted
        
        for f in detection_frames - accepted_frames:
            statuses[f] = "removed"
            stats['removed'] += 1
            
            # Find the node index for this rejected frame
            rejected_node_idx = None
            for node_idx, (node_frame_idx, _, _, _) in enumerate(nodes):
                if node_frame_idx == f:
                    rejected_node_idx = node_idx
                    break
            
            if rejected_node_idx is not None and rejected_node_idx > 0:
                # Check if this rejected detection could connect to the accepted detection
                a_idx = 0  # accepted node
                b_idx = rejected_node_idx
                
                i = idx_list[a_idx]
                j = idx_list[b_idx]
                gap = abs(j - i)
                
                can_connect = False
                failed_velocity = False
                failed_similarity = False
                
                if gap > 0 and gap <= gap_max:
                    c_i = state_list[a_idx][:2]
                    c_j = state_list[b_idx][:2]
                    dist = np.linalg.norm(c_j - c_i)
                    
                    if dist <= v_max * gap:
                        sim = float(np.dot(emb_list[a_idx], emb_list[b_idx]) / (np.linalg.norm(emb_list[a_idx]) * np.linalg.norm(emb_list[b_idx]) + 1e-6))
                        if sim >= sim_min:
                            can_connect = True
                        else:
                            failed_similarity = True
                    else:
                        failed_velocity = True
                
                if not can_connect:
                    stats['removed_no_edge_to_accepted'] += 1
                    if failed_velocity:
                        stats['removed_failed_velocity_to_accepted'] += 1
                    if failed_similarity:
                        stats['removed_failed_similarity_to_accepted'] += 1
        
        return boxes, statuses, stats

    # backtrack
    chain = []
    a, b = end_a, end_b
    chain.append(b)
    chain.append(a)
    while prev[a][b] != -1:
        k = prev[a][b]
        chain.append(k)
        a, b = k, a
    chain = sorted(set(chain))

    boxes = [None] * T
    statuses = ["none"] * T
    for idx in chain:
        f = idx_list[idx]
        boxes[f] = _state_to_box(state_list[idx], conf_list[idx])
        statuses[f] = "accepted"
        stats['accepted'] += 1

    # mark removed and analyze why they were rejected
    detection_frames = {i for i, d in enumerate(detections) if d.box is not None}
    accepted_frames = {idx_list[i] for i in chain}
    accepted_node_indices = set(chain)  # Node indices in the graph
    
    for f in detection_frames - accepted_frames:
        statuses[f] = "removed"
        stats['removed'] += 1
        
        # Find the node index for this rejected frame
        rejected_node_idx = None
        for node_idx, (node_frame_idx, _, _, _) in enumerate(nodes):
            if node_frame_idx == f:
                rejected_node_idx = node_idx
                break
        
        if rejected_node_idx is not None:
            # Check if this rejected detection could connect to any accepted detection
            can_connect = False
            failed_velocity = False
            failed_similarity = False
            
            for accepted_node_idx in accepted_node_indices:
                # Check if there's a valid edge between rejected and accepted
                a_idx = min(rejected_node_idx, accepted_node_idx)
                b_idx = max(rejected_node_idx, accepted_node_idx)
                
                if a_idx == b_idx:
                    continue
                
                i = idx_list[a_idx]
                j = idx_list[b_idx]
                gap = abs(j - i)
                
                if gap <= 0 or gap > gap_max:
                    continue
                
                c_i = state_list[a_idx][:2]
                c_j = state_list[b_idx][:2]
                dist = np.linalg.norm(c_j - c_i)
                
                if dist > v_max * gap:
                    failed_velocity = True
                    continue
                
                sim = float(np.dot(emb_list[a_idx], emb_list[b_idx]) / (np.linalg.norm(emb_list[a_idx]) * np.linalg.norm(emb_list[b_idx]) + 1e-6))
                if sim < sim_min:
                    failed_similarity = True
                    continue
                
                can_connect = True
                break
            
            if not can_connect:
                stats['removed_no_edge_to_accepted'] += 1
                if failed_velocity:
                    stats['removed_failed_velocity_to_accepted'] += 1
                if failed_similarity:
                    stats['removed_failed_similarity_to_accepted'] += 1

    # interpolate short gaps
    sorted_acc = sorted(list(accepted_frames))
    for k in range(len(sorted_acc) - 1):
        f1 = sorted_acc[k]
        f2 = sorted_acc[k + 1]
        gap = f2 - f1 - 1
        if gap <= 0 or gap > gap_fill_max:
            continue
        box1 = boxes[f1]
        box2 = boxes[f2]
        if box1 is None or box2 is None:
            continue
        s1 = _box_to_state(box1)
        s2 = _box_to_state(box2)
        for j in range(f1 + 1, f2):
            t = (j - f1) / (f2 - f1)
            interp_state = s1 * (1 - t) + s2 * t
            conf = box1[4] * (1 - t) + box2[4] * t
            boxes[j] = _state_to_box(interp_state, conf)
            statuses[j] = "interpolated"
            stats['interpolated'] += 1

    return boxes, statuses, stats


