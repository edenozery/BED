"""Windowed ball tracker using appearance-embedding similarity + motion gating.

Ported from the original prototype's `bed_pipeline/window_ball_tracker.py` -- the
tracker actually wired into the original `pipeline.py` production entrypoint. Given a
single best-confidence detection per frame (each expected to carry a ResNet
embedding -- see `bed.data_prep.embeddings`, a Phase 2 module), this builds a graph of
feasible transitions gated by max pixel velocity and embedding cosine similarity,
then runs a second-order DP (Viterbi-style) to pick the longest feasible chain. Short
gaps between chosen detections are linearly interpolated.

Unlike `offline_dp_strategy` (full-video, confidence + motion only, scene-cut aware),
this is meant for short clip-length windows and requires embeddings; unlike
`bytetrack_strategy` it considers the whole window rather than only the previous frame.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

from bed.common.detections import Detection
from bed.common.geometry import distance


class WindowedDPTracker:
    def __init__(self, v_max: float = 80.0, gap_max: int = 10, gap_fill_max: int = 5, sim_min: float = 0.5):
        self.v_max = v_max
        self.gap_max = gap_max
        self.gap_fill_max = gap_fill_max
        self.sim_min = sim_min

    def track(self, detections_by_frame: List[List[Detection]], **kwargs) -> List[Optional[Detection]]:
        boxes, _statuses, _stats = self.track_with_stats(detections_by_frame)
        return boxes

    def track_with_stats(
        self, detections_by_frame: List[List[Detection]]
    ) -> Tuple[List[Optional[Detection]], List[str], Dict[str, int]]:
        """Like `track`, but also returns a per-frame status
        ("accepted"|"interpolated"|"removed"|"none") and rejection-reason counts --
        useful for diagnosing why the tracker dropped detections."""
        picked: List[Optional[Detection]] = []
        for candidates in detections_by_frame:
            with_emb = [d for d in candidates if d.embedding is not None]
            picked.append(max(with_emb, key=lambda d: d.conf) if with_emb else None)

        T = len(picked)
        stats = {
            "total_detections": 0,
            "edges_created": 0,
            "accepted": 0,
            "removed": 0,
            "interpolated": 0,
            "rejected_gap": 0,
            "rejected_velocity": 0,
            "rejected_similarity": 0,
        }
        if T == 0:
            return [], [], stats

        nodes = [(i, d) for i, d in enumerate(picked) if d is not None]
        stats["total_detections"] = len(nodes)
        if not nodes:
            return [None] * T, ["none"] * T, stats

        idx_list = [n[0] for n in nodes]
        det_list = [n[1] for n in nodes]
        emb_list = [np.asarray(d.embedding, dtype=np.float32) for d in det_list]
        N = len(nodes)

        feasible = [[False] * N for _ in range(N)]
        has_gap, has_vel, has_sim = [False] * N, [False] * N, [False] * N

        for a in range(N):
            for b in range(a + 1, N):
                gap = idx_list[b] - idx_list[a]
                if gap <= 0 or gap > self.gap_max:
                    continue
                has_gap[a] = has_gap[b] = True

                if distance(det_list[a].center, det_list[b].center) > self.v_max * gap:
                    continue
                has_vel[a] = has_vel[b] = True

                sim = float(
                    np.dot(emb_list[a], emb_list[b])
                    / (np.linalg.norm(emb_list[a]) * np.linalg.norm(emb_list[b]) + 1e-6)
                )
                if sim < self.sim_min:
                    continue
                has_sim[a] = has_sim[b] = True

                feasible[a][b] = True
                stats["edges_created"] += 1

        for a in range(N):
            if not has_gap[a]:
                stats["rejected_gap"] += 1
            elif not has_vel[a]:
                stats["rejected_velocity"] += 1
            elif not has_sim[a]:
                stats["rejected_similarity"] += 1

        # second-order DP: dp[a][b] = length of the best chain ending with edge a->b
        dp = [[-np.inf] * N for _ in range(N)]
        prev = [[-1] * N for _ in range(N)]
        for a in range(N):
            for b in range(a + 1, N):
                if feasible[a][b]:
                    dp[a][b] = 2

        for b in range(N):
            for c in range(b + 1, N):
                if not feasible[b][c]:
                    continue
                best, best_k = -np.inf, -1
                for a in range(b):
                    if dp[a][b] == -np.inf:
                        continue
                    if dp[a][b] + 1 > best:
                        best, best_k = dp[a][b] + 1, a
                if best > dp[b][c]:
                    dp[b][c], prev[b][c] = best, best_k

        end_a, end_b, best_final = -1, -1, -np.inf
        for a in range(N):
            for b in range(a + 1, N):
                if dp[a][b] > best_final:
                    best_final, end_a, end_b = dp[a][b], a, b

        boxes: List[Optional[Detection]] = [None] * T
        statuses: List[str] = ["none"] * T

        if end_a == -1:
            # no feasible edges at all: keep only the first detection
            f0 = idx_list[0]
            boxes[f0], statuses[f0] = det_list[0], "accepted"
            stats["accepted"] += 1
            chain_frames = {f0}
        else:
            chain = {end_a, end_b}
            a, b = end_a, end_b
            while prev[a][b] != -1:
                k = prev[a][b]
                chain.add(k)
                a, b = k, a
            for i in sorted(chain):
                f = idx_list[i]
                boxes[f], statuses[f] = det_list[i], "accepted"
                stats["accepted"] += 1
            chain_frames = {idx_list[i] for i in chain}

        detection_frames = {i for i, d in enumerate(picked) if d is not None}
        for f in detection_frames - chain_frames:
            statuses[f] = "removed"
            stats["removed"] += 1

        for f1, f2 in zip(sorted(chain_frames), sorted(chain_frames)[1:]):
            gap = f2 - f1 - 1
            if gap <= 0 or gap > self.gap_fill_max:
                continue
            b1, b2 = boxes[f1], boxes[f2]
            for j in range(f1 + 1, f2):
                t = (j - f1) / (f2 - f1)
                boxes[j] = Detection(
                    frame=j,
                    cls=b1.cls,
                    x1=b1.x1 * (1 - t) + b2.x1 * t,
                    y1=b1.y1 * (1 - t) + b2.y1 * t,
                    x2=b1.x2 * (1 - t) + b2.x2 * t,
                    y2=b1.y2 * (1 - t) + b2.y2 * t,
                    conf=b1.conf * (1 - t) + b2.conf * t,
                )
                statuses[j] = "interpolated"
                stats["interpolated"] += 1

        return boxes, statuses, stats
