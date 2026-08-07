"""Offline, full-video Viterbi/DP smoother for ball detections.

Ported from the original prototype's `basketball_tracking_linux/batch_smoothing_filter.py`
(`batch_filter_simple.py`'s simpler variant is superseded by this one -- it solved the
same problem with a subset of these cost terms). Given, for every frame, zero or more
candidate ball detections (some real, some false positives; some frames may have
none), this finds the single globally-lowest-cost trajectory through a sliding window
of frames, where cost = unary(confidence) + transition(motion) + fixed costs for the
ball appearing/disappearing. Resets at scene cuts (see `cut_detector.detect_cuts`) so
segments between camera cuts are optimized independently -- a real ball trajectory
does not "jump" across a cut.

Best suited for offline/batch post-processing of a full video's detections, in
contrast to `windowed_dp_strategy` (which also uses appearance embeddings and is
meant for smaller clip windows) and `bytetrack_strategy` (cheap, online, no
lookahead).
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from bed.common.detections import Detection


class OfflineDPTracker:
    def __init__(
        self,
        alpha: float = 1.0,
        lambda_dist: float = 1.0,
        u_miss: float = 0.5,
        t_appear: float = 0.3,
        t_disappear: float = 0.3,
        max_dist: float = 150.0,
        min_confidence: float = 0.1,
        window_size: int = 100,
        overlap: int = 20,
    ):
        self.alpha = alpha
        self.lambda_dist = lambda_dist
        self.u_miss = u_miss
        self.t_appear = t_appear
        self.t_disappear = t_disappear
        self.max_dist = max_dist
        self.min_confidence = min_confidence
        self.window_size = window_size
        self.overlap = overlap

    def _unary_cost(self, det: Optional[Detection], has_detections: bool) -> float:
        if det is None:
            return self.u_miss if has_detections else 0.0
        return self.alpha * (1.0 - det.conf)

    def _transition_cost(self, prev: Optional[Detection], curr: Optional[Detection]) -> float:
        """Cost of moving between two consecutive frames' choices.

        Motion cost is normalized by `max_dist`, so it is dimensionless: a jump of
        exactly `max_dist` costs `lambda_dist`, regardless of video resolution.

        The prototype used raw squared pixels (`lambda_dist * dist**2` with
        lambda_dist=0.01), which is not scale-invariant and was badly miscalibrated
        for 1080p footage. Measured on real video: the ball moves ~20px/frame, so
        following it cost 0.01 * 400 = 4.0 per transition while declaring "no ball"
        cost u_miss=0.5. Denying the ball existed was ~8x cheaper than tracking it,
        and the DP duly returned "no ball" for 29 of 30 frames -- 0.033 accuracy
        against hand-labeled ground truth. Normalizing fixes it to 0.933 and makes
        the default transfer across resolutions instead of silently breaking.
        """
        if prev is None and curr is None:
            return 0.0
        if prev is None:
            return self.t_appear
        if curr is None:
            return self.t_disappear
        dist = float(np.hypot(curr.center[0] - prev.center[0], curr.center[1] - prev.center[1]))
        if dist > self.max_dist:
            return float("inf")
        return self.lambda_dist * (dist / self.max_dist) ** 2

    def _viterbi_window(self, frames: List[Tuple[int, List[Detection]]]) -> List[Tuple[int, Optional[Detection]]]:
        T = len(frames)
        if T == 0:
            return []

        states: List[List[Optional[Detection]]] = []
        for _, dets in frames:
            valid = [d for d in dets if d.conf >= self.min_confidence]
            states.append([None] + valid)  # index 0 = "no ball"

        dp: List[List[float]] = [[self._unary_cost(s, len(states[0]) > 1) for s in states[0]]]
        prev: List[List[int]] = [[-1] * len(states[0])]

        for t in range(1, T):
            has_dets_t = len(states[t]) > 1
            dp_t = [float("inf")] * len(states[t])
            prev_t = [-1] * len(states[t])
            for j, det_j in enumerate(states[t]):
                unary = self._unary_cost(det_j, has_dets_t)
                best_cost, best_k = float("inf"), -1
                for k, det_k in enumerate(states[t - 1]):
                    total = dp[t - 1][k] + self._transition_cost(det_k, det_j) + unary
                    if total < best_cost:
                        best_cost, best_k = total, k
                dp_t[j], prev_t[j] = best_cost, best_k
            dp.append(dp_t)
            prev.append(prev_t)

        best_final = min(range(len(states[T - 1])), key=lambda j: dp[T - 1][j])
        path = [0] * T
        path[T - 1] = best_final
        for t in range(T - 2, -1, -1):
            path[t] = prev[t + 1][path[t + 1]]

        return [(frames[t][0], states[t][path[t]]) for t in range(T)]

    def _process_segment(
        self, detections_by_frame: Dict[int, List[Detection]], start: int, end: int
    ) -> Dict[int, Optional[Detection]]:
        length = end - start + 1
        if length <= 0:
            return {}

        if length <= self.window_size:
            frames = [(f, detections_by_frame.get(f, [])) for f in range(start, end + 1)]
            return dict(self._viterbi_window(frames))

        step = self.window_size - self.overlap
        window_starts = list(range(start, end + 1 - self.window_size + 1, step))
        if window_starts[-1] + self.window_size - 1 < end:
            window_starts.append(end - self.window_size + 1)

        window_results = []
        for win_start in window_starts:
            win_end = min(win_start + self.window_size - 1, end)
            frames = [(f, detections_by_frame.get(f, [])) for f in range(win_start, win_end + 1)]
            window_results.append((win_start, win_end, self._viterbi_window(frames)))

        # Overlapping regions: prefer the window where the frame is more "central"
        # (farther from either edge), since Viterbi paths are least reliable near edges.
        results: Dict[int, Optional[Detection]] = {}
        for frame_num in range(start, end + 1):
            best_result, best_centrality = None, -1
            for win_start, win_end, window_result in window_results:
                if win_start <= frame_num <= win_end:
                    centrality = min(frame_num - win_start, win_end - frame_num)
                    if centrality > best_centrality:
                        best_centrality = centrality
                        best_result = next((d for fn, d in window_result if fn == frame_num), None)
            results[frame_num] = best_result
        return results

    @staticmethod
    def _segments(frame_range: Tuple[int, int], cuts: Set[int]) -> List[Tuple[int, int]]:
        min_frame, max_frame = frame_range
        sorted_cuts = sorted(c for c in cuts if min_frame <= c <= max_frame)
        if not sorted_cuts:
            return [(min_frame, max_frame)]
        segments = []
        current_start = min_frame
        for cut in sorted_cuts:
            if cut > current_start:
                segments.append((current_start, cut - 1))
            current_start = cut + 1
        if current_start <= max_frame:
            segments.append((current_start, max_frame))
        return segments

    def track(
        self,
        detections_by_frame: List[List[Detection]],
        cut_frames: Optional[Sequence[int]] = None,
        **kwargs,
    ) -> List[Optional[Detection]]:
        if not detections_by_frame:
            return []

        by_frame = dict(enumerate(detections_by_frame))
        n = len(detections_by_frame)
        cuts: Set[int] = set(cut_frames or [])

        merged: Dict[int, Optional[Detection]] = {}
        for seg_start, seg_end in self._segments((0, n - 1), cuts):
            merged.update(self._process_segment(by_frame, seg_start, seg_end))

        return [merged.get(i) for i in range(n)]
