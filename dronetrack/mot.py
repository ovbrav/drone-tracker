"""Standard multi-object tracking scores (CLEAR-MOT and IDF1), written out so they're easy to read.

- MOTA = 1 - (misses + false positives + ID switches) / ground-truth boxes
- ID switch: a true drone gets matched to a different track ID than last time it was matched
- IDF1: the share of boxes that carry the *right* ID, after the best one-to-one pairing
  of true drones to track IDs over the whole video. The headline "ID stability" number.
- IDs per drone: how many different track IDs each true drone was given (ideal 1.0)
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np
from scipy.optimize import linear_sum_assignment


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU between (N, 4) and (M, 4) xyxy boxes."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


class MOTAccumulator:
    """Feed it frames of ground truth and predictions; read `.summary()`.

    gt: (N, 5) [x1, y1, x2, y2, gt_id]; pred: (M, 5+) [x1, y1, x2, y2, track_id, ...]
    """

    def __init__(self, iou_thresh: float = 0.3):
        # 0.3, not the usual 0.5: for a 15-pixel drone, a 2-pixel offset already drops IoU below 0.5.
        self.thr = iou_thresh
        self.n_gt = self.n_pred = self.tp = self.fp = self.fn = self.idsw = 0
        self.last_match: dict[int, int] = {}
        self.pair_counts: dict[tuple[int, int], int] = defaultdict(int)
        self.gt_frames: dict[int, int] = defaultdict(int)
        self.gt_tracked: dict[int, int] = defaultdict(int)
        self.ids_per_gt: dict[int, set] = defaultdict(set)
        self.pred_ids: set = set()

    def update(self, gt: np.ndarray, pred: np.ndarray) -> None:
        gt = np.asarray(gt, dtype=np.float64).reshape(-1, 5)
        pred = np.asarray(pred, dtype=np.float64)
        pred = pred.reshape(-1, pred.shape[1] if pred.ndim == 2 and pred.size else 5)
        self.n_gt += len(gt)
        self.n_pred += len(pred)
        gids = gt[:, 4].astype(int)
        pids = pred[:, 4].astype(int)
        self.pred_ids.update(pids.tolist())
        for g in gids:
            self.gt_frames[g] += 1
        iou = iou_matrix(gt[:, :4], pred[:, :4])
        # IDF1 counts: every gt/pred pair that overlaps enough in this frame
        for i, j in zip(*np.where(iou >= self.thr), strict=True):
            self.pair_counts[(gids[i], pids[j])] += 1

        # CLEAR-MOT: keep last frame's pairings when still valid, then Hungarian for the rest
        matches = []
        used_g, used_p = set(), set()
        pid_to_col = {p: j for j, p in enumerate(pids)}
        for i, g in enumerate(gids):
            p = self.last_match.get(g)
            j = pid_to_col.get(p)
            if j is not None and j not in used_p and iou[i, j] >= self.thr:
                matches.append((i, j))
                used_g.add(i)
                used_p.add(j)
        rest_g = [i for i in range(len(gids)) if i not in used_g]
        rest_p = [j for j in range(len(pids)) if j not in used_p]
        if rest_g and rest_p:
            sub = iou[np.ix_(rest_g, rest_p)]
            r, c = linear_sum_assignment(-sub)
            for a, b in zip(r, c, strict=True):
                if sub[a, b] >= self.thr:
                    matches.append((rest_g[a], rest_p[b]))
        for i, j in matches:
            g, p = gids[i], pids[j]
            if g in self.last_match and self.last_match[g] != p:
                self.idsw += 1
            self.last_match[g] = p
            self.gt_tracked[g] += 1
            self.ids_per_gt[g].add(p)
        self.tp += len(matches)
        self.fn += len(gids) - len(matches)
        self.fp += len(pids) - len(matches)

    def summary(self) -> dict:
        gts = sorted(self.gt_frames)
        preds = sorted(self.pred_ids)
        idtp = 0
        if gts and preds:
            gi = {g: k for k, g in enumerate(gts)}
            pi = {p: k for k, p in enumerate(preds)}
            m = np.zeros((len(gts), len(preds)))
            for (g, p), c in self.pair_counts.items():
                m[gi[g], pi[p]] = c
            r, c = linear_sum_assignment(-m)
            idtp = int(m[r, c].sum())
        n_gt, n_pred = max(self.n_gt, 1), self.n_pred
        mostly = sum(1 for g in gts if self.gt_tracked[g] / self.gt_frames[g] >= 0.8)
        return {
            "gt_drones": len(gts),
            "gt_boxes": self.n_gt,
            "MOTA": 1 - (self.fn + self.fp + self.idsw) / n_gt,
            "IDF1": 2 * idtp / (self.n_gt + n_pred) if (self.n_gt + n_pred) else 0.0,
            "ID_switches": self.idsw,
            "IDs_per_drone": float(np.mean([len(self.ids_per_gt[g]) or 0 for g in gts])) if gts else 0.0,
            "recall": self.tp / n_gt,
            "precision": self.tp / max(self.tp + self.fp, 1),
            "mostly_tracked": mostly / max(len(gts), 1),
            "false_tracks": len([p for p in preds if not any(k[1] == p for k in self.pair_counts)]),
        }


def merge(summaries: list[dict], accs: list[MOTAccumulator]) -> dict:
    """Pool several sequences into one score (sums counts, not averages of ratios)."""
    big = MOTAccumulator(accs[0].thr)
    offset = 0
    for a in accs:
        for k in ("n_gt", "n_pred", "tp", "fp", "fn", "idsw"):
            setattr(big, k, getattr(big, k) + getattr(a, k))
        # keep IDs distinct across sequences
        for (g, p), c in a.pair_counts.items():
            big.pair_counts[(g + offset, p + offset)] += c
        for g, c in a.gt_frames.items():
            big.gt_frames[g + offset] += c
        for g, c in a.gt_tracked.items():
            big.gt_tracked[g + offset] += c
        for g, s in a.ids_per_gt.items():
            big.ids_per_gt[g + offset] |= {p + offset for p in s}
        big.pred_ids |= {p + offset for p in a.pred_ids}
        offset += 100000
    return big.summary()
