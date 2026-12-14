"""
Threshold and threshold-free metrics where every pixel counts with a weight.

weights = 1 everywhere  -> ordinary F1 / IoU / precision / recall / AP (what torchmetrics gave before).
weights = confidence    -> the 'soft' evaluation: a gain pixel counts as much as its confidence (0.5 ... 1.0), so missing a
                           95 %-confidence gain pixel costs more than missing a 55 % one. Background pixels count 1.
The weights are exactly the ones the soft loss uses (losses.pixel_weights).

Boundary metrics (BoundaryAccumulator) work on the 2D binary masks of each tile instead.
"""

import numpy as np
import torch
from config import BOUNDARY_TOLERANCES, PIXEL_M
from scipy import ndimage as ndi


def _div(a, b):
    return float(a / b) if b > 0 else 0.0


def weighted_average_precision(p, t, w):
    """Step-wise average precision (same definition as sklearn / torchmetrics) with per-pixel weights."""
    p, t, w = p.double(), t.double(), w.double()
    total_pos = (t * w).sum()
    if total_pos <= 0:
        return 0.0
    order = torch.argsort(p, descending=True)
    p, t, w = p[order], t[order], w[order]
    tp = torch.cumsum(t * w, 0)
    fp = torch.cumsum((1 - t) * w, 0)
    last = torch.cat(
        [p[1:] != p[:-1], torch.ones(1, dtype=torch.bool)]
    )  # one point per distinct score
    tp, fp = tp[last], fp[last]
    precision = tp / (tp + fp).clamp(min=1e-12)
    recall = tp / tp[-1]
    prev = torch.cat([torch.zeros(1, dtype=recall.dtype), recall[:-1]])
    return float(((recall - prev) * precision).sum())


def summarise(samples, threshold, weighted):
    """samples: list of (probs, targets, weights) 1-D CPU tensors, one per tile (valid pixels only).
    Returns f1, iou, precision, recall (pooled over all tiles, probs > threshold), ap (pooled), map (mean of per-tile AP over
    tiles that contain gain) and prevalence (weighted share of gain = the AP of a random scorer).
    """
    keys = ("f1", "iou", "precision", "recall", "ap", "map", "prevalence")
    if not samples:
        return dict.fromkeys(keys, 0.0)
    p = torch.cat([s[0] for s in samples]).double()
    t = torch.cat([s[1] for s in samples]).double()
    w = torch.cat([s[2] for s in samples]).double() if weighted else torch.ones_like(p)
    pred = (p > threshold).double()
    tp = (w * t * pred).sum()
    fp = (w * (1 - t) * pred).sum()
    fn = (w * t * (1 - pred)).sum()
    tile_ap = [
        weighted_average_precision(sp, st, sw if weighted else torch.ones_like(sp))
        for sp, st, sw in samples
        if st.any()
    ]
    return {
        "f1": _div(2 * tp, 2 * tp + fp + fn),
        "iou": _div(tp, tp + fp + fn),
        "precision": _div(tp, tp + fp),
        "recall": _div(tp, tp + fn),
        "ap": weighted_average_precision(p, t, w),
        "map": sum(tile_ap) / len(tile_ap) if tile_ap else 0.0,
        "prevalence": _div((w * t).sum(), w.sum()),
    }


#   bf1_{t}px    Boundary F1: a boundary pixel counts as matched if the other mask's boundary is within t pixels.
#                Pooled over tiles, so tiles without gain do not skew it.
#   biou_{t}px   Boundary IoU: IoU of the parts of each mask within t pixels of its own boundary (inside the mask).
#   assd_m       Average symmetric surface distance in metres, mean over tiles where BOTH masks have a boundary.
#   hd95_m       95th-percentile Hausdorff distance in metres, same tiles.
#   dist_tiles   Number of tiles assd_m / hd95_m are based on.


def _near_invalid(valid, iterations=1):
    invalid = ~valid
    if not invalid.any():
        return np.zeros_like(valid)
    return ndi.binary_dilation(invalid, iterations=iterations)


def _boundary(mask, valid):
    """Inner boundary pixels of mask."""
    edge = mask & ~ndi.binary_erosion(mask, border_value=1)
    return edge & ~_near_invalid(valid)


def _band(mask, valid, d):
    """Mask pixels within d pixels of the mask's boundary."""
    if not mask.any():
        return mask
    padded = np.pad(mask, 1, constant_values=True)  # the tile edge is not a boundary
    inside = ndi.distance_transform_edt(padded)[1:-1, 1:-1]
    return mask & (inside <= d) & ~_near_invalid(valid, d)


def _dist_to(boundary):
    """Distance in pixels from every pixel to the nearest boundary pixel (inf if there is none)."""
    if not boundary.any():
        return np.full(boundary.shape, np.inf)
    return ndi.distance_transform_edt(~boundary)


class BoundaryAccumulator:
    def __init__(self, tolerances=BOUNDARY_TOLERANCES, pixel_m=PIXEL_M):
        self.tol = tuple(tolerances)
        self.pixel_m = pixel_m
        self.pred_total = 0
        self.gt_total = 0
        self.pred_hit = {t: 0 for t in self.tol}
        self.gt_hit = {t: 0 for t in self.tol}
        self.inter = {t: 0 for t in self.tol}
        self.union = {t: 0 for t in self.tol}
        self.assd = []
        self.hd95 = []

    def add(self, pred, gt, valid):
        pred, gt, valid = (np.asarray(a).astype(bool) for a in (pred, gt, valid))
        pred, gt = pred & valid, gt & valid
        pb, gb = _boundary(pred, valid), _boundary(gt, valid)
        d_to_gt, d_to_pred = _dist_to(gb), _dist_to(pb)

        self.pred_total += int(pb.sum())
        self.gt_total += int(gb.sum())
        for t in self.tol:
            self.pred_hit[t] += int((pb & (d_to_gt <= t)).sum())
            self.gt_hit[t] += int((gb & (d_to_pred <= t)).sum())
            bp, bg = _band(pred, valid, t), _band(gt, valid, t)
            self.inter[t] += int((bp & bg).sum())
            self.union[t] += int((bp | bg).sum())

        if pb.any() and gb.any():
            dp, dg = d_to_gt[pb], d_to_pred[gb]
            self.assd.append(float(np.concatenate([dp, dg]).mean()))
            self.hd95.append(float(max(np.percentile(dp, 95), np.percentile(dg, 95))))

    def result(self):
        nan = float("nan")
        out = {}
        for t in self.tol:
            p = self.pred_hit[t] / self.pred_total if self.pred_total else nan
            r = self.gt_hit[t] / self.gt_total if self.gt_total else nan
            out[f"bf1_{t}px"] = (
                2 * p * r / (p + r)
                if p + r > 0
                else (0.0 if p == p and r == r else nan)
            )
            out[f"biou_{t}px"] = self.inter[t] / self.union[t] if self.union[t] else nan
        out["assd_m"] = float(np.mean(self.assd)) * self.pixel_m if self.assd else nan
        out["hd95_m"] = float(np.mean(self.hd95)) * self.pixel_m if self.hd95 else nan
        out["dist_tiles"] = float(len(self.assd))
        return out
