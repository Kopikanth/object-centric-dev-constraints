"""Metrics and visualisation helpers for evaluating STEVE on DAVIS-style data.

Everything here is plain numpy/PIL so it can be tested without a GPU.

Conventions
-----------
gt   : int array [T, H, W]; 0 = background, 1..K = ground-truth objects.
pred : int array [T, H, W]; slot index (argmax of the slot-attention masks), 0..S-1.
"""
import numpy as np
from PIL import Image, ImageDraw
from scipy.special import comb


# --------------------------------------------------------------------------- ARI
def compute_ari(table):
    """Adjusted Rand index from a contingency table (r, s).

    Same formula as `compute_ari` in the authors' `ari.py` (copied so this module
    does not need torch)."""
    a = table.sum(axis=1)
    b = table.sum(axis=0)
    n = a.sum()

    comb_a = comb(a, 2).sum()
    comb_b = comb(b, 2).sum()
    comb_n = comb(n, 2)
    comb_table = comb(table, 2).sum()

    if comb_b == comb_a == comb_n == comb_table:
        return 1.0  # the perfect case
    return (comb_table - comb_a * comb_b / comb_n) / (0.5 * (comb_a + comb_b) - (comb_a * comb_b) / comb_n)


def fg_ari_episode(gt, pred, num_slots):
    """Foreground ARI of one episode (all frames pooled), as in the authors' video evaluation.

    Only pixels that belong to a ground-truth object are used (background ignored).
    Returns (ari, n_objects) or (None, 0) if the episode has fewer than 2 foreground pixels
    (the authors' code would return a spurious 1.0 there, so such episodes are skipped)."""
    fg = gt > 0
    if fg.sum() < 2:
        return None, 0
    ids = np.unique(gt[fg])
    remap = np.zeros(int(gt.max()) + 1, dtype=np.int64)
    remap[ids] = np.arange(len(ids))
    rows = remap[gt[fg]]
    cols = pred[fg].astype(np.int64)
    table = np.bincount(rows * num_slots + cols, minlength=len(ids) * num_slots).reshape(len(ids), num_slots)
    return float(compute_ari(table)), int(len(ids))


# --------------------------------------------------------------------------- mBO
def _best_ious(gt_mask_pixels_pred, gt_area, pred_area):
    inter = np.bincount(gt_mask_pixels_pred, minlength=len(pred_area)).astype(np.float64)
    union = gt_area + pred_area - inter
    return float((inter / np.maximum(union, 1)).max())


def mbo_frame_level(gt, pred, num_slots):
    """Best IoU for every (ground-truth object, frame) pair where the object is visible.

    Each GT mask is matched to the predicted slot mask with the highest IoU in the same frame."""
    out = []
    for t in range(gt.shape[0]):
        parea = np.bincount(pred[t].ravel(), minlength=num_slots).astype(np.float64)
        for k in np.unique(gt[t]):
            if k == 0:
                continue
            g = gt[t] == k
            out.append(_best_ious(pred[t][g].astype(np.int64), float(g.sum()), parea))
    return out


def mbo_video_level(gt, pred, num_slots):
    """Best IoU for every ground-truth object, with masks pooled over the whole episode
    (matches the video-level FG-ARI, where a slot should follow an object through time)."""
    out = []
    parea = np.bincount(pred.ravel(), minlength=num_slots).astype(np.float64)
    for k in np.unique(gt):
        if k == 0:
            continue
        g = gt == k
        out.append(_best_ious(pred[g].astype(np.int64), float(g.sum()), parea))
    return out


# --------------------------------------------------------------------- visualisation
_PALETTE = np.array([
    [230, 25, 75], [60, 180, 75], [255, 225, 25], [0, 130, 200], [245, 130, 48],
    [145, 30, 180], [70, 240, 240], [240, 50, 230], [210, 245, 60], [250, 190, 212],
    [0, 128, 128], [220, 190, 255], [170, 110, 40], [255, 250, 200], [128, 0, 0],
    [170, 255, 195], [128, 128, 0], [255, 215, 180], [0, 0, 128], [128, 128, 128],
], dtype=np.float32)


def overlay(frames, labels, skip_zero):
    """Blend a colour per label over the frames. frames uint8 [T,H,W,3], labels int [T,H,W]."""
    colors = _PALETTE[labels % len(_PALETTE)]
    out = 0.45 * frames.astype(np.float32) + 0.55 * colors
    if skip_zero:
        out = np.where((labels == 0)[..., None], frames.astype(np.float32), out)
    return out.clip(0, 255).astype(np.uint8)


def make_sample_image(frames, gt, pred, scale=3, title=""):
    """Grid with one column per frame and three rows: frame / ground truth / prediction."""
    T, H, W, _ = frames.shape
    rows = [frames, overlay(frames, gt, skip_zero=True), overlay(frames, pred, skip_zero=False)]
    names = ["frame", "ground truth", "prediction"]
    pad, label_w, head = 2, 92, 16
    tile_h, tile_w = H * scale, W * scale
    canvas = Image.new("RGB", (label_w + T * (tile_w + pad), head + 3 * (tile_h + pad)), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    if title:
        draw.text((4, 2), title, fill=(0, 0, 0))
    for r, (row, name) in enumerate(zip(rows, names)):
        y = head + r * (tile_h + pad)
        draw.text((4, y + tile_h // 2 - 5), name, fill=(0, 0, 0))
        for t in range(T):
            tile = Image.fromarray(row[t]).resize((tile_w, tile_h), Image.NEAREST)
            canvas.paste(tile, (label_w + t * (tile_w + pad), y))
    return canvas
