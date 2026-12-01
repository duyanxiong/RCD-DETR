# Detection metrics adapted from Ultralytics YOLO, AGPL-3.0.

import numpy as np
import torch


def xyxy(boxes):
    centers, half_sizes = boxes[..., :2], boxes[..., 2:] / 2
    return torch.cat((centers - half_sizes, centers + half_sizes), dim=-1)


def correct_predictions(boxes, class_ids, targets, target_ids, thresholds):
    """Apply the RT-DETR validator's class-aware one-to-one IoU matching."""
    lo, hi = targets[:, None, :2], targets[:, None, 2:]
    pred_lo, pred_hi = boxes[None, :, :2], boxes[None, :, 2:]
    intersection = (torch.minimum(hi, pred_hi) - torch.maximum(lo, pred_lo)).clamp_(0).prod(2)
    union = (hi - lo).prod(2) + (pred_hi - pred_lo).prod(2) - intersection
    iou = ((intersection / (union + 1e-7)) * (target_ids[:, None] == class_ids)).cpu().numpy()
    correct = np.zeros((len(boxes), len(thresholds)), dtype=bool)
    for column, threshold in enumerate(thresholds):
        matches = np.argwhere(iou >= threshold)
        if len(matches) > 1:
            matches = matches[iou[matches[:, 0], matches[:, 1]].argsort()[::-1]]
            matches = matches[np.unique(matches[:, 1], return_index=True)[1]]
            matches = matches[np.unique(matches[:, 0], return_index=True)[1]]
        correct[matches[:, 1], column] = True
    return correct


def average_precision(recall, precision):
    recalls = np.concatenate(([0.0], recall, [1.0]))
    precisions = np.concatenate(([1.0], precision, [0.0]))
    envelope = np.maximum.accumulate(precisions[::-1])[::-1]
    grid = np.linspace(0, 1, 101)
    return np.trapz(np.interp(grid, recalls, envelope), grid)


def summarize(stats, names):
    """Compute class means and report precision/recall at the best mean F1."""
    correct, scores, predicted, labels = (np.concatenate(parts) for parts in zip(*stats))
    order = np.argsort(-scores)
    correct, scores, predicted = correct[order], scores[order], predicted[order]
    classes, counts = np.unique(labels.astype(int), return_counts=True)
    grid = np.linspace(0, 1, 1000)
    p_curve = np.zeros((len(classes), len(grid)))
    r_curve = np.zeros_like(p_curve)
    ap = np.zeros((len(classes), correct.shape[1]))
    for row, class_id in enumerate(classes):
        selected = predicted == class_id
        if not selected.any():
            continue
        true_positives = correct[selected].cumsum(axis=0)
        false_positives = (1 - correct[selected]).cumsum(axis=0)
        recall = true_positives / counts[row]
        precision = true_positives / (true_positives + false_positives)
        r_curve[row] = np.interp(-grid, -scores[selected], recall[:, 0], left=0)
        p_curve[row] = np.interp(-grid, -scores[selected], precision[:, 0], left=1)
        for column in range(correct.shape[1]):
            ap[row, column] = average_precision(recall[:, column], precision[:, column])

    f1 = (2 * p_curve * r_curve / (p_curve + r_curve + 1e-16)).mean(axis=0)
    window = round(len(f1) * 0.1 * 2) // 2 + 1
    best = np.convolve(np.pad(f1, window // 2, mode="edge"), np.ones(window) / window, mode="valid").argmax()
    return {
        "instances": int(counts.sum()),
        "precision": float(p_curve[:, best].mean()),
        "recall": float(r_curve[:, best].mean()),
        "ap50": float(ap[:, 0].mean()),
        "ap50_95": float(ap.mean()),
        "per_class": {
            names[class_id]: {"instances": int(counts[row]), "ap50": float(ap[row, 0]), "ap50_95": float(ap[row].mean())}
            for row, class_id in enumerate(classes)
        },
    }
