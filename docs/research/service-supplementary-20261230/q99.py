"""Independent closed-window q99 metric calculation for frozen score artifacts."""

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def evaluate(scores, calibration, labels, test_ids, calibration_ids):
    for frame, ids in ((scores, test_ids), (calibration, calibration_ids)):
        if (frame.sample_id.duplicated().any() or not set(ids) <= set(frame.sample_id)
                or not np.isfinite(frame.score.to_numpy(float)).all()):
            raise ValueError("Invalid score identity, coverage or values")
    if not test_ids or not calibration_ids or set(test_ids) & set(calibration_ids):
        raise ValueError("Empty or overlapping test and calibration")
    if labels.index.has_duplicates or not labels.loc[sorted(calibration_ids)].eq(0).all():
        raise ValueError("Calibration requires unique normal labels")
    test = scores.set_index("sample_id").loc[sorted(test_ids), "score"].to_numpy(float)
    normal = calibration.set_index("sample_id").loc[sorted(calibration_ids), "score"].to_numpy(float)
    truth = labels.loc[sorted(test_ids)].to_numpy()
    if not np.isin(truth, [0, 1]).all():
        raise ValueError("Test contains unknown labels")
    threshold = float(np.quantile(normal, .99, method="linear"))
    predicted = test > threshold
    positive = truth == 1
    tp = int((predicted & positive).sum())
    fp = int((predicted & ~positive).sum())
    tn = int((~predicted & ~positive).sum())
    fn = int((~predicted & positive).sum())
    return dict(
        auroc=float(roc_auc_score(truth, test)) if tp + fn and fp + tn else None,
        ap=float(average_precision_score(truth, test)) if tp + fn and fp + tn else None,
        precision=tp / (tp + fp) if tp + fp else None,
        recall=tp / (tp + fn) if tp + fn else None,
        f1=2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
        tp=tp, fp=fp, tn=tn, fn=fn, q99=threshold,
        normal_test_fpr=fp / (fp + tn) if fp + tn else None,
        calibration_alarm_rate=float((normal > threshold).mean()),
        calibration_rows=len(normal), test_rows=len(test),
    )
