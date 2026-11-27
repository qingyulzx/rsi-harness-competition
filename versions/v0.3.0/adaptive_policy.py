"""Bounded experiment design and aggregate diagnostics on the current public projection."""
import math

import numpy as np

from baselines.train import nasa_log_score


def diagnostics(model, data, detail):
    prediction = model.predict(data["x"])
    target = data["y"]
    if model.meta["task"] == "classification":
        actual = prediction.argmax(axis=1)
        labels = model.meta["classes"]
        matrix = np.zeros((len(labels), len(labels)), dtype=int)
        np.add.at(matrix, (target, actual), 1)
        support = matrix.sum(axis=1)
        totals = support + matrix.sum(axis=0)
        class_f1 = np.divide(2.0 * matrix.diagonal(), totals, out=np.zeros(len(labels)), where=totals != 0)
        result = {
            "rows": len(target), "accuracy": float(np.mean(actual == target)),
            "macro_f1": float(np.mean(class_f1[totals > 0])),
        }
        if detail:
            pairs = [(int(matrix[i, j]), i, j) for i in range(len(labels))
                     for j in range(len(labels)) if i != j and matrix[i, j]]
            result["class_metrics"] = [{"label": label, "support": int(support[i]), "f1": float(class_f1[i])}
                                       for i, label in enumerate(labels)]
            result["top_confusions"] = [{"actual": labels[i], "predicted": labels[j], "count": n}
                                        for n, i, j in sorted(pairs, reverse=True)[:6]]
        return result
    error = prediction - target
    result = {
        "rows": len(target), "rmse": float(np.sqrt(np.mean(error**2))),
        "mean_signed_error": float(np.mean(error)), "overestimate_rate": float(np.mean(error > 0)),
        "p95_absolute_error": float(np.quantile(np.abs(error), .95)),
    }
    if model.meta["profile"] == "C":
        result["log1p_nasa"] = nasa_log_score(error)
    if detail == "tail":
        result["signed_error_quantiles"] = [float(v) for v in np.quantile(error, [0, .05, .5, .95, 1])]
        result["overestimate_p99"] = float(np.quantile(np.maximum(0, error), .99))
        result["underestimate_p99"] = float(np.quantile(np.maximum(0, -error), .99))
        if model.meta["profile"] == "C":
            result["nasa_positive_log1p"] = nasa_log_score(error[error > 0])
            result["nasa_negative_log1p"] = nasa_log_score(error[error < 0])
    elif detail == "lifetime":
        q1, q2 = np.quantile(target, [1 / 3, 2 / 3])
        groups = {"short": target <= q1, "middle": (target > q1) & (target <= q2), "long": target > q2}
        result["lifetime_bands"] = {key: {"rows": int(mask.sum()), "rmse": float(np.sqrt(np.mean(error[mask]**2))),
                                                  "mean_signed_error": float(np.mean(error[mask]))}
                                    for key, mask in groups.items() if mask.any()}
    return result


def bounded(value, lo, hi, digits=4):
    if type(value) not in (int, float) or not lo <= value <= hi or not math.isfinite(value):
        raise ValueError("number outside bound")
    return round(float(value), digits)


def design_one(value, task, lr, batch, labels):
    if not isinstance(value, dict) or set(value) != {"epochs", "lr_factor", "batch_size", "objective"}:
        raise ValueError("invalid experiment fields")
    epochs = value["epochs"]
    if type(epochs) is not int or not 1 <= epochs <= 8:
        raise ValueError("invalid epochs")
    batch_size = value["batch_size"]
    if type(batch_size) is not int or batch_size not in (batch // 2, batch, batch * 2):
        raise ValueError("invalid batch size")
    objective = value["objective"]
    allowed = {}
    allowed["baseline"] = {"kind"}
    if task == "classification":
        allowed["class_weight"] = {"kind", "label", "weight"}
    else:
        allowed["huber"] = {"kind", "delta"}
        allowed["asymmetric"] = {"kind", "over", "under"}
    if not isinstance(objective, dict) or not isinstance(objective.get("kind"), str):
        raise ValueError("invalid objective")
    kind = objective["kind"]
    if kind not in allowed or set(objective) != allowed[kind]:
        raise ValueError("objective not available")
    checked = {"kind": kind}
    if kind == "class_weight":
        if objective["label"] not in labels:
            raise ValueError("unknown class")
        checked.update(label=objective["label"], weight=bounded(objective["weight"], 1.05, 2.5))
    elif kind == "huber":
        checked["delta"] = bounded(objective["delta"], .3, 2.5)
    elif kind == "asymmetric":
        over = bounded(objective["over"], 1, 2.5)
        under = bounded(objective["under"], 1, 2.5)
        if min(over, under) != 1 or max(over, under) <= 1:
            raise ValueError("weight only one residual direction")
        checked.update(over=over, under=under)
    return {"epochs": epochs, "learning_rate": round(lr * bounded(value["lr_factor"], .08, 1.2), 9),
            "batch_size": batch_size, "objective": checked}


def tail_safe(dataset, measurement):
    if dataset != "C":
        return True
    return measurement["after"]["log1p_nasa"] <= measurement["before"]["log1p_nasa"] + math.log(1.05)
