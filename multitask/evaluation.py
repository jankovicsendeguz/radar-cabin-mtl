import common
import living_metrics
import numpy as np

TASKS = ("occupancy", "living")


def evaluate(p, y, types, task):
    p, y, types = np.asarray(p), np.asarray(y), np.asarray(types)
    if p.ndim != 2 or p.shape[1] != 5 or not len(p) or p.shape != y.shape or types.shape != y.shape:
        raise ValueError("Expected nonempty matching Nx5 arrays")
    if not np.isfinite(p).all() or np.any((p < 0) | (p > 1)) or not np.isin(y, [0, 1]).all():
        raise ValueError("Invalid probabilities/labels")
    if task == "living":
        return living_metrics.evaluate(p, y, types)
    if not np.array_equal(y, np.asarray(types) != "empty"):
        raise ValueError("Occupancy label mismatch")
    m = common.evaluate_metrics(p, y, 0.5)
    m["exact_correct"] = int(((p >= 0.5) == y).all(1).sum())
    m["rear_nonhuman"] = {}
    for i, s in enumerate(common.SEATS[2:], 2):
        use = types[:, i] != "human"
        m["rear_nonhuman"][s] = common.binary_metrics(p[use, i], y[use, i], 0.5)
    m["rear_nonhuman_macro_ba"] = common.average_defined(
        [v["balanced_accuracy"] for v in m["rear_nonhuman"].values()]
    )
    od = np.isin(types[:, 2:], ["object", "dummy"])
    m["rear_object_dummy_found"] = int(((p[:, 2:] >= 0.5) & od).sum())
    m["rear_object_dummy_total"] = int(od.sum())
    return m


def prediction_rows(ids, p, records, fold):
    rows = []
    for j, rid in enumerate(ids):
        rec = records[rid]
        row = {"fold": fold, "Recording_ID": rid, "Dataset": rec.get("Dataset", "")}
        for i, s in enumerate(common.SEATS):
            row["Type_" + s] = rec["types"][i]
            for task, prefix in [("occupancy", "Occ"), ("living", "Live")]:
                row[prefix + "True_" + s] = int(rec[task + "_target"][i])
                row[prefix + "Prob_" + s] = float(p[task][j, i])
        rows.append(row)
    return rows


def arrays(rows, task):
    pre = "Occ" if task == "occupancy" else "Live"
    return (
        np.array([[float(r[pre + "Prob_" + s]) for s in common.SEATS] for r in rows]),
        np.array([[int(r[pre + "True_" + s]) for s in common.SEATS] for r in rows]),
        np.array([[r["Type_" + s] for s in common.SEATS] for r in rows]),
    )


def summarize(rows, mode):
    active = TASKS if mode == "multitask" else (mode.removesuffix("_only"),)
    result = {
        "mode": mode,
        "active_tasks": list(active),
        "threshold": 0.5,
        "unit": "recording",
        "exploratory_development_comparison": True,
    }
    for task in active:
        grouped = {
            str(k): evaluate(*arrays([r for r in rows if str(r["fold"]) == str(k)], task), task)
            for k in sorted({r["fold"] for r in rows})
        }
        keys = [
            "macro_auc",
            "macro_balanced_accuracy",
            "exact_seat_match",
            "living_count_mae" if task == "living" else "count_mae",
        ]
        result[task] = {
            "pooled_oof": evaluate(*arrays(rows, task), task),
            "fold_metrics": grouped,
            "fold_mean": {key: common.average_defined([v[key] for v in grouped.values()]) for key in keys},
            "by_campaign": {
                c: evaluate(*arrays([r for r in rows if r["Dataset"] == c], task), task)
                for c in sorted({r["Dataset"] for r in rows})
            },
        }
    if mode == "multitask":
        o, _, _ = arrays(rows, "occupancy")
        l, _, _ = arrays(rows, "living")
        result["living_above_occupancy_probability_rate"] = float((l > o).mean())
        result["binary_living_without_occupancy_rate"] = float(((l >= 0.5) & (o < 0.5)).mean())
    return result
