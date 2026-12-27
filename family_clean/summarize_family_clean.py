"""A family-clean futások összehasonlító táblázata."""

import argparse
import csv
import json
from pathlib import Path

SEATS = ("D", "FP", "RL", "RC", "RR")


def read_csv(p):
    with p.open(newline="") as f:
        return list(csv.DictReader(f))


def value(row, task, seat, kind):
    prefixes = ["Occ"] if task == "occupancy" else ["Live"]
    names = [prefix + kind + "_" + seat for prefix in prefixes]
    names += (
        {"True": ["True_" + seat, "y_" + seat], "Prob": ["Prob_" + seat, "p_" + seat]}[kind]
        if task == "occupancy"
        else []
    )
    for name in names:
        if name in row:
            return float(row[name])
    raise ValueError("Prediction schema lacks " + str(names))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs-root", required=True)
    a = p.parse_args()
    root = Path(a.runs_root)
    models = {}
    pred = {}
    for name in ["clean_occupancy", "clean_living", "multitask", "occupancy_only", "living_only"]:
        folder = root / name
        if not (folder / "cv_summary.json").exists():
            continue
        models[name] = json.loads((folder / "cv_summary.json").read_text())
        pred[name] = read_csv(folder / "all_folds_test_predictions_recording.csv")
    if not all(n in models for n in ["clean_occupancy", "clean_living", "multitask"]):
        raise ValueError("Three main runs must finish")
    rows = []
    checks = []
    for task in ["occupancy", "living"]:
        baseline = "clean_" + task
        bb = {r["Recording_ID"]: r for r in pred[baseline]}
        for name, summ in models.items():
            if name == baseline:
                m = summ["pooled_oof"]
            elif task in summ.get("active_tasks", []):
                m = summ[task]["pooled_oof"]
            else:
                continue
            cc = {r["Recording_ID"]: r for r in pred[name]}
            if len(cc) != len(pred[name]) or len(bb) != len(pred[baseline]) or set(cc) != set(bb):
                raise ValueError("OOF coverage mismatch")
            correct_old = correct_new = improved = worsened = 0
            for rid, r in cc.items():
                base = bb[rid]
                if str(r["fold"]) != str(base["fold"]):
                    raise ValueError("OOF fold mismatch")
                old_ok = new_ok = True
                for s in SEATS:
                    y = value(r, task, s, "True")
                    yb = value(base, task, s, "True")
                    if y != yb:
                        raise ValueError("OOF target mismatch")
                    old_ok &= (value(base, task, s, "Prob") >= 0.5) == bool(y)
                    new_ok &= (value(r, task, s, "Prob") >= 0.5) == bool(y)
                correct_old += old_ok
                correct_new += new_ok
                improved += not old_ok and new_ok
                worsened += old_ok and not new_ok
            checks.append(
                {
                    "task": task,
                    "model": name,
                    "paired_recordings": len(cc),
                    "baseline_exact_correct": correct_old,
                    "new_exact_correct": correct_new,
                    "exact_improved": improved,
                    "exact_worsened": worsened,
                }
            )
            rows.append(
                {
                    "task": task,
                    "model": name,
                    "recordings": m["recordings"],
                    "macro_auc": m["macro_auc"],
                    "macro_ba": m["macro_balanced_accuracy"],
                    "exact": m["exact_seat_match"],
                    "count_mae": m.get("living_count_mae", m.get("count_mae")),
                }
            )
    with (root / "family_clean_comparison.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (root / "family_clean_comparison.json").write_text(
        json.dumps(
            {
                "protocol": "family-clean folds",
                "same_split_results": rows,
                "paired_checks": checks,
            },
            indent=2,
        )
    )
    print(root / "family_clean_comparison.csv")


if __name__ == "__main__":
    main()
